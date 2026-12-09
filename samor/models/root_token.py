"""Root token interface, schema ``fixed_xy_height_v1``.

Token layout
    8 body part tokens (``num_parts``) + 1 independent root token in slot 8 (``num_tokens`` = 9).
    The root is NOT a ninth anatomical part. Part labels, part queries and the part->joint expansion stay at 8.

Root features, per frame, in SAMoR Z-up coordinates and skeleton-normalised units
(the same scale as the body: max |bind joint - root| = 0.94), at 30 fps:
    feat[t] = [dx[t], dy[t], h[t]]
    dx, dy = p_xy[t+1] - p_xy[t]     (PER FRAME; valid for t < T_real - 1; the last real frame has no delta)
    h      = p_z[t]                  (absolute height above the motion's ground, never re-based by a crop)
Decode:  xy[0] = placement (default 0);  xy[t+1] = xy[t] + dxy[t];  z[t] = h[t].
Body yaw lives in the body root rotation (profile R rot_6d). The root path is a pure translation:
    world_joint = root_relative_body_joint + root_path      (NO second heading rotation, NO second scale)

Normalisation: per-channel mean/std from TRAINING clips only (``compute_root_norm``); stored in the S1
config under ``root_norm`` and as buffers in the checkpoint. Invalid entries are zero in normalised space.

Old ``use_root_token`` models (``velocity3_legacy``: root_vel(T,3) in, [pos3, vel3] out) keep their behaviour.
The same input width does NOT mean the checkpoints are compatible; the schema name is part of every cache key.
"""
import hashlib
import inspect
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

SCHEMA = 'fixed_xy_height_v1'
LEGACY_SCHEMA = 'velocity3_legacy'
CHANNELS = ('delta_x_per_frame', 'delta_y_per_frame', 'height_above_ground')
FPS = 30
UNITS = 'samor_skeleton_normalised (max |bind joint - root| = 0.94); NOT centimetres'
TOKEN_SCHEMA = 'body8_root1'          # slot order: body parts 0..K-1, root at K
CACHE_FORMAT = 'samor_token_cache_v1'


# ════════════════════════════════════════════════════════════════════
# 1. Root features  <->  root path
# ════════════════════════════════════════════════════════════════════

def root_features_np(root_path, n_frames=None):
    """root_path (N,3) world root path (any xy origin; z = absolute height). Features are made for the first
    ``n_frames`` frames (default N). Pass ONE extra frame after a window (N = n_frames + 1) when the clip
    continues: dx,dy of the window's last frame is then the real delta to the next clip frame (same rule as
    the body ``vel`` channel), which lets consecutive windows stitch exactly. dx,dy of a frame with no
    following frame (the clip's last frame) is 0 and INVALID; height is valid on every frame.
    Returns feat (n,3) float64 and valid (n,3) bool."""
    p = np.asarray(root_path, dtype=np.float64)
    n = len(p) if n_frames is None else int(n_frames)
    if p.ndim != 2 or p.shape[1] != 3 or n < 2 or len(p) not in (n, n + 1):
        raise ValueError(f'root path must be (n or n+1, 3) with n >= 2, got {p.shape}, n={n}')
    if not np.isfinite(p).all():
        raise ValueError('non-finite root path')
    nd = len(p) - 1                                  # number of real deltas available
    feat = np.zeros((n, 3)); valid = np.zeros((n, 3), bool)
    feat[:nd, :2] = p[1:, :2] - p[:-1, :2]; valid[:nd, :2] = True
    feat[:, 2] = p[:n, 2]; valid[:, 2] = True
    return feat, valid


def pad_root_features(feat, valid, window):
    """Zero-pad (T_real,3) features to (window,3); padded frames are invalid."""
    T = len(feat)
    if T > window:
        raise ValueError(f'{T} frames > window {window}')
    f = np.zeros((window, 3), np.float32); v = np.zeros((window, 3), bool)
    f[:T] = feat; v[:T] = valid
    return f, v


def decode_root_path(feat, start_xy=None):
    """feat (...,T,3) [dx,dy,h] (DE-normalised) -> path (...,T,3). torch or numpy.
    Only dxy[t] for t < T-1 is used; trim padded frames before or after decoding."""
    is_t = torch.is_tensor(feat)
    if is_t:
        f = feat
        p = torch.zeros_like(f)
        if start_xy is not None:
            p[..., 0, :2] = torch.as_tensor(start_xy, dtype=f.dtype, device=f.device)
        p[..., 1:, :2] = p[..., :1, :2] + torch.cumsum(f[..., :-1, :2], dim=-2)
        p[..., :, 2] = f[..., :, 2]
        return p
    f = np.asarray(feat, dtype=np.float64)
    p = np.zeros_like(f)
    if start_xy is not None:
        p[..., 0, :2] = np.asarray(start_xy, dtype=np.float64)
    p[..., 1:, :2] = p[..., :1, :2] + np.cumsum(f[..., :-1, :2], axis=-2)
    p[..., :, 2] = f[..., :, 2]
    return p


def compose_world(body_rootrel, root_path):
    """body_rootrel (...,T,J,3) root-relative joints (pos head or FK(rot, bind)); root_path (...,T,3).
    Pure translation: the body already carries its yaw; never rotate it again, never rescale."""
    if torch.is_tensor(body_rootrel):
        return body_rootrel + root_path.unsqueeze(-2)
    return np.asarray(body_rootrel) + np.asarray(root_path)[..., None, :]


# ════════════════════════════════════════════════════════════════════
# 2. Training-only normalisation statistics
# ════════════════════════════════════════════════════════════════════

def _ids_sha(ids):
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def compute_root_norm(motion_dir, train_ids, fps=FPS, source_note=''):
    """Per-channel mean/std over the VALID entries of every TRAINING clip (whole clips, frames [0, seq_len)).
    Raises if a clip lacks a root path or has another fps. Returns a JSON-serialisable dict."""
    s = np.zeros(3); s2 = np.zeros(3); n = np.zeros(3)
    for sid in train_ids:
        with np.load(os.path.join(motion_dir, sid + '.npz'), allow_pickle=False) as z:
            if 'root_translation_pos' not in z.files:
                raise ValueError(f'{sid}: no root_translation_pos')
            if 'fps' in z.files and int(z['fps']) != fps:
                raise ValueError(f'{sid}: fps {int(z["fps"])} != {fps}')
            T = int(z['seq_len']); p = z['root_translation_pos'][:T]
        f, v = root_features_np(p)
        for c in range(3):
            x = f[v[:, c], c]; s[c] += x.sum(); s2[c] += (x * x).sum(); n[c] += len(x)
    mean = s / n; std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
    d = dict(schema=SCHEMA, channels=list(CHANNELS), fps=fps, units=UNITS, mean=mean.tolist(), std=std.tolist(),
             n_valid=n.astype(int).tolist(), n_clips=len(train_ids), train_ids_sha256=_ids_sha(list(train_ids)),
             statistics='training clips only; whole clips; invalid (last-frame / padded) deltas excluded',
             source=source_note)
    return check_root_norm(d)


def check_root_norm(d):
    """Validate a root_norm dict (fail loud: no silent identity normalisation)."""
    if not isinstance(d, dict):
        raise ValueError(f'{SCHEMA}: config["root_norm"] (training-only statistics) is required')
    if d.get('schema') != SCHEMA:
        raise ValueError(f'root_norm schema {d.get("schema")!r} != {SCHEMA!r}')
    if int(d.get('fps', -1)) != FPS:
        raise ValueError(f'root_norm fps {d.get("fps")} != {FPS}')
    m, s = np.asarray(d.get('mean'), float), np.asarray(d.get('std'), float)
    if m.shape != (3,) or s.shape != (3,) or not (np.isfinite(m).all() and np.isfinite(s).all()) or (s <= 0).any():
        raise ValueError(f'bad root_norm mean/std {m} {s}')
    return d


def normalise(feat, valid, mean, std):
    """(feat - mean) / std, zero at invalid entries. torch."""
    x = (feat - mean) / std
    return x * valid.to(x.dtype)


def denormalise(x, mean, std):
    return x * std + mean


# ════════════════════════════════════════════════════════════════════
# 3. Masks
# ════════════════════════════════════════════════════════════════════

def frame_valid_down(seq_len, T_down, down_t, B=None, device=None):
    """(B,T_down) True = token frame holds at least one real frame. Same rule as Stage1 forward's VQ mask."""
    if seq_len is None:
        return torch.ones(B, T_down, dtype=torch.bool, device=device)
    seq_len = torch.as_tensor(seq_len).reshape(-1)
    t = torch.arange(T_down, device=seq_len.device).unsqueeze(0)
    return (t * (2 ** down_t)) < seq_len.unsqueeze(1)


def token_valid_mask(seq_len, T_down, down_t, n_tokens, B=None, device=None):
    """(B,T_down,n_tokens) True = real token (all slots, root included, share the frame validity)."""
    fv = frame_valid_down(seq_len, T_down, down_t, B=B, device=device)
    return fv.unsqueeze(-1).expand(-1, -1, n_tokens)


def restrict_to_valid(mask, token_valid):
    """MaskGIT training mask restricted to real tokens: padded tokens are never masked targets."""
    return mask & token_valid


# ════════════════════════════════════════════════════════════════════
# 4. Losses (S1 root head)
# ════════════════════════════════════════════════════════════════════

def root_loss(pred_norm, feat, valid, mean, std, weights=None):
    """pred_norm (B,T,3) normalised root-head output; feat (B,T,3) GT de-normalised; valid (B,T,3) bool.
    Terms (all in normalised units, each a masked mean):
      xy     horizontal displacement error on valid deltas
      height absolute height error on valid frames
      traj   integrated horizontal path error: cumsum(pred dxy) - cumsum(GT dxy) at step t, divided by
             std_xy * sqrt(t+1) (the scale of t+1 independent unit errors), so drift (correlated error) is
             weighted ~t more than noise and the term stays on the scale of `xy` (dividing by std_xy alone made
             it ~100x larger and dominate a smoke fit: impl_v1/smoke_run1_STOPPED_traj_scale)
      smooth second difference of the normalised prediction on consecutive valid frames
      hvel   height VELOCITY error: (h[t+1]-h[t]) predicted vs GT on consecutive valid frames, divided by the mean
             horizontal-delta std (a per-frame displacement scale in the same units). Added 2026-11-25 for the height
             jitter study; default weight 0, and a zero-weighted term is NOT added, so old totals are unchanged.
    weights default {'xy':1,'height':1,'traj':0.1,'smooth':0.01,'hvel':0} (NOT tuned; set per experiment)."""
    w = {'xy': 1.0, 'height': 1.0, 'traj': 0.1, 'smooth': 0.01, 'hvel': 0.0}
    if weights:
        w.update(weights)
    v = valid.to(pred_norm.dtype)
    gt_norm = (feat - mean) / std
    se = (pred_norm - gt_norm) ** 2 * v
    l_xy = se[..., :2].sum() / (v[..., :2].sum() + 1e-6)
    l_h = se[..., 2].sum() / (v[..., 2].sum() + 1e-6)
    pred_d = denormalise(pred_norm, mean, std)[..., :2] * v[..., :2]
    gt_d = feat[..., :2] * v[..., :2]
    steps = torch.arange(1, pred_d.shape[1] + 1, device=pred_d.device, dtype=pred_d.dtype).sqrt()[None, :, None]
    cum_err = (torch.cumsum(pred_d, 1) - torch.cumsum(gt_d, 1)) / (std[:2] * steps)
    vt = v[..., :2]                         # cumulative position t+1 is defined where delta t is valid
    l_traj = (cum_err ** 2 * vt).sum() / (vt.sum() + 1e-6)
    v3 = v[:, 2:] * v[:, 1:-1] * v[:, :-2]
    acc = pred_norm[:, 2:] - 2 * pred_norm[:, 1:-1] + pred_norm[:, :-2]
    l_s = (acc ** 2 * v3).sum() / (v3.sum() + 1e-6)
    total = w['xy'] * l_xy + w['height'] * l_h + w['traj'] * l_traj + w['smooth'] * l_s
    hp = denormalise(pred_norm, mean, std)[..., 2]
    vh = v[:, 1:, 2] * v[:, :-1, 2]
    dh_err = ((hp[:, 1:] - hp[:, :-1]) - (feat[:, 1:, 2] - feat[:, :-1, 2])) / std[:2].mean()
    l_hv = (dh_err ** 2 * vh).sum() / (vh.sum() + 1e-6)
    if w['hvel']:
        total = total + w['hvel'] * l_hv
    return dict(total=total, xy=l_xy, height=l_h, traj=l_traj, smooth=l_s, hvel=l_hv, weights=w)


# ════════════════════════════════════════════════════════════════════
# 5. Token schema, tokenizer hash, token cache
# ════════════════════════════════════════════════════════════════════

def token_schema(stage1):
    """Everything a token consumer must agree on with the tokenizer."""
    c = stage1.config
    d = dict(token_schema=TOKEN_SCHEMA if stage1.use_root_token else 'body%d' % stage1.num_parts,
             num_body_tokens=int(stage1.num_parts), num_tokens=int(stage1.num_tokens),
             root_slot=(int(stage1.num_parts) if stage1.use_root_token else None),
             root_schema=stage1.root_schema, num_quantizers=int(stage1.num_quantizers),
             codebook_size=int(c['codebook_size']), down_t=int(stage1.down_t), window=int(c.get('window', 64)),
             fps=FPS, units=UNITS)
    if stage1.root_schema == SCHEMA:
        d['root_norm'] = dict(mean=[float(x) for x in stage1.root_feat_mean.tolist()],
                              std=[float(x) for x in stage1.root_feat_std.tolist()],
                              train_ids_sha256=c['root_norm'].get('train_ids_sha256'))
    if getattr(stage1, 'root_codebook', 'shared') != 'shared':      # only added when set: old cache keys unchanged
        d['root_codebook'] = stage1.root_codebook
    return d


def tokenizer_hash(stage1):
    """sha256 over (sorted) parameter/buffer names, shapes and bytes + the canonical config JSON."""
    h = hashlib.sha256()
    for k, v in sorted(stage1.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(tuple(t.shape)).encode()); h.update(str(t.dtype).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b'')
    h.update(json.dumps(stage1.config, sort_keys=True, default=str).encode())
    return h.hexdigest()


def cache_key(tok_hash, schema, data_ids, loader_settings):
    blob = json.dumps(dict(format=CACHE_FORMAT, tokenizer=tok_hash, schema=schema, data=_ids_sha(list(data_ids)),
                           loader=loader_settings), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest(), json.loads(blob)


def _rig_batch(items, device):
    def col(k, dt):
        return torch.stack([torch.as_tensor(np.asarray(x[k])) for x in items]).to(device=device, dtype=dt)
    b = dict(motion=col('motion', torch.float32), tpose=col('tpose', torch.float32), dist=col('dist', torch.long),
             edge=col('edge', torch.long), same_chain=col('same_chain', torch.long), mask=col('mask', torch.bool),
             name_embs=col('name_embs', torch.float32), name_known=col('name_known', torch.bool),
             seq_len=torch.tensor([int(x['seq_len']) for x in items], device=device))
    if 'root_feat' in items[0]:
        b['root_feat'] = col('root_feat', torch.float32); b['root_valid'] = col('root_valid', torch.bool)
    return b


def window_starts(T_full, window, min_frames=None):
    """Window starts covering a clip, matching the loader's ``_force_t0`` clamp (t0 <= T_full - window):
    stride ``window``, plus one final full-length window ending at the clip end when a tail remains
    (it overlaps the previous window). Clips shorter than ``window`` give one padded window at 0."""
    if T_full <= window:
        return [0]
    st = list(range(0, T_full - window + 1, window))
    if st[-1] != T_full - window:
        st.append(T_full - window)
    return st


def loader_settings(dataset):
    """The loader settings a token cache is bound to (part of the cache key)."""
    return dict(window=dataset.window, min_frames=dataset.min_frames, max_joints=dataset.max_joints,
                tpose_from_frame0=dataset.tpose_from_frame0, name_source=dataset.name_source,
                root_schema=getattr(dataset, 'root_schema', None),
                windows='stride=window + one final window ending at the clip end (loader t0 clamp)')


def expected_cache_key(stage1, dataset):
    """The key a cache built by ``build_token_cache(stage1, <dataset with these samples/settings>)`` must carry.
    A consumer recomputes it from ITS tokenizer and ITS dataset; ``TokenCache(path, expected_key)`` then refuses a
    cache from another tokenizer, schema, sample list or loader setting."""
    return cache_key(tokenizer_hash(stage1), token_schema(stage1), sorted({s['sid'] for s in dataset.samples}),
                     loader_settings(dataset))[0]


@torch.no_grad()
def build_token_cache(stage1, dataset, out_path, device='cpu', batch_size=32, limit=None):
    """Tokenise every clip of ``dataset`` (a UnifiedStage1Dataset built with random_crop=False, split
    'val'/'all' so no name dropout) into fixed, non-overlapping windows. Writes ``out_path`` (.npz) and
    ``out_path + '.json'`` (key + schema). Loads with ``_load_item`` (never the substituting __getitem__)."""
    if getattr(dataset, '_is_train', False) and getattr(dataset, 'name_dropout', 0) > 0:
        raise ValueError('build_token_cache: dataset applies train-time name dropout')
    stage1.eval()
    W = dataset.window
    jobs = []
    for i, s in enumerate(dataset.samples):
        if s.get('source') != 'unchunked':
            raise ValueError('build_token_cache expects per-motion (unchunked) samples')
        with np.load(s['motion_path'], allow_pickle=False) as z:
            T_full = int(z['seq_len'])
        for t0 in window_starts(T_full, W, dataset.min_frames):
            jobs.append((i, s['sid'], t0))
    if limit:
        jobs = jobs[:limit]
    IDX, VAL, SL, SID, T0 = [], [], [], [], []
    for a in range(0, len(jobs), batch_size):
        items = []
        for i, sid, t0 in jobs[a:a + batch_size]:
            dataset._force_t0 = t0
            try:
                x = dataset._load_item(dict(dataset.samples[i]))
            finally:
                dataset._force_t0 = None
            if x['sid'] != sid:
                raise RuntimeError(f'substitution: asked {sid}, got {x["sid"]}')
            items.append(x)
        b = _rig_batch(items, device)
        kw = dict(name_embs=b['name_embs'], name_known=b['name_known'], seq_len=b['seq_len'], return_valid=True)
        if stage1.root_schema == SCHEMA:
            kw.update(root_feat=b['root_feat'], root_valid=b['root_valid'])
        idx, tv = stage1.encode(b['motion'], b['tpose'], b['dist'], b['edge'], b['same_chain'], b['mask'], **kw)
        IDX.append(idx.cpu().numpy().astype(np.int16)); VAL.append(tv.cpu().numpy())
        SL += [int(x['seq_len']) for x in items]; SID += [j[1] for j in jobs[a:a + batch_size]]
        T0 += [j[2] for j in jobs[a:a + batch_size]]
    schema = token_schema(stage1)
    key, parts = cache_key(tokenizer_hash(stage1), schema, sorted(set(SID)), loader_settings(dataset))
    np.savez_compressed(out_path, indices=np.concatenate(IDX), token_valid=np.concatenate(VAL),
                        seq_len=np.array(SL, np.int32), sid=np.array(SID), t0=np.array(T0, np.int32), cache_key=np.str_(key))
    meta = dict(cache_key=key, key_parts=parts, n_windows=len(SID), n_clips=len(set(SID)))
    json.dump(meta, open(out_path + '.json', 'w'), indent=1)
    return meta


class TokenCache:
    """Read-only token cache. ``expected_key`` must match (tokenizer hash + schema + data + loader settings)."""

    def __init__(self, path, expected_key=None):
        z = np.load(path, allow_pickle=False)
        self.key = str(z['cache_key'])
        if expected_key is not None and expected_key != self.key:
            raise ValueError(f'token cache key mismatch: {self.key} != {expected_key}')
        self.meta = json.load(open(path + '.json'))
        if self.meta['cache_key'] != self.key:
            raise ValueError('token cache npz / json key mismatch')
        self.indices = z['indices']; self.token_valid = z['token_valid']; self.seq_len = z['seq_len']
        self.sid = z['sid']; self.t0 = z['t0']
        self.schema = self.meta['key_parts']['schema']
        self._pos = {(str(s), int(t)): i for i, (s, t) in enumerate(zip(self.sid, self.t0))}

    def __len__(self):
        return len(self.sid)

    def get(self, sid, t0):
        i = self._pos[(sid, int(t0))]
        return dict(indices=torch.from_numpy(self.indices[i].astype(np.int64)),
                    token_valid=torch.from_numpy(self.token_valid[i]), seq_len=int(self.seq_len[i]))


# ════════════════════════════════════════════════════════════════════
# 6. Generation API: text + rig + seed (+ optional initial placement) ONLY
# ════════════════════════════════════════════════════════════════════

RIG_KEYS = ('tpose', 'name_embs', 'name_known', 'dist', 'edge', 'same_chain', 'mask')


def _topk(logits, thres):
    if not 0 < thres < 1:
        return logits
    k = max(1, int(math.ceil((1 - thres) * logits.shape[-1])))
    val, ind = logits.topk(k, dim=-1)
    out = torch.full_like(logits, float('-inf')); out.scatter_(-1, ind, val)
    return out


@torch.no_grad()
def generate(stage1, maskT, resT, rig, text_feat, seed, n_frames=64, start_xy=None,
             num_steps=10, temperature=1.0, topk_filter_thres=0.9, cfg_scale=1.0, res_cfg_scale=1.0,
             root_temperature=None):
    """rig: dict of RIG_KEYS tensors (B,...); text_feat (B,clip_dim); seed int; n_frames multiple of 2**down_t.
    There is deliberately NO root-trajectory, height or heading input: the root comes from the generated root slot.
    cfg_scale / res_cfg_scale: classifier-free guidance for MaskT / ResT, null text = zero vector (the S2 trainers'
    cond-drop convention); 1.0 = no guidance (one conditional forward, the original behaviour).
    root_temperature: sampling temperature of the ROOT slot only (MaskT and ResT); None = ``temperature`` for every slot
    (the original behaviour, bit-for-bit).
    Returns dict(indices (B,T_down,K+1,R), pred_rot, pred_pos (root-relative), root_feat, root_path, world_pos)."""
    dev = text_feat.device
    g = torch.Generator(device=dev).manual_seed(int(seed))
    B = text_feat.shape[0]; T_down = n_frames // (2 ** stage1.down_t); K = stage1.num_tokens
    if maskT.num_tokens != K or resT.num_tokens != K:
        raise ValueError(f'token slots differ: S1 {K}, MaskT {maskT.num_tokens}, ResT {resT.num_tokens}')
    CB = maskT.codebook_size; MASK = maskT.mask_token_id
    a = (rig['tpose'], rig['name_embs'], text_feat, rig['dist'], rig['edge'], rig['same_chain'], rig['mask'])
    a0 = (rig['tpose'], rig['name_embs'], torch.zeros_like(text_feat), rig['dist'], rig['edge'], rig['same_chain'], rig['mask'])

    def _mt(x):
        c = maskT(x, *a)
        return c if cfg_scale == 1.0 else maskT(x, *a0) + cfg_scale * (c - maskT(x, *a0))

    def _rt(x, q):
        c = resT(x, q, *a)
        return c if res_cfg_scale == 1.0 else resT(x, q, *a0) + res_cfg_scale * (c - resT(x, q, *a0))
    Kb = stage1.num_parts

    def _temper(lg):
        if root_temperature is None or K == Kb:
            return lg / max(temperature, 1e-6)
        t = torch.full((K,), max(temperature, 1e-6), device=lg.device, dtype=lg.dtype)
        t[Kb] = max(float(root_temperature), 1e-6)
        return lg / t.view(1, 1, K, 1)
    ids = torch.full((B, T_down, K), MASK, dtype=torch.long, device=dev)
    for step in range(num_steps):
        lg = _topk(_mt(ids), topk_filter_thres)
        probs = torch.softmax(_temper(lg), -1)
        pred = torch.multinomial(probs.reshape(-1, CB), 1, generator=g).reshape(B, T_down, K)
        conf = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
        still = ids == MASK
        conf = conf.masked_fill(~still, float('-inf'))
        n_target = int(math.ceil(T_down * K * (1.0 - math.cos((step + 1) / num_steps * math.pi * 0.5))))
        n_un = max(0, n_target - int((~still).reshape(B, -1).sum(1).min()))
        if n_un > 0:
            _, top = conf.reshape(B, -1).topk(min(n_un, int(still.reshape(B, -1).sum(1).min())), -1)
            f = ids.reshape(B, -1).clone(); f.scatter_(1, top, pred.reshape(B, -1).gather(1, top)); ids = f.reshape(B, T_down, K)
    still = ids == MASK
    if still.any():
        probs = torch.softmax(_temper(_topk(_mt(ids), topk_filter_thres)), -1)
        pred = torch.multinomial(probs.reshape(-1, CB), 1, generator=g).reshape(B, T_down, K)
        ids = torch.where(still, pred, ids)
    R = resT.num_quantizers
    full = torch.zeros(B, T_down, K, R, dtype=torch.long, device=dev); full[..., 0] = ids
    for q in range(1, R):
        lg = _topk(_rt(full, torch.full((B,), q, dtype=torch.long, device=dev)), topk_filter_thres)
        probs = torch.softmax(_temper(lg), -1)
        full[..., q] = torch.multinomial(probs.reshape(-1, resT.codebook_size), 1, generator=g).reshape(B, T_down, K)
    rot, pos, root = stage1.decode(full, rig['tpose'], rig['dist'], rig['edge'], rig['same_chain'], rig['mask'],
                                   name_embs=rig['name_embs'], name_known=rig['name_known'], return_root=True)
    if root is None:          # body-only tokenizer: no root here; the caller generates it
        return dict(indices=full, pred_rot=rot, pred_pos=pos, root_feat=None, root_path=None, world_pos=None)
    path = decode_root_path(root['feat'], start_xy=start_xy)
    return dict(indices=full, pred_rot=rot, pred_pos=pos, root_feat=root['feat'], root_path=path,
                world_pos=(compose_world(pos, path) if pos is not None else None))


GENERATE_ALLOWED_INPUTS = ('stage1', 'maskT', 'resT', 'rig', 'text_feat', 'seed', 'n_frames', 'start_xy',
                           'num_steps', 'temperature', 'topk_filter_thres', 'cfg_scale', 'res_cfg_scale',
                           'root_temperature')


def generation_signature_ok():
    """True iff ``generate`` takes no input beyond text + rig + seed + placement + sampler settings."""
    return tuple(inspect.signature(generate).parameters) == GENERATE_ALLOWED_INPUTS


# ════════════════════════════════════════════════════════════════════
# 7. Formal trainer glue (train/train_stage1_part.py, train/train_stage2_part.py, train/train_stage2_res_part.py)
#    Everything below is a no-op unless the S1 config says root_schema == 'fixed_xy_height_v1'.
# ════════════════════════════════════════════════════════════════════

ROOT_LOG_KEYS = ('total', 'xy', 'height', 'traj', 'smooth', 'hvel')
# S1 trainer options that either read the LEGACY root head ([pos3, vel3]) / root_vel, or run an extra model
# forward / encode_parts without the new root input. They are refused up front instead of failing mid-epoch.
S1_V1_REFUSED_WEIGHTS = ('pred_root_foot', 'pair', 'xrig', 'plan_orient', 'hand_grip', 'foot_hold', 'l0_aux_263')
S1_V1_REFUSED_KEYS = ('cf_root_frac', 'cf_pose_prior_w', 'plan_cf_frac')


def s1_root_on(config):
    return (config or {}).get('root_schema') == SCHEMA


def check_s1_trainer_config(config, model_config):
    """Raise unless the trainer config and the model config agree on the root schema and nothing incompatible is on."""
    on, on_m = s1_root_on(config), s1_root_on(model_config)
    if on != on_m:
        raise ValueError(f'root_schema differs between trainer config ({config.get("root_schema")}) and model config '
                         f'({model_config.get("root_schema")}), e.g. a resume checkpoint from another schema')
    if not on:
        return
    if not (config.get('use_root_token') and model_config.get('use_root_token')):
        raise ValueError('root_schema fixed_xy_height_v1 needs use_root_token=True')
    if config.get('dataset_type') != 'unified' or config.get('feature_mode') == 'h3d_263':
        raise ValueError('root_schema fixed_xy_height_v1 is wired for dataset_type=unified (non-h3d) only')
    if config.get('use_trans_head'):
        raise ValueError('use_trans_head (legacy translation head) cannot be combined with root_schema fixed_xy_height_v1')
    w = config.get('weights', {})
    bad = [f'weights.{k}' for k in S1_V1_REFUSED_WEIGHTS if float(w.get(k, 0.0) or 0.0) > 0]
    bad += [k for k in S1_V1_REFUSED_KEYS if float(config.get(k, 0.0) or 0.0) > 0]
    if bad:
        raise ValueError(f'options not wired for root_schema fixed_xy_height_v1: {bad}')
    check_root_norm(model_config.get('root_norm'))
    if config.get('root_norm') != model_config.get('root_norm'):
        raise ValueError('root_norm differs between trainer config and model/checkpoint config')


def s1_forward_kwargs(config, batch):
    """Extra Stage1 forward kwargs: {} when the root is off (the call is then byte-identical to before)."""
    if not s1_root_on(config):
        return {}
    return dict(root_feat=batch['root_feat'], root_valid=batch['root_valid'])


def s1_root_loss(model, trans_pred, batch, config):
    """(weighted total, (len(ROOT_LOG_KEYS),) detached log vector). ``model`` is the UNWRAPPED Stage1PartVQVAE.
    Total = weights.root (default 1.0) * root_loss(..., root_loss_weights)['total']."""
    if trans_pred is None:
        raise ValueError('root_schema fixed_xy_height_v1 but the model returned no root head output')
    feat = batch['root_feat'].to(trans_pred.device).float()
    valid = batch['root_valid'].to(trans_pred.device).bool()
    rl = root_loss(trans_pred.float(), feat, valid, model.root_feat_mean, model.root_feat_std,
                   weights=config.get('root_loss_weights'))
    wr = float(config.get('weights', {}).get('root', 1.0))
    return wr * rl['total'], torch.stack([rl[k].detach().float().reshape(()) for k in ROOT_LOG_KEYS])


def s1_root_log(vec):
    return {f'root_{k}': float(v) for k, v in zip(ROOT_LOG_KEYS, vec.tolist())}


def s2_root_slot(s1_config, s2_config):
    """MaskT/ResT root slot follows the tokenizer. An explicit, contradicting s2 ``root_slot`` is refused."""
    want = s1_root_on(s1_config)
    if 'root_slot' in s2_config and bool(s2_config['root_slot']) != want:
        raise ValueError(f'S2 root_slot={s2_config["root_slot"]} but the S1 tokenizer root_schema is '
                         f'{s1_config.get("root_schema")}')
    return want


class CachedTokenDataset(torch.utils.data.Dataset):
    """S2 training windows = the token cache's (sid, t0) windows. Each item is the base dataset's own item for that
    exact window (``_load_item`` with the loader's ``_force_t0`` hook, never the substituting __getitem__) plus
    ``indices`` (T_down,K,R), ``token_valid`` (T_down,K) and the precomputed ``text_emb`` of that window.
    The cache must cover exactly the base dataset's samples (checked)."""

    def __init__(self, base, cache):
        self.base, self.cache = base, cache
        pos = {s['sid']: i for i, s in enumerate(base.samples)}
        csid = {str(x) for x in cache.sid}
        if csid != set(pos):
            raise ValueError(f'token cache clips != dataset clips: {len(csid - set(pos))} only in cache, '
                             f'{len(set(pos) - csid)} only in dataset')
        self.entries = [(pos[str(s)], str(s), int(t)) for s, t in zip(cache.sid, cache.t0)]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, k):
        i, sid, t0 = self.entries[k]
        item = dict(self.base.samples[i])
        self.base._force_t0 = t0
        try:
            x = self.base._load_item(item)
        finally:
            self.base._force_t0 = None
        if x['sid'] != sid:
            raise RuntimeError(f'substitution: asked {sid}, got {x["sid"]}')
        c = self.cache.get(sid, t0)
        if int(x['seq_len']) != c['seq_len']:
            raise RuntimeError(f'{sid}@{t0}: loader seq_len {int(x["seq_len"])} != cache {c["seq_len"]}')
        item['chunk_idx'] = t0 // self.base.window
        if hasattr(self.base, '_get_text_emb'):
            x['text_emb'] = self.base._get_text_emb(item)
            x['text'] = ''
        x = {kk: v for kk, v in x.items() if v is not None}
        x.update(indices=c['indices'], token_valid=c['token_valid'], cache_t0=t0)
        return x


def s2_precomputed_text(batch, device):
    """Precomputed caption embedding of each window (UniML3D caption_embs_*: L2-normalised open_clip ViT-L-14).
    Refuses a zero row: with ``text_source='precomputed'`` there is no CLIP model to fall back on."""
    t = batch['text_emb'].to(device).float()
    if not bool((t.abs().sum(-1) > 0).all()):
        raise ValueError('text_source=precomputed but a window has no caption embedding')
    return t


def s2_check_cache_mode(config, root_slot):
    """Token-cache mode settings for the S2 trainers. Returns True when the cache is used."""
    on = bool(config.get('token_cache_train'))
    if root_slot and not on:
        raise ValueError('a fixed_xy_height_v1 S1 tokenizer needs token_cache_train/token_cache_val (on-the-fly '
                         'encode has no root input)')
    if on:
        if not config.get('token_cache_val'):
            raise ValueError('token_cache_train set without token_cache_val')
        bad = [k for k in ('mpjpe_eval_every', 'eval_quant_every', 'fid_eval_every') if int(config.get(k, 0) or 0) > 0]
        if bad:
            raise ValueError(f'token-cache mode: {bad} run the legacy on-the-fly encode/generation evals; set them to 0 '
                             f'and evaluate generation with model.root_token_v1.generate')
    return on


# ════════════════════════════════════════════════════════════════════
# 8. Independent root vocabulary.
#    Opt-in only. S1 config ``root_codebook: 'independent'`` -> the root slot gets its OWN RVQ (SplitRootRVQ).
#    MaskT/ResT config ``root_codebook`` (follows the tokenizer) -> own root token embedding + own output head;
#    ``root_xattn_layers`` > 0 -> the root slot's output explicitly reads the body slots (RootReadout cross-attention)
#    in ADDITION to the shared per-frame slot self-attention every model already has.
# ════════════════════════════════════════════════════════════════════

ROOT_CODEBOOKS = ('shared', 'independent')


class SplitRootRVQ(torch.nn.Module):
    """Same interface as stage1_base.ResidualVectorQuantizer on (B,T,K+1,D): body slots 0..K-1 go through ``body``
    (the original, shared-over-parts RVQ), the root slot K through its own RVQ ``root`` (same depth and size, separate
    codebooks, separate EMA / dead-code reset). One quantize-dropout draw per call is applied to both, so body and root
    always keep the same number of levels. Indices keep the (B,T,K+1,R) layout; slot K indexes the ROOT codebooks.
    The commitment and entropy terms are averaged per token ((K * body + 1 * root) / (K + 1)), the weighting the shared
    RVQ applies to K+1 tokens."""

    def __init__(self, body, root, num_body):
        super().__init__()
        if root.num_quantizers != body.num_quantizers or root.codebook_size != body.codebook_size:
            raise ValueError('SplitRootRVQ: root RVQ must have the body RVQ depth and codebook size')
        self.body, self.root, self.K = body, root, int(num_body)
        self.num_quantizers = body.num_quantizers
        self.codebook_size = body.codebook_size
        self.codebook_dim = body.codebook_dim
        self.quantize_dropout_prob = body.quantize_dropout_prob
        self.quantize_dropout_cutoff_index = body.quantize_dropout_cutoff_index

    def _split_mask(self, m):
        if m is None:
            return None, None
        return m[:, :, :self.K], m[:, :, self.K:]

    def forward(self, z, padding_mask=None, force_dropout_index=-1):
        import random
        if z.shape[2] != self.K + 1:
            raise ValueError(f'SplitRootRVQ expects {self.K + 1} slots, got {z.shape[2]}')
        f = force_dropout_index
        if f < 0 and self.training:
            f = self.num_quantizers - 1                               # keep every level
            if random.random() < self.quantize_dropout_prob:
                f = random.randrange(self.quantize_dropout_cutoff_index, self.num_quantizers)
        mb, mr = self._split_mask(padding_mask)
        zb, lb, ib, eb = self.body(z[:, :, :self.K], mb, force_dropout_index=f)
        zr, lr, ir, er = self.root(z[:, :, self.K:], mr, force_dropout_index=f)
        n = self.K + 1
        return (torch.cat([zb, zr], 2), (self.K * lb + lr) / n, torch.cat([ib, ir], 2), (self.K * eb + er) / n)

    def encode(self, z, padding_mask=None):
        mb, mr = self._split_mask(padding_mask)
        return torch.cat([self.body.encode(z[:, :, :self.K], mb), self.root.encode(z[:, :, self.K:], mr)], 2)

    def decode_indices(self, indices):
        return torch.cat([self.body.decode_indices(indices[:, :, :self.K]),
                          self.root.decode_indices(indices[:, :, self.K:])], 2)


class RootReadout(torch.nn.Module):
    """Explicit root -> body cross-attention (arm B). The root slot's hidden state at every token frame is a query that
    attends to ALL body-slot hidden states of the window (T * K keys; padded frames masked), pre-norm residual, plus an
    FFN, ``layers`` times. Applied after the shared generation blocks, before the root output head."""

    def __init__(self, d_model, nhead, layers, dropout=0.1):
        super().__init__()
        nn = torch.nn
        self.layers = nn.ModuleList()
        for _ in range(int(layers)):
            self.layers.append(nn.ModuleDict(dict(
                nq=nn.LayerNorm(d_model), nkv=nn.LayerNorm(d_model),
                attn=nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True),
                nf=nn.LayerNorm(d_model),
                ff=nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * d_model, d_model), nn.Dropout(dropout)))))

    def zero_init_outputs(self):
        """Zero the attention output projection and the last FFN linear of every layer, so the readout starts as the
        identity (the model starts as its no-readout ablation). UniMate's root cross-attention is zero-initialised the
        same way (literature/LIT_NOTES.md)."""
        for l in self.layers:
            torch.nn.init.zeros_(l['attn'].out_proj.weight); torch.nn.init.zeros_(l['attn'].out_proj.bias)
            torch.nn.init.zeros_(l['ff'][3].weight); torch.nn.init.zeros_(l['ff'][3].bias)

    def forward(self, q, body, frame_pad=None):
        """q (B,T,D) root hidden; body (B,T,K,D) body hidden; frame_pad (B,T) True = padded token frame."""
        B, T, K, D = body.shape
        mem = body.reshape(B, T * K, D)
        kpm = None if frame_pad is None else frame_pad.unsqueeze(-1).expand(B, T, K).reshape(B, T * K)
        for l in self.layers:
            kv = l['nkv'](mem)
            q = q + l['attn'](l['nq'](q), kv, kv, key_padding_mask=kpm, need_weights=False)[0]
            q = q + l['ff'](l['nf'](q))
        return q


def s2_root_codebook(s1_config, s2_config):
    """MaskT/ResT root vocabulary follows the tokenizer: 'independent' only with an S1 that has its own root RVQ.
    An explicit, contradicting S2 ``root_codebook`` is refused. Returns the value to put in the S2 model config."""
    want = str(s1_config.get('root_codebook', 'shared'))
    if want not in ROOT_CODEBOOKS:
        raise ValueError(f'unknown S1 root_codebook {want!r}')
    if 'root_codebook' in s2_config and str(s2_config['root_codebook']) != want:
        raise ValueError(f'S2 root_codebook={s2_config["root_codebook"]!r} but the S1 tokenizer has {want!r}')
    if int(s2_config.get('root_xattn_layers', 0) or 0) > 0 and not s1_root_on(s1_config):
        raise ValueError('root_xattn_layers needs an S1 tokenizer with the root slot')
    return want
