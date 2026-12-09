"""First-frame family: window token cache (``encode-firstframe``) and root-free S2 training (``train-firstframe``).

Data conventions:
* source clips: UniML3D ``R_bindrest`` motion files (world = root-relative positions + root_translation_pos) and processed rig files
  (``name_embs`` / ``name_known``, CLIP ViT-B/32 of cleaned names);
* converted to the original first-frame chunk convention: the root is frozen at the clip's frame-0 root position (x, y, z), the clip
  floor is z = 0, scale 1.0, native 30 fps (no resampling);
* non-overlapping 64-frame windows starting at 0, 64, ... (a tail window needs >= 16 frames and is padded with its last frame),
  chunk-local forward-difference velocity (v[-1] = v[-2]);
* every window is encoded by the frozen ep83 S1 with its OWN frame-0 absolute positions as the anchor (stored; S2 receives exactly it);
* skeleton graph: 8-type kinematic-chain edges (the convention ep83 was trained with);
* text: the clip's caption / generic / detail CLIP ViT-L/14 embeddings (L2-normalised; a text-variant file), a window of a clip
  longer than 64 frames carries variant v only if the crop-eligibility file marks v single-phase AND the window start
  motion-representative; validation keeps whole-clip (<= 64 f) windows only; exactly static windows are dropped.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from ..data.graph import compute_graph_structures, compute_same_chain_matrix
from ..models.variants import build_maskT, build_resT
from .common import arch_config, atomic_save, init_s2_from_s1, load_tokenizer, lr_lambda, mixture_weights

MJ, W, MINF = 72, 64, 16
SCHEMA = 'samor_firstframe_window_cache_v2'
EDGES = '8-type kinematic-chain (dataset_unified default; AMENDMENT_R32_EDGES.md)'
SRC = dict(uml_ox='objaverse', uml_mx='mixamo', uml_tb='truebones')


# ------------------------------------------------------------------------------------------------------------ conversion
def clip_world(sid, motions_dir, proc_dir):
    z = np.load(os.path.join(motions_dir, f'{sid}.npz'), allow_pickle=False)
    Wd = z['positions'].astype(np.float64) + z['root_translation_pos'][:, None].astype(np.float64)
    pr = np.load(os.path.join(proc_dir, f'{sid}.npz'), allow_pickle=False)
    return dict(W=Wd, parents=z['parents'].astype(np.int64), names=[str(n) for n in z['joint_names']], name_embs=pr['name_embs'].astype(np.float32),
                name_known=pr['name_known'].astype(bool), fk_tpose=z['fk_tpose'].astype(np.float64),
                caps=[str(z['caption']), str(z['caption_generic']), str(z['caption_detail'])])


def to_original_convention(Wd, scale=1.0):
    P = Wd - (Wd[:, :1] - Wd[:1, :1])                       # root frozen at the frame-0 root (x, y, z)
    P = P * scale
    P[..., 2] -= P[..., 2].min()                              # clip-level floor
    return P


def windows(P, step=W):
    out = []; T = len(P); s = 0
    while s < T:
        e = min(s + W, T); n = e - s
        if n < MINF:
            break
        p = P[s:e]; v = np.zeros_like(p)
        if n > 1:
            v[:-1] = p[1:] - p[:-1]; v[-1] = v[-2]
        pp = np.concatenate([p, np.repeat(p[-1:], W - n, 0)]) if n < W else p
        vv = np.concatenate([v, np.repeat(v[-1:], W - n, 0)]) if n < W else v
        out.append(dict(start=s, n=n, pos=pp.astype(np.float32), vel=vv.astype(np.float32)))
        s += step
    return out


_GRAPH = {}


def graph(parents):
    key = tuple(int(x) for x in parents)
    if key not in _GRAPH:
        par = np.asarray(parents, np.int64).copy(); par[0] = -1; J = len(par)
        d, e = compute_graph_structures(par, use_kinematic_chain=True); sc = compute_same_chain_matrix(par.tolist())
        D = np.zeros((MJ, MJ), np.int64); E = np.zeros((MJ, MJ), np.int64); S = np.zeros((MJ, MJ), np.int64)
        D[:J, :J] = d[:J, :J]; E[:J, :J] = e[:J, :J]; S[:J, :J] = sc[:J, :J]; _GRAPH[key] = (D, E, S)
    return _GRAPH[key]


def batch_inputs(items, dev):
    B = len(items); mo = np.zeros((B, W, MJ, 6), np.float32); tp = np.zeros((B, MJ, 3), np.float32); ne = np.zeros((B, MJ, 512), np.float32)
    nk = np.zeros((B, MJ), bool); jm = np.ones((B, MJ), bool); D = np.zeros((B, MJ, MJ), np.int64); E = np.zeros_like(D); S = np.zeros_like(D)
    for i, it in enumerate(items):
        J = it['pos'].shape[1]; assert J <= MJ
        mo[i, :, :J, :3] = it['pos']; mo[i, :, :J, 3:] = it['vel']; tp[i, :J] = it['pos'][0]; ne[i, :J] = it['name_embs']; nk[i, :J] = it['name_known']; jm[i, :J] = False
        D[i], E[i], S[i] = graph(it['parents'])
    t = lambda a: torch.from_numpy(a).to(dev)    # noqa: E731
    return dict(motion=t(mo), tpose=t(tp), name_embs=t(ne), name_known=t(nk), joint_mask=t(jm), dist=t(D), edge=t(E), same_chain=t(S))


# ------------------------------------------------------------------------------------------------------------ cache
@torch.no_grad()
def build_cache(motions_dir, proc_dir, split_files, crop_eligibility, text_variants, out_dir, tokenizer='ff_s1_ep83', device='cuda',
                weights_dir=None, sids=None, batch=64):
    """split_files: {'train': path, 'val': path} (sid lists). sids: optional {split: [sid, ...]} subset (kept in list order).
    Writes <out_dir>/{train,val}.npz + META.json (schema samor_firstframe_window_cache_v2)."""
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device(device)
    s1, ck, s1_sha, _, wid = load_tokenizer(tokenizer, 'firstframe', weights_dir); s1.to(dev)
    c1 = ck['config']
    assert c1['num_parts'] == 8 and c1['num_quantizers'] == 6 and c1['codebook_size'] == 512 and c1['position_only'] and c1['tpose_from_frame0']
    CROP = np.load(crop_eligibility, allow_pickle=False); CI = {str(s): i for i, s in enumerate(CROP['sid'])}
    TV = np.load(text_variants, allow_pickle=False)
    TE = {sp: {str(s): i for i, s in enumerate(TV[f'{sp}_sid'])} for sp in ('train', 'val')}
    stats = {}
    for split in ('train', 'val'):
        ids = [l.strip() for l in open(split_files[split]) if l.strip()]
        if sids and split in sids:
            keep = set(sids[split]); ids = [s for s in ids if s in keep]
        assert all(s[:6] in SRC for s in ids), 'unknown source prefix'
        cnt = collections.Counter(); rows = []; clips = []
        for ci, sid in enumerate(ids):
            c = clip_world(sid, motions_dir, proc_dir); P = to_original_convention(c['W'], 1.0); F = len(P); J = len(c['parents'])
            r = float(np.linalg.norm(P[0] - P[0, :1], axis=1).max())
            clips.append(dict(sid=sid, J=J, parents=c['parents'], name_embs=c['name_embs'], name_known=c['name_known'], F=F, caps=c['caps']))
            for k, w in enumerate(windows(P)):
                cnt[f'{SRC[sid[:6]]}/windows'] += 1
                if F <= W:
                    vm = np.ones(3, bool)
                elif split == 'train':
                    i = CI[sid]; ts = w['start'] // 4
                    vm = CROP['elig_text'][i] & (ts < CROP['starts_ok'].shape[1] and bool(CROP['starts_ok'][i, ts]))
                else:
                    vm = np.zeros(3, bool)
                if not vm.any():
                    cnt[f'{SRC[sid[:6]]}/drop_no_text'] += 1; continue
                if np.abs(w['pos'][:w['n']] - w['pos'][:1]).max() < 1e-4 * r:
                    cnt[f'{SRC[sid[:6]]}/drop_static'] += 1; continue
                rows.append(dict(w, ci=ci, k=k, vm=vm, emb=TV[f'{split}_embs'][TE[split][sid]], parents=c['parents'], name_embs=c['name_embs'],
                                 name_known=c['name_known']))
                cnt[f'{SRC[sid[:6]]}/kept'] += 1
        N = len(rows); tok = np.zeros((N, 16, 8, 6), np.int16); anchor = np.zeros((N, MJ, 3), np.float32)
        for a in range(0, N, batch):
            bi = batch_inputs(rows[a:a + batch], dev)
            idx = s1.encode(bi['motion'], bi['tpose'], bi['dist'], bi['edge'], bi['same_chain'], bi['joint_mask'], name_embs=bi['name_embs']).cpu().numpy()
            assert idx.shape[1:] == (16, 8, 6), idx.shape
            tok[a:a + batch] = idx; anchor[a:a + batch] = bi['tpose'].cpu().numpy()
        nfr = np.array([r_['n'] for r_ in rows], np.int32); ntok = (nfr + 3) // 4; tv = np.arange(16)[None] < ntok[:, None]
        fp = np.array([hashlib.sha1(anchor[i].tobytes()).hexdigest()[:16] for i in range(N)])
        Cn = len(clips); par = np.full((Cn, MJ), -2, np.int64); ne = np.zeros((Cn, MJ, 512), np.float16); nk = np.zeros((Cn, MJ), bool)
        for i, c in enumerate(clips):
            par[i, :c['J']] = c['parents']; ne[i, :c['J']] = c['name_embs']; nk[i, :c['J']] = c['name_known']
        out = dict(tokens=tok, token_valid=tv, anchor=anchor, anchor_fp=fp, clip=np.array([r_['ci'] for r_ in rows], np.int32), win=np.array([r_['k'] for r_ in rows], np.int32),
                   start=np.array([r_['start'] for r_ in rows], np.int32), n_frames=nfr,
                   text=(np.stack([r_['emb'] for r_ in rows]) if rows else np.zeros((0, 3, 768))).astype(np.float16),
                   variant_ok=np.stack([r_['vm'] for r_ in rows]) if rows else np.zeros((0, 3), bool),
                   clip_sid=np.array([c['sid'] for c in clips]), clip_source=np.array([SRC[c['sid'][:6]] for c in clips]), clip_J=np.array([c['J'] for c in clips], np.int32),
                   clip_parents=par, clip_name_embs=ne, clip_name_known=nk, clip_frames=np.array([c['F'] for c in clips], np.int32), clip_caps=np.array([c['caps'] for c in clips]))
        np.savez(os.path.join(out_dir, f'{split}.npz'), **out)
        stats[split] = dict(clips=Cn, windows=N, tokens_valid=int(tv.sum()), counts=dict(cnt), token_range=[int(tok.min()), int(tok.max())] if N else None,
                            finite_anchor=bool(np.isfinite(anchor).all()), by_source={s: int(sum(1 for r_ in rows if clips[r_['ci']]['sid'][:6] == p)) for p, s in SRC.items()})
    meta = dict(schema=SCHEMA, edges=EDGES, t_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), s1=wid, s1_sha256=s1_sha, window=64, fps=30, down_t=2,
                tokens_per_window=16, parts=8, levels=6, codebook=512, root_slot=False,
                anchor='window frame-0 absolute positions (root frozen at clip frame-0 root, clip floor 0)', scale=1.0,
                velocity='chunk-local forward difference, v[-1]=v[-2]', text='CLIP ViT-L/14 pooled, L2-normalised (caption, generic, detail) = text-variant rows',
                sources=f'split lists {sorted(os.path.basename(p) for p in split_files.values())}' + (' (sid subset)' if sids else ''),
                splits=f"train list {os.path.basename(split_files['train'])} / val list {os.path.basename(split_files['val'])}; test never read",
                inputs=dict(motions_dir=motions_dir, proc_dir=proc_dir,
                crop_eligibility=crop_eligibility, text_variants=text_variants), stats=stats)
    meta['cache_key'] = cache_key(meta, os.path.join(out_dir, 'train.npz'))
    meta['s1_sha256_after'] = s1_sha
    with open(os.path.join(out_dir, 'META.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    return meta


def _encode_rows(s1, rows, dev, batch=64):
    N = len(rows); tok = np.zeros((N, 16, 8, 6), np.int16); anchor = np.zeros((N, MJ, 3), np.float32)
    for a in range(0, N, batch):
        bi = batch_inputs(rows[a:a + batch], dev)
        tok[a:a + batch] = s1.encode(bi['motion'], bi['tpose'], bi['dist'], bi['edge'], bi['same_chain'], bi['joint_mask'], name_embs=bi['name_embs']).cpu().numpy()
        anchor[a:a + batch] = bi['tpose'].cpu().numpy()
    return tok, anchor


def _clip_arrays(clips, with_split=True):
    Cn = len(clips); par = np.full((Cn, MJ), -2, np.int64); ne = np.zeros((Cn, MJ, 512), np.float16); nk = np.zeros((Cn, MJ), bool)
    for i, c in enumerate(clips):
        par[i, :c['J']] = c['parents']; ne[i, :c['J']] = c['name_embs']; nk[i, :c['J']] = c['name_known']
    out = dict(clip_sid=np.array([c['sid'] for c in clips]), clip_source=np.array([SRC[c['sid'][:6]] for c in clips]), clip_J=np.array([c['J'] for c in clips], np.int32),
               clip_parents=par, clip_name_embs=ne, clip_name_known=nk, clip_frames=np.array([c['F'] for c in clips], np.int32), clip_caps=np.array([c['caps'] for c in clips]))
    if with_split:
        out['clip_split'] = np.array([c['split'] for c in clips])
    return out


def _variant_embs(caption_dirs, sid):
    return np.stack([np.load(os.path.join(d, f'{sid}.npz'), allow_pickle=True)['embs'][0] for d in caption_dirs]).astype(np.float32)


@torch.no_grad()
def build_group_cache(motions_dir, proc_dir, split_files, caption_dirs, group_list, out_dir, tokenizer='ff_s1_ep83', device='cuda', weights_dir=None,
                      starts='start0', group='r33_gait_phase_v1'):
    """Group window cache from an explicit clip-id list. Clips are taken in split order
    (train, val, test) and list order; a clip whose main caption is not a single cyclic gait (GAIT and not STAGE) is excluded, as in the research
    builder; variant v valid iff its text passes the same rule. starts='start0': only the start-0 window (= the first-window convention; what the
    EXPO recipe trains on); 'stride4': starts 0, 4, 8, ... while >= 32 real frames remain, WITHOUT the research per-window paw-swing filter (it
    needs foot maps; not packaged), so stride-4 rows beyond start 0 can differ from the research group cache."""
    from .crop_rule import GAIT, STAGE, gait_text_ok
    os.makedirs(out_dir, exist_ok=True); dev = torch.device(device)
    s1, ck, s1_sha, _, wid = load_tokenizer(tokenizer, 'firstframe', weights_dir); s1.to(dev)
    want = [l.strip() for l in open(group_list) if l.strip() and not l.startswith('#')] if not group_list.endswith('.json') else json.load(open(group_list))['clips']
    want = set(want); cnt = collections.Counter(); rows, clips, audit = [], [], []
    for split in ('train', 'val', 'test'):
        if split not in split_files:
            continue
        for sid in [l.strip() for l in open(split_files[split]) if l.strip()]:
            if sid not in want:
                continue
            c = clip_world(sid, motions_dir, proc_dir); caps = c['caps']; a = dict(sid=sid, split=split, caption=caps[0])
            if not gait_text_ok(caps[0]):
                a['excluded'] = 'caption not a single cyclic gait'; audit.append(a); cnt['excl_caption'] += 1; continue
            P = to_original_convention(c['W'], 1.0); F = len(P)
            vm = np.array([gait_text_ok(t) for t in caps]); ci = len(clips)
            clips.append(dict(sid=sid, J=len(c['parents']), parents=c['parents'], name_embs=c['name_embs'], name_known=c['name_known'], F=F, caps=caps, split=split))
            emb = _variant_embs(caption_dirs, sid)
            st_list = [0] if starts == 'start0' else (list(range(0, max(1, F - 32 + 1), 4)) if F >= 32 else [0])
            for k, s in enumerate(st_list):
                w = windows(P[s:])[0]
                rows.append(dict(w, start=s, ci=ci, k=k, vm=vm, emb=emb, parents=c['parents'], name_embs=c['name_embs'], name_known=c['name_known']))
            a.update(kept_windows=len(st_list), variants_ok=vm.tolist()); audit.append(a); cnt['clips_kept'] += 1; cnt['windows'] += len(st_list)
    cnt['listed_not_found'] = len(want - {c['sid'] for c in clips} - {a['sid'] for a in audit})
    N = len(rows); tok, anchor = _encode_rows(s1, rows, dev)
    nfr = np.array([x['n'] for x in rows], np.int32); tv = np.arange(16)[None] < ((nfr + 3) // 4)[:, None]
    out = dict(tokens=tok, token_valid=tv, anchor=anchor, anchor_fp=np.array([hashlib.sha1(anchor[i].tobytes()).hexdigest()[:16] for i in range(N)]),
               clip=np.array([x['ci'] for x in rows], np.int32), win=np.array([x['k'] for x in rows], np.int32), start=np.array([x['start'] for x in rows], np.int32), n_frames=nfr,
               text=np.stack([x['emb'] for x in rows]).astype(np.float16), variant_ok=np.stack([x['vm'] for x in rows]), **_clip_arrays(clips))
    np.savez(os.path.join(out_dir, 'train.npz'), **out)
    meta = dict(schema=SCHEMA, group=group, splits=[x for x in ('train', 'val', 'test') if x in split_files], t_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), s1=wid,
                s1_sha256=s1_sha, s1_sha256_after=s1_sha, edges='8-type kinematic-chain', window=64, fps=30, tokens_per_window=16, parts=8, levels=6, codebook=512, root_slot=False,
                scale=1.0, anchor='window frame-0 absolute positions (root frozen at clip frame-0 root, clip floor 0)',
                starts=('start 0 only (R32 window-0 convention)' if starts == 'start0' else '0,4,8,... while >= 32 real frames remain; no per-window swing filter (package)'),
                text='per-clip caption / generic / detail embedding files; variant valid iff single cyclic gait text', counts=dict(cnt), clips=len(clips), windows=N,
                windows_start0=int((out['start'] == 0).sum()), token_range=[int(tok.min()), int(tok.max())] if N else None, gait_regex=GAIT.pattern, stage_regex=STAGE.pattern,
                clip_list=os.path.basename(group_list))
    meta['cache_key'] = _key(meta, os.path.join(out_dir, 'train.npz'), ('schema', 'group', 's1_sha256', 'window', 'fps', 'scale', 'anchor', 'starts'))
    with open(os.path.join(out_dir, 'META.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(out_dir, 'clip_audit.json'), 'w') as f:
        json.dump(audit, f, indent=1)
    return meta


def _key(meta, train_npz, fields):
    with open(train_npz, 'rb') as f:
        head = f.read(1 << 20)
    return hashlib.sha256(json.dumps({k: meta[k] for k in fields}, sort_keys=True).encode() + head).hexdigest()[:16]


def cache_key(meta, train_npz):
    """the research cache key: sha256(json of schema / s1_sha256 / window / fps / scale / anchor + first MiB of train.npz)[:16]."""
    with open(train_npz, 'rb') as f:
        head = f.read(1 << 20)
    return hashlib.sha256(json.dumps({k: meta[k] for k in ('schema', 's1_sha256', 'window', 'fps', 'scale', 'anchor')}, sort_keys=True).encode() + head).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------------ training
def train(C, device='cuda', weights_dir=None):
    """First-frame trainer with optional gait-group sampling:
    * C['init_from'] / C['init_ema_from']: start online / EMA weights from an existing first-frame snapshot (strict; family, tokenizer,
      root_slot and kind checked); fresh AdamW and schedule; C['ema_step_offset'] continues the EMA warm-up count;
    * C['group'] = {cache_dir, per_batch, start0_only}: each step per_batch of the batch_size samples come from a separate window cache
      (e.g. the verified single-gait quadruped group), clip-uniform then window-uniform within a clip (start0_only: only start == 0 rows);
      the rest from the unchanged base mixture; loss = masked-token-weighted mean of both parts.
    C: config dict (samor/configs/train/firstframe_*.json). Returns the history dict."""
    random.seed(C['seed']); np.random.seed(C['seed']); torch.manual_seed(C['seed']); torch.cuda.manual_seed_all(C['seed'])
    dev = torch.device(device); KIND = C['kind']; LOG = C['log_dir']; os.makedirs(f'{LOG}/snaps', exist_ok=True)
    META = json.load(open(f"{C['cache_dir']}/META.json"))
    s1, ck1, s1_sha, _, _ = load_tokenizer(C.get('tokenizer', 'ff_s1_ep83'), 'firstframe', weights_dir)
    if META['s1_sha256'] != s1_sha or META['root_slot'] is not False:
        raise ValueError('cache was not built with this first-frame tokenizer / is not root-free')
    c1 = ck1['config']
    D = {s: np.load(f"{C['cache_dir']}/{s}.npz", allow_pickle=False) for s in ('train', 'val')}

    def tens(s):
        z = D[s]; n = len(z['clip'])
        par = z['clip_parents']; G_ = [graph(par[i][par[i] > -2]) for i in range(len(par))]
        return dict(n=n, idx=torch.from_numpy(z['tokens'].astype(np.int64)).to(dev), tv=torch.from_numpy(np.repeat(z['token_valid'][:, :, None], 8, 2)).to(dev),
                    anchor=torch.from_numpy(z['anchor']).to(dev), clip=torch.from_numpy(z['clip'].astype(np.int64)).to(dev),
                    text=torch.from_numpy(z['text'].astype(np.float32)).to(dev), vok=torch.from_numpy(z['variant_ok']).to(dev),
                    ne=torch.from_numpy(z['clip_name_embs'].astype(np.float32)).to(dev), nk=torch.from_numpy(z['clip_name_known']).to(dev),
                    jm=torch.from_numpy(np.arange(MJ)[None] >= z['clip_J'][:, None]).to(dev),
                    dist=torch.from_numpy(np.stack([g[0] for g in G_])).to(dev), edge=torch.from_numpy(np.stack([g[1] for g in G_])).to(dev),
                    sc=torch.from_numpy(np.stack([g[2] for g in G_])).to(dev), sid=[str(x) for x in z['clip_sid']], src=[str(x) for x in z['clip_source']])
    TR, VA = tens('train'), tens('val')
    GRP = C.get('group'); GT_ = None; GM = None
    if GRP:
        GM = json.load(open(f"{GRP['cache_dir']}/META.json"))
        if GM['s1_sha256'] != s1_sha or GM['root_slot'] is not False:
            raise ValueError('group cache was not built with this first-frame tokenizer / is not root-free')
        D['group'] = np.load(f"{GRP['cache_dir']}/train.npz", allow_pickle=False); GT_ = tens('group')
        gcl = GT_['clip'].cpu().numpy(); gst = D['group']['start']; okr = (gst == 0) if GRP.get('start0_only') else np.ones(len(gcl), bool)
        gnw = np.bincount(gcl[okr], minlength=len(GT_['sid'])); gw = np.where(okr, 1.0 / np.maximum(gnw[gcl], 1), 0.0); W_GROUP = torch.tensor(gw / gw.sum(), dtype=torch.double)
        print(f"[group] {GM.get('group')} key {GM['cache_key']} rows used {int(okr.sum())} / {len(gcl)} clips {int((gnw > 0).sum())} per_batch {GRP['per_batch']} "
              f"start0_only {bool(GRP.get('start0_only'))}", flush=True)
    if C.get('val_sids_file'):
        keep = set(open(C['val_sids_file']).read().split()); kc = [i for i, s in enumerate(VA['sid']) if s in keep]
        w = torch.isin(VA['clip'], torch.tensor(kc, device=dev, dtype=torch.long)).nonzero()[:, 0]
        VA = {k: (v[w] if torch.is_tensor(v) and v.shape[0] == VA['n'] else v) for k, v in VA.items()}; VA['n'] = int(len(w))
    meta_c = json.load(open(C['clip_meta'])); cl = TR['clip'].cpu().numpy()
    W_SAMPLE, shares = mixture_weights(cl, {c: meta_c[TR['sid'][c]] for c in set(cl.tolist())}, C['source_weights'], C['type_alpha'])
    print(f"[data] train {TR['n']} windows / {len(TR['sid'])} clips; val {VA['n']} windows; mixture clip shares {shares}", flush=True)
    mcfg = arch_config(C.get('arch_config'))
    for k in ('num_parts', 'num_quantizers', 'codebook_size'):
        mcfg[k] = c1[k]
    mcfg['root_slot'] = False; mcfg.update(C.get('arch_override') or {})
    for k in ('root_norm', 'root_schema', 'root_head_upsample', 'root_codebook'):      # rest-family root keys: inert without a root slot
        mcfg.pop(k, None)
    for k in ('token_cache_train', 'token_cache_val', 'stage1_path', 'log_dir'):
        mcfg.pop(k, None)
    model = build_maskT(mcfg) if KIND == 'maskT' else build_resT(mcfg)
    init_s2_from_s1(model, KIND, ck1['model_state_dict'], 'shared')
    if C.get('init_from'):
        ci = torch.load(C['init_from'], map_location='cpu', weights_only=True)
        if not (ci.get('family') == 'firstframe' and ci.get('root_slot') is False and ci.get('tokenizer_sha256') == s1_sha and ci.get('kind') == KIND):
            raise ValueError(f"init_from {C['init_from']} is not a first-frame {KIND} snapshot of this tokenizer")
        model.load_state_dict(ci['model_state_dict'], strict=True); print('[init] online <-', C['init_from'], 'step', ci.get('step'), flush=True)
    model.to(dev)
    EMA = copy.deepcopy(model).eval(); [p.requires_grad_(False) for p in EMA.parameters()]; ED = float(C['ema'])
    if C.get('init_ema_from'):
        EMA.load_state_dict(torch.load(C['init_ema_from'], map_location='cpu', weights_only=True)['model_state_dict'], strict=True); EMA.to(dev)
    EMA_STEP0 = int(C.get('ema_step_offset', 0))
    opt = torch.optim.AdamW(model.parameters(), lr=C['lr'], weight_decay=C['weight_decay']); MAXS = int(C['max_steps'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(C['warmup'], MAXS, C['lr_floor']))
    crit = nn.CrossEntropyLoss(label_smoothing=C['label_smoothing']); CB = model.codebook_size; MASK_ID = getattr(model, 'mask_token_id', CB); R = 6
    G = torch.Generator(device=dev).manual_seed(int(C['seed']) * 31 + 7); TVP = torch.tensor(C['text_variant_p'], device=dev)
    MS = collections.Counter()

    def rig(T, sel, train_):
        c = T['clip'][sel]; tp = T['anchor'][sel].clone(); jm = T['jm'][c]
        if train_ and C['jitter_p'] > 0:
            j = (torch.rand(len(sel), device=dev, generator=G) < C['jitter_p']).float()[:, None, None]
            tp = tp + j * torch.randn(tp.shape, device=dev, generator=G) * C['jitter_sigma'] * 0.94 * (~jm).float()[..., None]
        ne, nk = T['ne'][c].clone(), T['nk'][c].clone()
        if train_ and C['name_dropout'] > 0:
            dr = (torch.rand(nk.shape, device=dev, generator=G) < C['name_dropout']) & ~jm; ne = ne.masked_fill(dr[..., None], 0.0); nk = nk & ~dr
        return dict(tpose=tp, name_embs=ne, name_known=nk, mask=jm, dist=torch.clamp(T['dist'][c], 0, 20), edge=torch.clamp(T['edge'][c], 0, 7), same_chain=T['sc'][c])

    def text(T, sel, train_, variant=0):
        if train_:
            p = TVP[None].expand(len(sel), -1) * T['vok'][sel].float(); v = torch.multinomial(p, 1, generator=G)[:, 0]
        else:
            v = torch.full((len(sel),), variant, device=dev, dtype=torch.long)
        t = T['text'][sel, v].clone(); ok = T['vok'][sel, v]
        if train_:
            t[torch.rand(len(sel), device=dev, generator=G) < C['cond_drop_prob']] = 0.0
        return t, ok

    def masks(Bn, Tn, K, tv, train_):
        r = torch.rand(Bn, device=dev, generator=G); rp = torch.cos(r * math.pi * 0.5); forced = torch.zeros(Bn, dtype=torch.bool, device=dev)
        if train_ and C['force_mask_prob'] > 0:
            forced = torch.rand(Bn, device=dev, generator=G) < C['force_mask_prob']; rp[forced] = 1.0
        nf = torch.round(rp * Tn).clamp(min=1).long(); mt = (torch.rand(Bn, Tn, device=dev, generator=G).argsort(-1) < nf[:, None])[..., None].expand(Bn, Tn, K)
        nr = torch.round(rp * Tn * K).clamp(min=1).long(); ms = (torch.rand(Bn, Tn * K, device=dev, generator=G).argsort(-1) < nr[:, None]).reshape(Bn, Tn, K)
        m = mt | (ms & ~mt)
        if train_:
            nv = tv.any(-1).sum(1); use = torch.rand(Bn, device=dev, generator=G) < C['prefix_prob']; k = torch.randint(1, C['prefix_kmax'] + 1, (Bn,), device=dev, generator=G)
            k = torch.where(use, torch.minimum(k, (nv - 1).clamp(min=0)), torch.zeros_like(k))
        else:
            k = torch.zeros(Bn, dtype=torch.long, device=dev)
        m = m & ~(torch.arange(Tn, device=dev)[None] < k[:, None])[..., None] & tv
        return m, forced, k

    def bert(ids, m):
        inp = ids.clone(); mr = (torch.rand(m.shape, device=dev, generator=G) < 0.1) & m; inp[mr] = torch.randint(0, CB, ids.shape, device=dev, generator=G)[mr]
        rem = m & ~mr; inp[(torch.rand(m.shape, device=dev, generator=G) < 0.88) & rem] = MASK_ID; return inp

    def fwd(net, inp, rb, te, tv, q=None):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            if q is None:
                return net(inp, rb['tpose'], rb['name_embs'], te, rb['dist'], rb['edge'], rb['same_chain'], rb['mask'], token_valid=tv).float()
            return net(inp, q, rb['tpose'], rb['name_embs'], te, rb['dist'], rb['edge'], rb['same_chain'], rb['mask'], token_valid=tv).float()

    def loss(net, T, sel, train_, full_mask=False, variant=0):
        ids, tv = T['idx'][sel], T['tv'][sel]; rb = rig(T, sel, train_); te, ok = text(T, sel, train_, variant)
        if not train_:
            tv = tv & ok[:, None, None]
        if KIND == 'maskT':
            l0 = ids[..., 0]; Bn, Tn, K = l0.shape
            if full_mask:
                m = tv.clone(); inp = l0.masked_fill(m, MASK_ID)
            else:
                m, forced, k = masks(Bn, Tn, K, tv, train_); inp = bert(l0, m)
                if train_:
                    MS['samples'] += Bn; MS['forced'] += int(forced.sum()); MS['prefix'] += int((k > 0).sum()); MS['masked_tokens'] += int(m.sum()); MS['valid_tokens'] += int(tv.sum())
            lg = fwd(net, inp, rb, te, tv)
            if m.sum() == 0:
                return 0.0 * lg.sum(), 0, 0
            return crit(lg[m], l0[m]), int(m.sum()), int((lg[m].argmax(-1) == l0[m]).sum())
        Bn = ids.shape[0]; rep = lambda x: x.unsqueeze(0).expand(R - 1, *x.shape).reshape((R - 1) * Bn, *x.shape[1:])   # noqa: E731
        q = torch.arange(1, R, device=dev).repeat_interleave(Bn); fi, tvr = rep(ids), rep(tv); rbr = {k_: rep(v) for k_, v in rb.items()}
        lg = fwd(net, fi, rbr, rep(te), tvr, q); tg = fi.gather(-1, q[:, None, None, None].expand(-1, fi.shape[1], fi.shape[2], 1)).squeeze(-1)
        return crit(lg[tvr], tg[tvr]), int(tvr.sum()), int((lg[tvr].argmax(-1) == tg[tvr]).sum())

    @torch.no_grad()
    def validate(net):
        net.eval(); out = {}
        fams = [('mix_caption', False, 0), ('full_caption', True, 0), ('full_generic', True, 1)] if KIND == 'maskT' else [('all_q', False, 0)]
        for name, fm, var in fams:
            G.manual_seed(int(C['val_seed'])); ls, n, cr = 0.0, 0, 0
            for a_ in range(0, VA['n'], 64):
                sel = torch.arange(a_, min(a_ + 64, VA['n']), device=dev); l, m, c = loss(net, VA, sel, False, fm, var); ls += float(l) * m; n += m; cr += c
            out[name] = dict(ce=ls / max(n, 1), acc=cr / max(n, 1), n=n)
        net.train(); return out

    def snap(step):
        for net, sfx in ((model, ''), (EMA, '_ema')):
            atomic_save(dict(model_state_dict=net.state_dict(), config=mcfg, train_config=C, kind=KIND, step=step, family='firstframe', root_slot=False,
                             tokenizer_sha256=s1_sha, cache_key=META['cache_key'], cache_schema=META['schema'], weights='ema' if sfx else 'online',
                             group_cache_key=(GM['cache_key'] if GRP else None), group=GRP, init_from=C.get('init_from')),
                        f'{LOG}/snaps/step{step}{sfx}.pth')

    hist = []; t0 = time.time(); model.train(); B = int(C['batch_size']); losses = []
    for step in range(1, MAXS + 1):
        nb = B - (int(GRP['per_batch']) if GRP else 0)
        sel = torch.multinomial(W_SAMPLE, nb, replacement=True, generator=None).to(dev)
        l, m, c = loss(model, TR, sel, True)
        if GRP:
            sg = torch.multinomial(W_GROUP, int(GRP['per_batch']), replacement=True, generator=None).to(dev); l2, m2, c2 = loss(model, GT_, sg, True)
            l = (l * m + l2 * m2) / max(m + m2, 1); m, c = m + m2, c + c2
        opt.zero_grad(set_to_none=True); l.backward()
        if C['grad_clip'] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), C['grad_clip'])
        opt.step(); sched.step(); losses.append(float(l))
        with torch.no_grad():
            d = min(ED, (1.0 + step + EMA_STEP0) / (10.0 + step + EMA_STEP0)); ep = list(EMA.parameters()); torch._foreach_mul_(ep, d); torch._foreach_add_(ep, [p.detach() for p in model.parameters()], alpha=1 - d)
        if step % 200 == 0:
            print(f'step {step} loss {float(l):.4f} acc {c / max(m, 1):.3f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s', flush=True)
        if step % int(C['val_every']) == 0 or step == MAXS:
            v = validate(model); ve = validate(EMA); hist.append(dict(step=step, online=v, ema=ve)); print('[val]', step, json.dumps(v), flush=True)
            json.dump(dict(history=hist, train_loss=losses, mask_stats=dict(MS), forced_rate=MS['forced'] / max(MS['samples'], 1), prefix_rate=MS['prefix'] / max(MS['samples'], 1),
                           masked_frac=MS['masked_tokens'] / max(MS['valid_tokens'], 1)), open(f'{LOG}/history.json', 'w'), indent=1)
        if step in [int(s) for s in C['ckpt_steps']]:
            snap(step); print('[snap]', step, flush=True)
    print('TRAIN_DONE', round(time.time() - t0, 1), flush=True)
    return dict(history=hist, train_loss=losses)
