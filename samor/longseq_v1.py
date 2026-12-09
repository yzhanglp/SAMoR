"""Long-sequence encoding and decoding for the SAMoR rest tokenizer (9 slots).

Token grid: token n covers frames [4n, 4n+4); a clip of T frames has N = ceil(T/4) tokens.

Windows are 16 tokens (64 frames):
- starts are 0, h, 2h, ... while start + 16 < N, plus a final start N - 16 (token aligned);
- a window running past the clip end is padded with the last frame and masked by seq_len, exactly as the loader pads
  short clips;
- N <= 16 gives one window.

Encode (GT -> tokens; reconstruction / caches):
- 'E0': h = 16, independent windows, first-come ownership;
- 'E1': h = 8, context windows, mid-overlap ownership (each window keeps its central tokens).

Decode (ANY token sequence (N, K+1, R) -> frames; GT-encoded or generated):
- 'D0': h = 16, hard (first-come ownership);
- 'D1': h = 8, keep-center (mid ownership);
- 'D2': D1 + 16-frame linear crossfades centred on each ownership switch;
- 'D3': h = 8, periodic Hann (sin^2) overlap-add, normalised by the summed weight;
- 'D4': h = 4, the same.

Root:
- decoded per-frame [dx, dy, h] are combined with the body's weights;
- xy is integrated ONCE from one start_xy;
- height is absolute;
- no per-window reset and no GT input of any kind.

`decode_long` takes ONLY tokens + rig + start_xy (+ policy and depth); see DECODE_ALLOWED_INPUTS."""
import inspect, math, hashlib, json
import numpy as np
import torch

W_TOK = 16          # tokens per window
W_FR = 64           # frames per window
STRATEGY_FORMAT = 'samor_longseq_v1'
ENC = {'E0': dict(hop=16, own='first'), 'E1': dict(hop=8, own='mid')}
DEC = {'D0': dict(hop=16, own='first', blend=None), 'D1': dict(hop=8, own='mid', blend=None),
       'D2': dict(hop=8, own='mid', blend='xfade16'), 'D3': dict(hop=8, own=None, blend='hann'),
       'D4': dict(hop=4, own=None, blend='hann')}


def n_tokens(T, down=4):
    return int(math.ceil(T / down))


def window_starts_tok(N, hop):
    """Token starts of the 16-token windows covering N tokens (see the module docstring)."""
    if N <= W_TOK:
        return [0]
    st = list(range(0, N - W_TOK, hop))
    if not st or st[-1] + W_TOK < N:
        st.append(N - W_TOK)
    return sorted(set(st))


def ownership(starts, N, rule):
    """Owned token range [a_k, b_k) of each window. 'first': a_k = end of the previous window (or its own start, whichever
    is later), b_k = its end. 'mid': the boundary between consecutive windows is the floor midpoint of their overlap."""
    ends = [min(s + W_TOK, N) for s in starts]
    if rule == 'first':
        a = [0] + [max(starts[k], ends[k - 1]) for k in range(1, len(starts))]
        return list(zip(a, ends))
    if rule == 'mid':
        bnd = [(starts[k] + ends[k - 1]) // 2 for k in range(1, len(starts))]
        a = [0] + bnd; b = bnd + [N]
        return list(zip(a, b))
    raise ValueError(rule)


def frame_weights(policy, N, T):
    """(n_windows, T) float64 weights of each decode window over the clip frames (rows sum > 0 on every frame),
    plus the window token starts and the seam frames (window starts/ends inside (0, T) and ownership switches)."""
    p = DEC[policy]; starts = window_starts_tok(N, p['hop'])
    Wt = np.zeros((len(starts), T))
    seams = set()
    for k, s in enumerate(starts):
        for f in (4 * s, 4 * (s + W_TOK)):
            if 0 < f < T:
                seams.add(f)
    if p['blend'] == 'hann':
        n = np.arange(W_FR); w = np.sin(np.pi * (n + 0.5) / W_FR) ** 2
        for k, s in enumerate(starts):
            f0 = 4 * s; f1 = min(f0 + W_FR, T)
            Wt[k, f0:f1] = w[:f1 - f0]
    else:
        own = ownership(starts, N, p['own'])
        for k, (a, b) in enumerate(own):
            Wt[k, 4 * a:min(4 * b, T)] = 1.0
            if k > 0 and 0 < 4 * a < T:
                seams.add(4 * a)
        if p['blend'] == 'xfade16':
            for k in range(1, len(starts)):
                sw = 4 * own[k][0]
                if not 0 < sw < T:
                    continue
                lo, hi = max(sw - 8, 4 * starts[k]), min(sw + 8, 4 * (starts[k - 1] + W_TOK), T)
                r = (np.arange(lo, hi) - (sw - 8) + 0.5) / 16.0          # 0 -> 1 across [sw-8, sw+8)
                r = np.clip(r, 0, 1)
                Wt[k, lo:hi] = r; Wt[k - 1, lo:hi] = 1 - r
    assert (Wt.sum(0) > 0).all(), 'a frame has no decode window'
    return Wt, starts, sorted(seams)


# ---------------------------------------------------------------------------------------------------------------------
# GT side: window items sliced from one long load of the clip (identical to the loader's own window, tested)
# ---------------------------------------------------------------------------------------------------------------------
RIG_KEYS = ('tpose', 'name_embs', 'name_known', 'dist', 'edge', 'same_chain', 'mask')


def slice_window(long_item, f0, T):
    """The 64-frame window starting at frame f0 of a clip of T real frames, from an item loaded with window >= f0 + 64
    (last-frame padding, root features invalid past the clip). seq_len = min(64, T - f0)."""
    x = long_item
    if x['motion'].shape[0] < f0 + W_FR:
        raise ValueError('long item too short for this window')
    o = {k: x[k] for k in RIG_KEYS}
    o['motion'] = x['motion'][f0:f0 + W_FR]
    sl = min(W_FR, T - f0)
    if sl <= 0:
        raise ValueError('window starts past the clip')
    rf = np.array(x['root_feat'][f0:f0 + W_FR], dtype=np.float32, copy=True)
    rv = np.array(x['root_valid'][f0:f0 + W_FR], copy=True)
    o['root_feat'] = rf; o['root_valid'] = rv; o['seq_len'] = sl
    return o


def _batch(items, device):
    def col(k, dt):
        return torch.stack([torch.as_tensor(np.asarray(x[k])) for x in items]).to(device=device, dtype=dt)
    b = dict(motion=col('motion', torch.float32), tpose=col('tpose', torch.float32), dist=col('dist', torch.long),
             edge=col('edge', torch.long), same_chain=col('same_chain', torch.long), mask=col('mask', torch.bool),
             name_embs=col('name_embs', torch.float32), name_known=col('name_known', torch.bool),
             root_feat=col('root_feat', torch.float32), root_valid=col('root_valid', torch.bool),
             seq_len=torch.tensor([int(x['seq_len']) for x in items], device=device))
    return b


@torch.no_grad()
def encode_windows(s1, items, device):
    b = _batch(items, device)
    return s1.encode(b['motion'], b['tpose'], b['dist'], b['edge'], b['same_chain'], b['mask'], name_embs=b['name_embs'],
                     name_known=b['name_known'], root_feat=b['root_feat'], root_valid=b['root_valid'])      # (n,16,K+1,R)


@torch.no_grad()
def encode_long(s1, long_item, T, policy, device):
    """GT -> token sequence (N, K+1, R) with encode policy 'E0' / 'E1'. Also returns the raw per-window indices."""
    N = n_tokens(T); p = ENC[policy]; starts = window_starts_tok(N, p['hop'])
    idx = encode_windows(s1, [slice_window(long_item, 4 * s, T) for s in starts], device)
    out = torch.empty((N,) + tuple(idx.shape[2:]), dtype=idx.dtype, device=idx.device)
    for k, (a, b) in enumerate(ownership(starts, N, p['own'])):
        out[a:b] = idx[k, a - starts[k]:b - starts[k]]
    return out, idx, starts


# ---------------------------------------------------------------------------------------------------------------------
# Decode side: tokens + rig + start_xy ONLY
# ---------------------------------------------------------------------------------------------------------------------
DECODE_ALLOWED_INPUTS = ('s1', 'tokens', 'rig', 'n_frames', 'policy', 'start_xy', 'depth', 'root_depth', 'device')


def _truncate(tok, depth, root_depth, K):
    t = tok.clone()
    R = t.shape[-1]
    if depth is not None and depth < R:
        t[..., depth:] = -1
    if root_depth is not None and root_depth < R:
        t[..., K, root_depth:] = -1
    return t


@torch.no_grad()
def decode_long(s1, tokens, rig, n_frames, policy='D3', start_xy=None, depth=None, root_depth=None, device='cuda'):
    """tokens (N, K+1, R) long, N = ceil(n_frames/4); rig: dict of RIG_KEYS for ONE rig (unbatched arrays/tensors).
    Returns dict(body (T,J_pad,3) root-relative, root_feat (T,3) de-normalised [dx,dy,h], root_path (T,3), weights info).
    depth: keep RVQ levels < depth on every slot; root_depth: on the root slot only."""
    T = int(n_frames); N = tokens.shape[0]
    if N != n_tokens(T):
        raise ValueError(f'{N} tokens for {T} frames')
    K = s1.num_parts
    tok = _truncate(tokens.to(device).long(), depth, root_depth, K)
    Wt, starts, seams = frame_weights(policy, N, T)
    win = []
    for s in starts:
        w = tok[s:s + W_TOK]
        win.append(w)
    L = min(W_TOK, N)
    ids = torch.stack([w[:L] for w in win])                                         # (n, L, K+1, R)
    n = ids.shape[0]
    rb = {k: torch.as_tensor(np.asarray(rig[k])).unsqueeze(0).expand(n, *np.asarray(rig[k]).shape).to(device) for k in RIG_KEYS}
    rb['tpose'] = rb['tpose'].float(); rb['name_embs'] = rb['name_embs'].float(); rb['mask'] = rb['mask'].bool()
    rb['name_known'] = rb['name_known'].bool()
    for k in ('dist', 'edge', 'same_chain'):
        rb[k] = rb[k].long()
    _, pos, root = s1.decode(ids, rb['tpose'], rb['dist'], rb['edge'], rb['same_chain'], rb['mask'], return_root=True,
                             name_embs=rb['name_embs'], name_known=rb['name_known'])
    pos = pos.float().cpu().numpy(); feat = root['feat'].float().cpu().numpy()      # (n, 4L, J, 3), (n, 4L, 3)
    J = pos.shape[2]
    accP = np.zeros((T, J, 3)); accF = np.zeros((T, 3)); acc = np.zeros(T)
    for k, s in enumerate(starts):
        f0 = 4 * s; f1 = min(f0 + 4 * L, T); w = Wt[k, f0:f1]
        accP[f0:f1] += w[:, None, None] * pos[k, :f1 - f0]; accF[f0:f1] += w[:, None] * feat[k, :f1 - f0]; acc[f0:f1] += w
    body = accP / acc[:, None, None]; rf = accF / acc[:, None]
    path = np.zeros((T, 3))
    if start_xy is not None:
        path[0, :2] = np.asarray(start_xy, dtype=np.float64)
    path[1:, :2] = path[:1, :2] + np.cumsum(rf[:-1, :2], 0); path[:, 2] = rf[:, 2]
    return dict(body=body, root_feat=rf, root_path=path, starts=starts, seams=seams, n_windows=n)


@torch.no_grad()
def decode_r10_hard(s1, long_item, T, device, depth=None):
    """Round-10 reference (GT side): windows at frame stride 64 + a final window at T-64 (token-phase misaligned when
    T mod 4 != 0), each encoded and decoded independently, first-come frames, root xy chained by integrating the owned
    predicted deltas once. Returns the same dict as decode_long (+ per-window outputs for the per-window reference)."""
    if T <= W_FR:
        st = [0]
    else:
        st = list(range(0, T - W_FR + 1, W_FR))
        if st[-1] != T - W_FR:
            st.append(T - W_FR)
    items = [slice_window(long_item, f, T) for f in st]
    idx = encode_windows(s1, items, device)
    if depth is not None and depth < idx.shape[-1]:
        idx = idx.clone(); idx[..., depth:] = -1
    b = _batch(items, device)
    _, pos, root = s1.decode(idx, b['tpose'], b['dist'], b['edge'], b['same_chain'], b['mask'], return_root=True,
                             name_embs=b['name_embs'], name_known=b['name_known'])
    pos = pos.float().cpu().numpy(); feat = root['feat'].float().cpu().numpy()
    J = pos.shape[2]; body = np.zeros((T, J, 3)); rf = np.zeros((T, 3)); covered = 0; seams = set(); switches = []
    for k, f in enumerate(st):
        e = min(f + W_FR, T)
        for s_ in (f, f + W_FR):
            if 0 < s_ < T:
                seams.add(s_)
        if k > 0 and 0 < covered < T:
            seams.add(covered); switches.append(covered)
        body[covered:e] = pos[k, covered - f:e - f]; rf[covered:e] = feat[k, covered - f:e - f]; covered = e
    path = np.zeros((T, 3)); path[1:, :2] = np.cumsum(rf[:-1, :2], 0); path[:, 2] = rf[:, 2]
    return dict(body=body, root_feat=rf, root_path=path, starts=st, seams=sorted(seams), switches=switches, n_windows=len(st),
                per_window_pos=pos, per_window_starts=st)


def strategy_version(encode_policy, decode_policy):
    d = dict(format=STRATEGY_FORMAT, window_tokens=W_TOK, window_frames=W_FR, token_frames=4,
             token_phase='token n = frames [4n, 4n+4) from the clip start (or the requested start)',
             tail='final window starts at N-16 tokens; frames past the clip end padded with the last frame, masked by seq_len',
             encode=dict(policy=encode_policy, **ENC[encode_policy]), decode=dict(policy=decode_policy, **DEC[decode_policy]),
             hann='w(n) = sin^2(pi (n + 0.5) / 64), normalised by the summed weight',
             xfade='linear 16-frame crossfade centred on each ownership switch',
             root='decoded [dx, dy, h] combined with the body weights; xy integrated once from start_xy; height absolute')
    blob = json.dumps(d, sort_keys=True)
    return d, hashlib.sha256(blob.encode()).hexdigest()


def decode_signature_ok():
    return tuple(inspect.signature(decode_long).parameters) == DECODE_ALLOWED_INPUTS
