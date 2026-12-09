"""Motion transfer between skeletons with the first-frame S1 tokenizer (no text, no MaskT / ResT, no sampling).

    import samor.transfer as T
    tr = T.Transfer.load(device='cuda')                                    # S1 file samor_firstframe_s1_ep115_rvq4_transfer.pth
    out = tr.transfer(src_positions, src_parents, src_names,              # (T, Js, 3): 16..64 frames, root frozen, floor z = 0
                      tgt_anchor, tgt_parents, tgt_names)                  # (Jt, 3): one pose of the target character
    out['positions']                                                       # (T, Jt, 3) on the target skeleton
    T.save('out/xfer.npz', out)                                            # arrays + a .json (checkpoint SHA-256, inputs, convention)

Method (the route of the paper's Mixamo paired-transfer result, appendix "SAMoR-R4"): the S1 encoder turns the source motion into
discrete part tokens, using the SOURCE skeleton (its first frame, joint names and graph) as the condition; the S1 decoder turns the
same tokens back into joint positions, using the TARGET skeleton (the given target pose, names and graph) as the condition. Nothing
is copied joint by joint, no rotations are retargeted and no IK is run: every output position is the decoder's prediction.

The checkpoint is a separate S1 (epoch 115, 4 RVQ levels) of the same first-frame tokenizer family. It is used only here. It is not
a generator tokenizer, and the generators refuse it.

Input convention (the S1 training data; nothing below is done automatically except where stated):

* axes Z up; source and target should face the same direction (+Y recommended, character right = +X);
* positions in the first-frame convention: the root joint is frozen at its frame-0 position (no root translation) with x = y = 0,
  and the floor of the clip is z = 0; ``prepare_motion`` does this for a world-space clip;
* scale: the character's own size, normalised so that max |rest joint - root| is about 0.94 (training data range about 0.7-1.1);
  ``prepare_motion(..., scale=s)`` applies a scale you choose;
* source length 16..64 frames (one S1 window; longer clips: split them yourself, each window is transferred independently);
* the target pose is a pose of the target character in the same convention (for example the first frame of one of its clips, or
  its rest pose placed on the floor); its root height sets where the output root stays;
* at most 72 joints per skeleton; joint names should be meaningful (cleaned and embedded with CLIP ViT-B/32 on the CPU).

Output: ``positions`` (T, Jt, 3), root-free like the source (the root stays at the target pose's root). No trajectory is produced.
The source velocity channel defaults to the chunk-local forward difference v[t] = p[t+1] - p[t], v[-1] = v[-2] (the training
convention); ``source_velocity`` overrides it (used only to reproduce evaluation files that store their own velocity).
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import torch

from . import registry
from .data.rig import MAX_JOINTS, build_rig
from .errors import IncompatibleCheckpointError, LengthError, MalformedCheckpointError
from .models.root_token import tokenizer_hash
from .models.stage1 import Stage1PartVQVAE

DEFAULT_TOKENIZER = 'ff_s1_ep115_rvq4_transfer'
WINDOW = 64
MIN_FRAMES = 16
EDGE_SCHEME = 'chain8'   # 8-type kinematic-chain edges (the S1 config's use_kinematic_chain=True)
# joint names are embedded on the CPU (fp32, as the generators): deterministic across machines. The paper's evaluation embedded them
# with CLIP on a GPU (fp16); embeddings differ by <= ~6e-4, which can change a few tokens
NAME_SPEC = dict(model='ViT-B/32', library='openai clip', clean='samor.data.names.clean_joint_name', empty_fallback='joint',
                 l2_normalize=True, name_known='canonicalize_joint_name(raw) != [UNK]', device='cpu', truncate=True)
METHOD = ('S1 encode(source motion; condition = source frame 0, names, graph) -> part tokens -> S1 decode(tokens; condition = '
          'target pose, names, graph). Deterministic. No rotation copy, no IK, no root trajectory.')


def prepare_motion(world, scale=1.0):
    """World-space joint positions (T, J, 3), Z up -> the first-frame convention: the root (joint 0) frozen at its frame-0 position,
    that position moved to x = y = 0 (its height is kept), times ``scale``, then the clip floor (lowest z over all frames and joints)
    moved to z = 0. This is the first-frame training data conversion (whose clips already start with the root at x = y = 0) plus the
    horizontal centring; the encoder is not invariant to a horizontal offset. Facing is not changed."""
    W = np.asarray(world, np.float64)
    if W.ndim != 3 or W.shape[-1] != 3:
        raise ValueError(f'world positions must be (T, J, 3), got {W.shape}')
    P = W - (W[:, :1] - W[:1, :1])
    P[..., :2] -= P[0, 0, :2]
    P = P * float(scale)
    P[..., 2] -= P[..., 2].min()
    return P.astype(np.float32)


def _check_motion(P, parents, names, what):
    P = np.asarray(P, np.float32)
    if P.ndim != 3 or P.shape[-1] != 3:
        raise ValueError(f'{what} positions must be (T, J, 3), got {P.shape}')
    T, J = P.shape[:2]
    if T < MIN_FRAMES or T > WINDOW:
        raise LengthError(f'{what}: {T} frames is outside the supported range [{MIN_FRAMES}, {WINDOW}] (one S1 window); '
                          f'split longer clips into windows of at most {WINDOW} frames')
    if J > MAX_JOINTS:
        raise ValueError(f'{what}: {J} joints > {MAX_JOINTS} (the S1 limit)')
    if len(parents) != J or len(names) != J:
        raise ValueError(f'{what}: {J} joints but {len(parents)} parents and {len(names)} names')
    if not np.isfinite(P).all():
        raise ValueError(f'{what}: positions contain non-finite values')
    drift = float(np.abs(P[:, 0] - P[:1, 0]).max())
    if drift > 1e-4:
        raise ValueError(f'{what}: the root joint moves by up to {drift:.4f}; the S1 input has the root frozen at its frame-0 position '
                         f'(call samor.transfer.prepare_motion on world-space positions first)')
    return P


class Transfer:
    """One loaded transfer tokenizer (S1). ``transfer`` is deterministic for given inputs."""

    def __init__(self, s1, wid, path, sha256, tok_hash, device):
        self.s1, self.id, self.path, self.sha256, self.tokenizer_hash, self.device = s1, wid, path, sha256, tok_hash, device
        from .text import NameEncoder
        self.name_encoder = NameEncoder(NAME_SPEC, model_device=device)

    @classmethod
    def load(cls, device='cuda', weights_dir=None, tokenizer=DEFAULT_TOKENIZER):
        """tokenizer: a registry id registered with ``transfer_tokenizer: true`` (only the ep115 S1 in this release) or a path to that
        file (identified by SHA-256). The file is SHA-256 checked, its fingerprint compared with the registry."""
        cat = registry.catalog()
        if tokenizer in cat:
            wid, path = tokenizer, registry.locate(tokenizer, weights_dir)
        else:
            path = os.path.abspath(tokenizer); wid = registry.identify(path) if os.path.isfile(path) else None
            if wid is None:
                raise IncompatibleCheckpointError('refusing the transfer tokenizer', [f'{tokenizer}: not a registered checkpoint id or file'])
        e = cat[wid]
        if not e.get('transfer_tokenizer'):
            raise IncompatibleCheckpointError('refusing the transfer tokenizer', [
                f"{wid!r} is not registered as a transfer tokenizer (transfer uses {DEFAULT_TOKENIZER!r}; generator files are not used here)"])
        try:
            ck = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        except Exception as ex:
            raise MalformedCheckpointError('refusing the transfer tokenizer', [f'{os.path.basename(path)}: not readable ({type(ex).__name__})'])
        c = ck.get('config') if isinstance(ck, dict) else None
        if not isinstance(c, dict) or 'model_state_dict' not in ck:
            raise MalformedCheckpointError('refusing the transfer tokenizer', [f'{os.path.basename(path)}: not a SAMoR checkpoint'])
        bad = [k for k in ('position_only', 'tpose_from_frame0', 'use_kinematic_chain') if not c.get(k)]
        if bad or c.get('use_root_token'):
            raise IncompatibleCheckpointError('refusing the transfer tokenizer', [f'S1 config differs from the transfer convention: {bad}'])
        with torch.random.fork_rng(devices=[]):
            s1 = Stage1PartVQVAE(c)
        s1.load_state_dict(ck['model_state_dict'], strict=True)
        th = tokenizer_hash(s1)
        if e.get('tokenizer_hash') and th != e['tokenizer_hash']:
            raise IncompatibleCheckpointError('refusing the transfer tokenizer', [f'{wid}: fingerprint {th[:16]}... != registered'])
        s1.to(device).eval()
        for p in s1.parameters():
            p.requires_grad_(False)
        return cls(s1, wid, path, registry.sha256_file(path), th, str(device))

    def skeleton(self, anchor, parents, joint_names, name_embs=None, name_known=None):
        """-> samor Rig with the first-frame anchor ``anchor`` (J, 3), 8-type chain edges and CLIP joint-name embeddings."""
        if name_embs is None:
            name_embs, name_known = self.name_encoder([str(n) for n in joint_names])
        return build_rig(np.asarray(anchor, np.float32), parents, 'first_frame', name_embs, name_known, [str(n) for n in joint_names], EDGE_SCHEME)

    @torch.no_grad()
    def transfer(self, source_positions, source_parents, source_names, target_anchor, target_parents, target_names,
                 source_velocity=None, source_name_embs=None, source_name_known=None, target_name_embs=None, target_name_known=None):
        """-> dict(positions (T, Jt, 3) float32, tokens (16, 8, R) int16, metadata). Inputs as in the module docstring."""
        P = _check_motion(source_positions, source_parents, source_names, 'source')
        A = np.asarray(target_anchor, np.float32)
        if A.ndim != 2 or A.shape[1] != 3 or len(target_parents) != A.shape[0] or len(target_names) != A.shape[0]:
            raise ValueError(f'target pose must be (Jt, 3) with Jt parents and names, got {A.shape}, {len(target_parents)}, {len(target_names)}')
        if A.shape[0] > MAX_JOINTS:
            raise ValueError(f'target: {A.shape[0]} joints > {MAX_JOINTS}')
        if not np.isfinite(A).all():
            raise ValueError('target pose contains non-finite values')
        n, Js = P.shape[:2]
        src = self.skeleton(P[0], source_parents, source_names, source_name_embs, source_name_known)
        tgt = self.skeleton(A, target_parents, target_names, target_name_embs, target_name_known)
        if source_velocity is None:
            V = np.zeros_like(P); V[:-1] = P[1:] - P[:-1]; V[-1] = V[-2]
        else:
            V = np.asarray(source_velocity, np.float32)
            if V.shape != P.shape:
                raise ValueError(f'source_velocity shape {V.shape} != positions {P.shape}')
        pp = np.concatenate([P, np.repeat(P[-1:], WINDOW - n, 0)]) if n < WINDOW else P
        vv = np.concatenate([V, np.repeat(V[-1:], WINDOW - n, 0)]) if n < WINDOW else V
        mo = np.zeros((1, WINDOW, MAX_JOINTS, 6), np.float32); mo[0, :, :Js, :3] = pp; mo[0, :, :Js, 3:] = vv
        sb, tb = src.batch(self.device), tgt.batch(self.device)
        idx = self.s1.encode(torch.from_numpy(mo).to(self.device), sb['tpose'], sb['dist'], sb['edge'], sb['same_chain'], sb['mask'],
                             name_embs=sb['name_embs'], name_known=sb['name_known'])
        _, pos = self.s1.decode(idx, tb['tpose'], tb['dist'], tb['edge'], tb['same_chain'], tb['mask'],
                                name_embs=tb['name_embs'], name_known=tb['name_known'])
        Jt = tgt.n_joints
        return dict(kind='transfer', method=METHOD, n_frames=int(n), positions=pos[0, :n, :Jt].float().cpu().numpy().astype(np.float32),
                    tokens=idx[0].cpu().numpy().astype(np.int16), source_positions=P, source_parents=np.asarray(src.parents, np.int32),
                    source_names=list(src.joint_names), target_anchor=A, target_parents=np.asarray(tgt.parents, np.int32),
                    target_names=list(tgt.joint_names), source_rig_fingerprint=src.fingerprint(), target_rig_fingerprint=tgt.fingerprint(),
                    velocity='given' if source_velocity is not None else 'forward difference, v[-1] = v[-2]',
                    checkpoint=dict(id=self.id, file=registry.entry(self.id)['filename'], sha256=self.sha256), tokenizer_hash=self.tokenizer_hash)


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save(path, out, fps=None, extra=None):
    """Write ``<stem>.npz`` and ``<stem>.json``. Arrays: ``positions`` (T, Jt, 3) with ``parents`` / ``joint_names`` of the TARGET
    (so ``samor preview`` can draw it), plus ``source_positions`` / ``source_parents`` / ``source_names``, ``target_anchor`` and
    ``tokens``. fps: frame rate of the source clip (metadata for previews only; the transfer itself does not use it)."""
    from .results import _portable, environment
    from .text import LOADED, encoder_cache_dir
    path = os.path.abspath(path if path.endswith('.npz') else path + '.npz')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = dict(positions=out['positions'], parents=out['target_parents'], joint_names=np.array(out['target_names']),
               source_positions=out['source_positions'], source_parents=out['source_parents'], source_names=np.array(out['source_names']),
               target_anchor=out['target_anchor'], tokens=out['tokens'])
    np.savez_compressed(path, **arr)
    meta = {k: v for k, v in out.items() if not isinstance(v, (np.ndarray, list))}
    meta.update(fps=fps, root='root-free: the root stays at the target pose root, no trajectory is generated',
                arrays={k: dict(shape=list(np.asarray(v).shape), dtype=str(np.asarray(v).dtype)) for k, v in arr.items()},
                names=dict(NAME_SPEC), encoders=dict({k: v for k, v in LOADED.items() if k == 'names'},
                                                     SAMOR_ENCODER_CACHE='set' if encoder_cache_dir() else 'not set (library default caches)'),
                environment=environment(), npz=os.path.basename(path), npz_sha256=_sha(path),
                created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    if extra:
        meta.update(_portable(extra))
    with open(os.path.splitext(path)[0] + '.json', 'w') as f:
        json.dump(_portable(meta), f, indent=1, default=str)
    return meta


def read_motion_json(path):
    """{"joint_names": [...], "parents": [...], "positions": [[[x, y, z], ...], ...], "fps": optional} -> dict (source motion file)."""
    with open(path) as f:
        d = json.load(f)
    for k in ('joint_names', 'parents', 'positions'):
        if k not in d:
            raise ValueError(f'{path}: missing {k!r} (a source motion file has joint_names, parents, positions (T, J, 3) and optionally fps)')
    return dict(positions=np.asarray(d['positions'], np.float32), parents=list(d['parents']), joint_names=[str(n) for n in d['joint_names']],
                fps=d.get('fps'))


def read_motion(path):
    """Source motion from .json (see read_motion_json) or .npz with arrays positions (T, J, 3), parents (J,), joint_names (J,)
    and optionally fps."""
    if path.endswith('.json'):
        return read_motion_json(path)
    with np.load(path, allow_pickle=False) as z:
        for k in ('positions', 'parents', 'joint_names'):
            if k not in z.files:
                raise ValueError(f'{path}: missing array {k!r}')
        return dict(positions=z['positions'].astype(np.float32), parents=z['parents'].astype(np.int64).tolist(),
                    joint_names=[str(n) for n in z['joint_names']], fps=float(z['fps']) if 'fps' in z.files else None)


def read_target_json(path):
    """A rig JSON {"joint_names", "parents", "joints"} (the same format as ``samor generate --rig-json``): one target pose."""
    with open(path) as f:
        d = json.load(f)
    for k in ('joint_names', 'parents', 'joints'):
        if k not in d:
            raise ValueError(f'{path}: missing {k!r} (a target pose file has joint_names, parents, joints (J, 3))')
    return dict(joints=np.asarray(d['joints'], np.float32), parents=list(d['parents']), joint_names=[str(n) for n in d['joint_names']])
