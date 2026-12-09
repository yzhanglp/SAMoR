"""High-level generator: one entry point for both families.

    gen = Generator.from_config('rest', device='cuda')                     # = rest_new; 'samor list' shows both generators
    rig = gen.rig_from_arrays(bind_xyz, parents, joint_names)              # rest anchor (bind pose)
    out = gen.generate(rig, 'An object flaps its wings while hovering in the air.', n_frames=60, seed=0)
    out['world']  # (60, J, 3)

First-frame family:
    gen = Generator.from_config('firstframe')                              # = firstframe_r33_expo
    rig = gen.rig_from_arrays(first_frame_xyz, parents, joint_names)       # first-frame anchor
    out = gen.generate(rig, 'An object walks forward.', n_frames=64, seed=0)   # 16..64 frames (or seconds=...)
    out['positions']  # (64, J, 3), no root trajectory is generated
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import longseq_v1 as LS
from .data import io as dio
from .data.rig import Rig, build_rig
from .errors import IncompatibleCheckpointError, LengthError
from .loader import load_bundle
from .sampling import fullmask as FM
from .text import NameEncoder, TextEncoder



def requested_frames(cfg, n_frames=None, seconds=None):
    """Validate a requested duration against the config -> frame count (int).

    ``n_frames`` must be an int (bool, float and str are rejected, also 32.0). ``seconds`` is converted with the config's
    frame rate and must give a whole number of frames. The result must lie in [frames.min, frames.max] (first-frame family:
    16..64 frames, the frozen ep83 S1's verified range). Nothing is silently clipped, rounded, stretched or re-timed."""
    fr = cfg['frames']; name = cfg['name']
    if seconds is not None:
        if n_frames is not None:
            raise LengthError(f'{name}: give n_frames or seconds, not both')
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float, np.integer, np.floating)):
            raise LengthError(f'{name}: seconds must be a number, got {type(seconds).__name__}')
        fps = cfg.get('fps')
        if not fps:
            raise LengthError(f'{name}: this config records no frame rate; request n_frames instead of seconds')
        x = float(seconds) * float(fps)
        if not math.isfinite(x) or abs(x - round(x)) > 1e-6:
            raise LengthError(f'{name}: {seconds} s at {fps} fps is {x:.4f} frames, not a whole number of frames')
        n = int(round(x))
    elif n_frames is None:
        n = int(fr['default'])
    else:
        if isinstance(n_frames, bool) or not isinstance(n_frames, (int, np.integer)):
            raise LengthError(f'{name}: n_frames must be an int, got {type(n_frames).__name__} ({n_frames!r})')
        n = int(n_frames)
    lo = int(fr.get('min') or 1); hi = fr.get('max')
    if n < lo or (hi is not None and n > int(hi)):
        rng = f'[{lo}, {hi}]' if hi is not None else f'>= {lo}'
        fps = cfg.get('fps')
        sec = f' ({lo / fps:.3f}..{int(hi) / fps:.3f} s at {fps} fps)' if fps and hi is not None else ''
        raise LengthError(f'{name}: {n} frames is outside the supported range {rng}{sec}; {fr.get("note", "")}'.rstrip('; '))
    return n


class Generator:
    def __init__(self, bundle):
        """The skeleton graph uses the config's edge scheme (both generators: 8 kinematic-chain edge types, as in training)."""
        self.b = bundle
        self.cfg = bundle.config
        self.device = bundle.device
        self._edge_scheme = self.cfg['skeleton']['edge_scheme']
        self.text_encoder = TextEncoder(self.cfg['text'], model_device=self.device)
        self.name_encoder = NameEncoder(self.cfg['names'], model_device=self.device)

    @classmethod
    def from_config(cls, config, device='cuda', variant=None, weights_dir=None, overrides=None, allow_pending=False):
        return cls(load_bundle(config, device=device, variant=variant, weights_dir=weights_dir, overrides=overrides,
                               allow_pending=allow_pending))

    # ------------------------------------------------------------------ inputs
    @property
    def anchor(self):
        return self.cfg['anchor']['type']

    @property
    def edge_scheme(self):
        return self._edge_scheme

    def encode_text(self, text):
        return self.text_encoder([text] if isinstance(text, str) else list(text), out_device=self.device)

    def rig_from_chunk(self, path, frame=0):
        if self.anchor != 'first_frame':
            raise IncompatibleCheckpointError('rig_from_chunk builds a first-frame anchor', [f"config {self.cfg['name']!r} uses anchor {self.anchor!r}"])
        return dio.firstframe_rig_from_chunk(path, self.name_encoder, self.edge_scheme, frame=frame)

    def rig_from_uniml3d(self, motion_npz, proc_npz=None):
        if self.anchor != 'rest':
            raise IncompatibleCheckpointError('rig_from_uniml3d builds a rest anchor', [f"config {self.cfg['name']!r} uses anchor {self.anchor!r}"])
        return dio.rest_rig_from_uniml3d(motion_npz, proc_npz, self.name_encoder, self.edge_scheme)

    def rig_from_arrays(self, joints, parents, joint_names, name_embs=None, name_known=None):
        if name_embs is None:
            name_embs, name_known = self.name_encoder(joint_names)
        joints = np.asarray(joints, np.float32)
        if self.anchor == 'rest':
            joints = joints - joints[0:1]
        return build_rig(joints, parents, self.anchor, name_embs, name_known, joint_names, self.edge_scheme)

    def rig_from_json(self, path):
        return dio.rig_from_json(path, self.anchor, self.name_encoder, self.edge_scheme)

    def _check_rig(self, rig: Rig, allow_edge_scheme=False):
        r = []
        if rig.anchor != self.anchor:
            r.append(f"rig anchor {rig.anchor!r} != family anchor {self.anchor!r}")
        if rig.edge_scheme != self.edge_scheme and not allow_edge_scheme:
            r.append(f"rig edge scheme {rig.edge_scheme!r} != generator edge scheme {self.edge_scheme!r}")
        if rig.tpose.shape[0] != int(self.cfg['skeleton']['max_joints']):
            r.append(f"rig padded to {rig.tpose.shape[0]} joints, config max_joints={self.cfg['skeleton']['max_joints']}")
        if r:
            raise IncompatibleCheckpointError(f"rig is not compatible with config {self.cfg['name']!r}", r)

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, rig: Rig, text, n_frames=None, seed=0, sampler=None, mode=None, allow_edge_scheme=False, seconds=None):
        """text: str or a (1, 768) feature already in this family's convention. Duration: ``n_frames`` (int) or ``seconds``
        (converted with the config's fps, must be a whole number of frames); both are validated by ``requested_frames``.
        Returns a dict of numpy arrays + metadata."""
        self._check_rig(rig, allow_edge_scheme)
        b = self.b; dev = self.device; cfg = self.cfg
        n = requested_frames(cfg, n_frames, seconds)
        smp = dict(cfg['sampler']); smp.update(sampler or {})
        te = self.encode_text(text) if isinstance(text, str) else torch.as_tensor(text, dtype=torch.float32).reshape(1, -1).to(dev)
        rb = rig.batch(dev)
        J = rig.n_joints
        out = dict(config=cfg['name'], family=b.family, variant=cfg['variant'], maskT_option=b.maskT_option, seed=int(seed),
                   n_frames=n, fps=cfg.get('fps'), anchor=rig.anchor, edge_scheme=rig.edge_scheme, rig_fingerprint=rig.fingerprint(),
                   text=text if isinstance(text, str) else None, weights={k: b.ids[k] for k in b.ids})
        if smp['kind'] != 'fullmask':
            raise ValueError(f"{cfg['name']}: sampler kind {smp['kind']!r} is not part of this release (only 'fullmask')")
        N = LS.n_tokens(n)
        m = mode or smp.get('mode', 'auto')
        if m == 'auto':
            m = 'single' if N <= LS.W_TOK else 'continue'
        if m == 'single':
            L0 = FM.single_l0(b.maskT, b.resT, rb, te, seed, n, smp, dev)
        elif m == 'continue':
            L0 = FM.continue_l0(b.maskT, b.resT, rb, te, seed, n, smp, dev)
        else:
            raise ValueError(f'unknown mode {m!r}')
        full = FM.residual_chunks(b.resT, L0, rb, te, smp['residual'], dev)
        out['mode'] = m
        out['tokens'] = full.cpu().numpy().astype(np.int16)
        if b.family == 'rest':
            d = cfg['decode']
            o = LS.decode_long(b.s1, full.cpu(), rig.arrays(), n, policy=d['policy'], start_xy=list(d['start_xy']), device=dev)
            body = o['body'][:, :J].astype(np.float64); path = o['root_path'].astype(np.float64)
            out.update(body=body, root_path=path, world=body + path[:, None], seams=list(o['seams']))
        else:
            _, pos = b.s1.decode(full.unsqueeze(0), rb['tpose'], rb['dist'], rb['edge'], rb['same_chain'], rb['mask'],
                                 name_embs=rb['name_embs'], name_known=rb['name_known'])
            out['positions'] = pos[0, :n, :J].float().cpu().numpy()
        return out

    # ------------------------------------------------------------------ first-frame re-encoding (cache building)
    @torch.no_grad()
    def encode_firstframe_window(self, positions, rig: Rig):
        """GT tokens of ONE first-frame window: positions (n <= 64, J, 3) in the first-frame convention; the anchor is
        positions[0] (must equal rig's anchor). Velocity = chunk-local forward difference, v[-1] = v[-2]; frames padded with
        the last frame to 64 (the window-cache convention). Returns dict(tokens (16, 8, 6), token_valid (16,), anchor_fp)."""
        if self.b.family != 'firstframe':
            raise IncompatibleCheckpointError('encode_firstframe_window', [f'family is {self.b.family!r}'])
        p = np.asarray(positions, np.float64); n, J = p.shape[:2]; W = 64
        if n > W or n < 2:
            raise ValueError('a window has 2..64 frames')
        if J != rig.n_joints or not np.array_equal(p[0].astype(np.float32), rig.tpose[:J]):
            raise IncompatibleCheckpointError('window anchor', ['the rig anchor must be the window\'s own frame-0 positions'])
        v = np.zeros_like(p); v[:-1] = p[1:] - p[:-1]; v[-1] = v[-2]
        pp = np.concatenate([p, np.repeat(p[-1:], W - n, 0)]) if n < W else p
        vv = np.concatenate([v, np.repeat(v[-1:], W - n, 0)]) if n < W else v
        MJ = rig.tpose.shape[0]
        mo = np.zeros((1, W, MJ, 6), np.float32); mo[0, :, :J, :3] = pp.astype(np.float32); mo[0, :, :J, 3:] = vv.astype(np.float32)
        rb = rig.batch(self.device)
        idx = self.b.s1.encode(torch.from_numpy(mo).to(self.device), rb['tpose'], rb['dist'], rb['edge'], rb['same_chain'], rb['mask'],
                               name_embs=rb['name_embs'])
        return dict(tokens=idx[0].cpu().numpy().astype(np.int16), token_valid=np.arange(W // 4) < math.ceil(n / 4),
                    anchor_fp=rig.anchor_fingerprint())
