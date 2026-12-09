"""Rig (skeleton condition) tensors shared by S1 and S2.

A rig is padded to ``max_joints`` (72) and carries the anchor geometry (``tpose``), CLIP joint-name embeddings, graph
distance / edge-type / same-chain matrices and the padding mask. The anchor TYPE is part of the rig: a first-frame
generator refuses a rest-anchored rig and vice versa (the two families use different conditioning conventions).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .graph import compute_graph_structures, compute_same_chain_matrix

RIG_KEYS = ('tpose', 'name_embs', 'name_known', 'dist', 'edge', 'same_chain', 'mask')
ANCHORS = ('first_frame', 'rest')
EDGE_SCHEMES = ('basic6', 'chain8')
MAX_JOINTS = 72
NAME_DIM = 512


@dataclass
class Rig:
    tpose: np.ndarray            # (MJ, 3) float32 anchor positions (first-frame absolute, or rest/bind root-centred)
    name_embs: np.ndarray        # (MJ, 512) float32
    name_known: np.ndarray       # (MJ,) bool
    dist: np.ndarray             # (MJ, MJ) int64 graph distance (clamped to 20)
    edge: np.ndarray             # (MJ, MJ) int64 edge type
    same_chain: np.ndarray       # (MJ, MJ) int64
    mask: np.ndarray             # (MJ,) bool, True = padded joint
    parents: np.ndarray          # (J,) int64, root = -1
    n_joints: int
    anchor: str
    edge_scheme: str
    joint_names: List[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def arrays(self):
        return {k: getattr(self, k) for k in RIG_KEYS}

    def fingerprint(self) -> str:
        """sha256 over the anchor type, edge scheme, joint count and every padded array (canonical dtypes)."""
        h = hashlib.sha256()
        h.update(f'{self.anchor}|{self.edge_scheme}|{self.n_joints}'.encode())
        for k, dt in (('tpose', np.float32), ('name_embs', np.float32), ('name_known', np.bool_), ('dist', np.int64),
                      ('edge', np.int64), ('same_chain', np.int64), ('mask', np.bool_)):
            a = np.ascontiguousarray(np.asarray(getattr(self, k), dtype=dt))
            h.update(k.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        return h.hexdigest()

    def anchor_fingerprint(self) -> str:
        """sha1 of the padded float32 anchor, first 16 hex chars (the first-frame window-cache convention)."""
        return hashlib.sha1(np.ascontiguousarray(self.tpose, dtype=np.float32).tobytes()).hexdigest()[:16]

    def batch(self, device, B: int = 1):
        """dict of torch tensors with a leading batch dimension (dtypes as the research loaders: float32 / long / bool)."""
        import torch
        out = {}
        for k in RIG_KEYS:
            t = torch.as_tensor(np.asarray(getattr(self, k))).unsqueeze(0).expand(B, *np.asarray(getattr(self, k)).shape).to(device)
            if k in ('tpose', 'name_embs'):
                t = t.float()
            elif k in ('mask', 'name_known'):
                t = t.bool()
            else:
                t = t.long()
            out[k] = t
        return out


def normalise_parents(parents):
    p = np.asarray(parents, dtype=np.int64).copy()
    for j in range(len(p)):
        if p[j] == j:
            p[j] = -1
    return p


def build_rig(joints, parents, anchor, name_embs, name_known=None, joint_names=None, edge_scheme='chain8',
              max_joints=MAX_JOINTS, meta=None) -> Rig:
    """joints (J, 3) anchor positions; parents (J,) (root -1 or self); name_embs (J, 512); name_known (J,) bool or None (all True)."""
    if anchor not in ANCHORS:
        raise ValueError(f'anchor must be one of {ANCHORS}, got {anchor!r}')
    if edge_scheme not in EDGE_SCHEMES:
        raise ValueError(f'edge_scheme must be one of {EDGE_SCHEMES}, got {edge_scheme!r}')
    joints = np.asarray(joints, dtype=np.float32)
    J = joints.shape[0]
    if J > max_joints:
        raise ValueError(f'{J} joints > max_joints={max_joints}')
    par = normalise_parents(parents)[:J]
    if len(par) != J:
        raise ValueError(f'{len(par)} parents for {J} joints')
    if not np.isfinite(joints).all():
        raise ValueError('anchor joints contain non-finite values')
    ne = np.asarray(name_embs, dtype=np.float32)
    if ne.shape != (J, NAME_DIM):
        raise ValueError(f'name_embs shape {ne.shape}, expected {(J, NAME_DIM)}')
    nk = np.ones(J, dtype=bool) if name_known is None else np.asarray(name_known, dtype=bool)
    d, e = compute_graph_structures(par.tolist(), use_kinematic_chain=(edge_scheme == 'chain8'))
    sc = compute_same_chain_matrix(par.tolist())
    MJ = max_joints
    tp = np.zeros((MJ, 3), np.float32); tp[:J] = joints
    NE = np.zeros((MJ, NAME_DIM), np.float32); NE[:J] = ne
    NK = np.zeros(MJ, bool); NK[:J] = nk
    D = np.zeros((MJ, MJ), np.int64); D[:J, :J] = d[:J, :J]
    E = np.zeros((MJ, MJ), np.int64); E[:J, :J] = e[:J, :J]
    S = np.zeros((MJ, MJ), np.int64); S[:J, :J] = sc[:J, :J]
    M = np.ones(MJ, bool); M[:J] = False
    return Rig(tpose=tp, name_embs=NE, name_known=NK, dist=D, edge=E, same_chain=S, mask=M, parents=par, n_joints=J,
               anchor=anchor, edge_scheme=edge_scheme, joint_names=list(joint_names or []), meta=dict(meta or {}))


def with_anchor(rig: Rig, joints, anchor=None) -> Rig:
    """Same skeleton/names/graph, different anchor geometry (e.g. an independent reference pose of the same rig)."""
    joints = np.asarray(joints, np.float32)
    if joints.shape != (rig.n_joints, 3):
        raise ValueError(f'anchor shape {joints.shape}, expected {(rig.n_joints, 3)}')
    tp = np.zeros_like(rig.tpose); tp[:rig.n_joints] = joints
    return Rig(tpose=tp, name_embs=rig.name_embs, name_known=rig.name_known, dist=rig.dist, edge=rig.edge, same_chain=rig.same_chain,
               mask=rig.mask, parents=rig.parents, n_joints=rig.n_joints, anchor=anchor or rig.anchor, edge_scheme=rig.edge_scheme,
               joint_names=rig.joint_names, meta=dict(rig.meta))
