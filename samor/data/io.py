"""Readers for the two supported input conventions and a generic JSON rig format.

* First-frame (unify_dataset_v2 ``motion_chunks_abs`` chunk ``.npz``): ``positions`` (T, J, 3) absolute world positions (Z-up,
  floor z = 0), ``parents`` (J,), ``joint_names`` (J,). The anchor is a frame's absolute joint positions (frame 0 by default).
* Rest (UniML3D ``R_bindrest`` per-motion ``.npz`` + processed rig ``proc/<sid>.npz``): ``fk_tpose`` (J, 3) bind/rest pose,
  root-centred here exactly as the training loader; ``parents``; joint names; ``name_embs``/``name_known`` from the proc file.
* Generic JSON: {"joint_names": [...], "parents": [...], "joints": [[x, y, z], ...]} (anchor joints in the family's convention).
"""
from __future__ import annotations

import json

import numpy as np

from .rig import MAX_JOINTS, build_rig


def read_firstframe_chunk(path):
    d = np.load(path, allow_pickle=False)
    if 'positions' in d.files:
        pos = d['positions'].astype(np.float32)
    elif 'rel_pos' in d.files:
        pos = d['rel_pos'].astype(np.float32)
    else:
        raise KeyError(f'{path}: no positions / rel_pos')
    return dict(positions=pos, parents=np.asarray(d['parents'], dtype=np.int32),
                joint_names=[str(n) for n in d['joint_names']] if 'joint_names' in d.files else [],
                seq_len=int(d['seq_len']) if 'seq_len' in d.files else pos.shape[0],
                fps=float(d['fps']) if 'fps' in d.files else None)


def firstframe_rig_from_chunk(path, name_encoder, edge_scheme, frame=0, max_joints=MAX_JOINTS):
    c = read_firstframe_chunk(path)
    if not c['joint_names']:
        raise ValueError(f'{path}: joint_names are required for the name condition')
    ne, nk = name_encoder(c['joint_names'])
    return build_rig(c['positions'][frame], c['parents'], 'first_frame', ne, nk, c['joint_names'], edge_scheme, max_joints,
                     meta=dict(source='firstframe_chunk', frame=int(frame)))


def rest_rig_from_uniml3d(motion_npz, proc_npz=None, name_encoder=None, edge_scheme='chain8', max_joints=MAX_JOINTS):
    mc = np.load(motion_npz, allow_pickle=False)
    fk = mc['fk_tpose'].astype(np.float32)
    fk = fk - fk[0:1]                                                   # root-centred (training loader convention)
    parents = np.asarray(mc['parents'])
    names = [str(n) for n in mc['joint_names']]
    J_bvh = mc['rot_6d'].shape[1] if 'rot_6d' in mc.files else len(parents)
    J = min(J_bvh, max_joints)
    if proc_npz is not None:
        d = np.load(proc_npz, allow_pickle=False)
        if int(d['n_joints']) != J_bvh:
            raise NotImplementedError(f'{proc_npz}: n_joints {int(d["n_joints"])} != motion joints {J_bvh}; name remapping is not supported')
        ne = d['name_embs'].astype(np.float32)[:J]; nk = d['name_known'].astype(bool)[:J]
    else:
        if name_encoder is None:
            raise ValueError('need proc_npz (precomputed name embeddings) or a name_encoder')
        ne, nk = name_encoder(names[:J])
    return build_rig(fk[:J], parents[:J], 'rest', ne, nk, names[:J], edge_scheme, max_joints,
                     meta=dict(source='uniml3d_bindrest', fps=int(mc['fps']) if 'fps' in mc.files else None))


def rig_from_json(path, anchor, name_encoder, edge_scheme, max_joints=MAX_JOINTS, root_centre=None):
    with open(path) as f:
        d = json.load(f)
    joints = np.asarray(d['joints'], dtype=np.float32)
    if root_centre if root_centre is not None else anchor == 'rest':
        joints = joints - joints[0:1]
    names = [str(n) for n in d['joint_names']]
    ne, nk = name_encoder(names)
    return build_rig(joints, d['parents'], anchor, ne, nk, names, edge_scheme, max_joints, meta=dict(source='json'))
