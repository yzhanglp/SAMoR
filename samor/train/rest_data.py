"""Rest-family clip loader: one UniML3D ``R_bindrest`` motion (+ processed rig file) -> the padded item the S1 tokenizer and the
S2 trainers consume. This is the research data loader's per-motion path (``dataset_unified`` 'unchunked' source, stage 1,
``tpose_from_frame0=False``, root schema ``fixed_xy_height_v1``, ``random_crop=False``, start frame 0, ``pad_mode='last_frame'``,
position-only features, name dropout off) reduced to exactly the operations that path performs:

* positions are re-based by the frame-0 root position (all frames); ``fk_tpose`` is root-centred and is the rig anchor;
* the first ``window`` frames are kept (the token cache uses a 256-frame long load); features = [positions, file velocity],
  padded with the last frame;
* root features per frame: [dx, dy] to the next clip frame (invalid on the clip's last frame) and absolute height, zero-padded;
* checks that raise like the research loader: non-finite / |position| > 5 outliers, fewer than ``min_frames`` frames, an
  (almost) static clip (mean |d rot6d| < 1e-4), fps != 30, processed rig joint count != motion joint count;
* rig: padded to 72 joints, 8-type kinematic-chain edges, ``name_embs`` / ``name_known`` from the processed rig file.
"""
import os

import numpy as np

from ..data.graph import compute_graph_structures, compute_same_chain_matrix
from ..models.root_token import pad_root_features, root_features_np

MJ = 72
ROOT_FPS = 30
_GRAPH = {}


def _graph(parents_list):
    key = tuple(parents_list)
    if key not in _GRAPH:
        d, e = compute_graph_structures(list(parents_list), use_kinematic_chain=True)
        _GRAPH[key] = (d, e, compute_same_chain_matrix(list(parents_list)))
    return _GRAPH[key]


def load_item(motion_path, proc_path, window=256, min_frames=16, max_joints=MJ):
    mc = np.load(motion_path, allow_pickle=False)
    sid = os.path.basename(motion_path)[:-4]
    full_positions = mc['positions']; full_rot_6d = mc['rot_6d']; full_vel = mc['vel']
    full_trans_pos = mc['root_translation_pos'] if 'root_translation_pos' in mc.files else None
    bvh_parents = mc['parents']; fk_tpose = mc['fk_tpose']; T_full = int(mc['seq_len'])
    _root0 = full_positions[0:1, 0:1, :].copy()
    full_positions = (full_positions - _root0)[:T_full]; fk_tpose = fk_tpose - fk_tpose[0:1]
    full_rot_6d = full_rot_6d[:T_full]; full_vel = full_vel[:T_full]
    if full_trans_pos is None:
        raise RuntimeError(f'{sid} has no root_translation_pos')
    full_trans_pos = full_trans_pos[:T_full]
    if 'fps' in mc.files and int(mc['fps']) != ROOT_FPS:
        raise RuntimeError(f'{sid} fps {int(mc["fps"])} != {ROOT_FPS}')
    t0 = 0; t1 = min(t0 + window, T_full); T_raw = t1 - t0
    rot_6d = full_rot_6d[t0:t1]; rel_pos = full_positions[t0:t1]; vel = full_vel[t0:t1]
    _rp = np.asarray(full_trans_pos[t0:min(t1 + 1, T_full)], dtype=np.float64); _rpw = _rp[:t1 - t0]
    rf, rv = root_features_np(_rp, n_frames=t1 - t0)
    rpath = _rpw - np.array([_rpw[0, 0], _rpw[0, 1], 0.0])
    J_bvh = rot_6d.shape[1]; J = min(J_bvh, max_joints)
    par_np = bvh_parents[:J].copy()
    for j in range(len(par_np)):
        if par_np[j] == j:
            par_np[j] = -1
    tpose = fk_tpose[:J]
    if not np.isfinite(rel_pos).all() or not np.isfinite(rot_6d).all() or np.max(np.abs(rel_pos)) > 5.0:
        raise RuntimeError(f'Motion outlier: {sid}')
    if T_raw < min_frames:
        raise RuntimeError(f'Clip too short: {T_raw} frames (sid={sid})')
    if T_raw >= 2 and np.abs(rot_6d[1:] - rot_6d[:-1]).mean() < 1e-4:
        raise RuntimeError(f'Static motion: sid={sid}')
    if T_raw >= window:
        rel_pos = rel_pos[:window]; vel = vel[:window]; seq_len = window
    else:
        def _pad_last(arr):
            out = np.zeros((window, arr.shape[1], arr.shape[2]), dtype=arr.dtype); out[:T_raw] = arr; out[T_raw:] = arr[-1]; return out
        rel_pos = _pad_last(rel_pos); vel = _pad_last(vel); seq_len = T_raw
    motion = np.concatenate([rel_pos[:, :J], vel[:, :J]], axis=-1).astype(np.float32)
    graph_dist, edge_type, same_chain_mat = _graph(tuple(par_np[:J].tolist()))
    d = np.load(proc_path, allow_pickle=False)
    if int(d['n_joints']) != J_bvh:
        raise NotImplementedError(f'{sid}: processed rig has {int(d["n_joints"])} joints, motion {J_bvh} (name remapping not supported)')
    pad_motion = np.zeros((window, max_joints, motion.shape[-1]), np.float32); pad_motion[:, :J] = motion
    pad_tpose = np.zeros((max_joints, 3), np.float32); pad_tpose[:J] = tpose[:J]
    pad_dist = np.zeros((max_joints, max_joints), np.int64); pad_dist[:J, :J] = graph_dist
    pad_edge = np.zeros((max_joints, max_joints), np.int64); pad_edge[:J, :J] = edge_type
    pad_sc = np.zeros((max_joints, max_joints), np.int8); pad_sc[:J, :J] = same_chain_mat
    mask = np.ones(max_joints, bool); mask[:J] = False
    ne = np.zeros((max_joints, 512), np.float32); nk = np.zeros(max_joints, bool)
    J_ne = min(len(d['name_embs']), J, max_joints); ne[:J_ne] = d['name_embs'].astype(np.float32)[:J_ne]; nk[:J_ne] = d['name_known'].astype(bool)[:J_ne]
    if len(rf) > window or not np.array_equal(rv[:, 2], np.arange(len(rf)) < seq_len):
        raise RuntimeError(f'root features disagree with seq_len: {sid}')
    wf, wv = pad_root_features(rf, rv, window)
    wp = np.zeros((window, 3), np.float32); wp[:len(rpath)] = rpath; wp[len(rpath):] = rpath[-1]
    return dict(sid=sid, motion=pad_motion, tpose=pad_tpose, dist=pad_dist, edge=pad_edge, same_chain=pad_sc, mask=mask, name_embs=ne, name_known=nk,
                seq_len=seq_len, n_real_joints=J, root_feat=wf, root_valid=wv, root_path_gt_eval=wp, parents=par_np[:J])


def caption_rows(caption_dir, sid, window=64):
    """{chunk index: (768,) float32} from <caption_dir>/<sid>.npz (embs, starts), as the research text loader keys them."""
    p = os.path.join(caption_dir, f'{sid}.npz')
    if not os.path.exists(p):
        return {}
    cd = np.load(p, allow_pickle=True)
    return {int(s) // window: e.astype(np.float32) for e, s in zip(cd['embs'], cd['starts'])}


def text_row(cap, chunk_idx):
    if chunk_idx in cap:
        return cap[chunk_idx]
    if cap:
        return next(iter(cap.values()))
    return np.zeros(768, np.float32)
