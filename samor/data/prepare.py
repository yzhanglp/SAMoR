"""Convert world-space skeletons to SAMoR inference inputs (NumPy only)."""
from pathlib import Path
import json
import numpy as np


def axis_matrix(up='Z', forward='Y'):
    """Proper rotation from signed source axes to Z-up, +Y-facing coordinates."""
    axes = {name: np.eye(3)[i] for i, name in enumerate('XYZ')}
    axes.update({'-' + k: -v for k, v in list(axes.items())})
    if up not in axes or forward not in axes or np.dot(axes[up], axes[forward]) != 0:
        raise ValueError('up and forward must be perpendicular signed axes: X, Y, Z, -X, -Y, -Z')
    u, f = axes[up], axes[forward]
    return np.stack([np.cross(f, u), f, u])


def prepare(rest_joints, parents, joint_names, positions=None, fps=30., up='Z', forward='Y',
            anchor_frame=0, ground=None):
    """Normalise a bind pose and optional world-space clip; ground the full root-fixed clip.

    Joint arrays may be unordered but must form one tree with at most 72 joints.
    Motion is linearly resampled to 30 fps. ``ground`` is a source-coordinate height
    along the selected up axis; otherwise the lowest joint in the clip is used.
    Returns rest/first-frame rig dictionaries, a root-fixed motion and conversion metadata.
    """
    rest = np.asarray(rest_joints, dtype=np.float64)
    raw_par = np.asarray(parents)
    names = [str(n) for n in joint_names]
    J = len(names)
    if not 2 <= J <= 72 or rest.shape != (J, 3) or raw_par.shape != (J,):
        raise ValueError('expected 2–72 joints, rest_joints (J, 3), parents (J,) and joint_names (J,)')
    if not np.isfinite(rest).all() or not np.isfinite(raw_par).all() or not np.equal(raw_par, np.floor(raw_par)).all():
        raise ValueError('joint coordinates must be finite and parent indices must be integers')
    if len(set(names)) != J or any(not n.strip() for n in names):
        raise ValueError('joint_names must be nonempty and unique')
    par = raw_par.astype(np.int64)
    par[par == np.arange(J)] = -1
    if np.any(par < -1) or np.any(par >= J) or np.count_nonzero(par == -1) != 1:
        raise ValueError('parents must define one root (-1 or self) and valid joint indices')
    root = int(np.flatnonzero(par == -1)[0])
    order = [root]
    for parent in order:
        order.extend(np.flatnonzero(par == parent).tolist())
    if len(order) != J:
        raise ValueError('parents contain a cycle or a disconnected hierarchy')
    inverse = np.empty(J, dtype=int); inverse[order] = np.arange(J)
    parents_out = np.array([-1 if par[i] < 0 else inverse[par[i]] for i in order], dtype=np.int32)
    names = [names[i] for i in order]
    R = axis_matrix(up, forward)
    rest = rest[order] @ R.T
    extent = np.linalg.norm(rest - rest[0], axis=1).max()
    if extent < 1e-8:
        raise ValueError('bind pose has zero extent; supply actual world-space joint positions')
    scale = .94 / extent
    bind = rest * scale
    rest_rig = dict(joints=(bind - bind[0]).tolist(), parents=parents_out.tolist(), joint_names=names)
    result = dict(rest=rest_rig)
    meta = dict(source_up=up, source_forward=forward, rotation=R.tolist(), scale=float(scale),
                joint_order=order, target_fps=30, ground_method='explicit' if ground is not None else 'lowest joint')
    if ground is not None and not np.isfinite(ground):
        raise ValueError('ground must be finite')
    if positions is not None:
        p = np.asarray(positions, dtype=np.float64)
        if p.ndim != 3 or p.shape[1:] != (J, 3) or len(p) < 1 or not np.isfinite(p).all():
            raise ValueError('positions must be finite world coordinates with shape (T, J, 3)')
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('fps must be positive')
        p = (p[:, order] @ R.T) * scale
        floor = float(p[..., 2].min()) if ground is None else float(ground * scale)
        original_frames = len(p)
        if not np.isclose(fps, 30., rtol=0, atol=1e-9) and len(p) > 1:
            t = np.arange(int(np.floor((len(p) - 1) * 30. / fps + 1e-8)) + 1) * fps / 30.
            lo = np.floor(t).astype(int); hi = np.minimum(lo + 1, len(p) - 1)
            p = p[lo] * (1 - (t - lo)[:, None, None]) + p[hi] * (t - lo)[:, None, None]
        if not 0 <= anchor_frame < len(p):
            raise ValueError(f'anchor_frame must be in [0, {len(p) - 1}] after resampling')
        root_path = p[:, 0].copy()
        root_path[:, :2] -= root_path[0, :2].copy(); root_path[:, 2] -= floor
        # Preserve articulation while fixing the root at the chosen first frame's height.
        motion = p - p[:, :1]
        motion[..., 2] += p[anchor_frame, 0, 2]
        fixed_floor = float(motion[..., 2].min()) if ground is None else float(ground * scale)
        motion[..., 2] -= fixed_floor
        result['motion'] = dict(positions=motion.astype(np.float32), parents=parents_out,
                                joint_names=np.asarray(names), fps=np.float32(30),
                                root_path=root_path.astype(np.float32))
        first = motion[anchor_frame]
        meta.update(source_fps=float(fps), source_frames=original_frames, frames=len(p), anchor_frame=anchor_frame,
                    ground=float(fixed_floor), world_ground=float(floor), source_root_at_anchor=p[anchor_frame, 0].tolist())
    else:
        if anchor_frame != 0:
            raise ValueError('anchor_frame requires a motion clip')
        floor = float(bind[:, 2].min()) if ground is None else float(ground * scale)
        first = bind - np.array([bind[0, 0], bind[0, 1], floor])
        meta.update(ground=floor, anchor_frame=0, firstframe_source='bind pose; no animation supplied')
    result['firstframe'] = dict(joints=first.tolist(), parents=parents_out.tolist(), joint_names=names)
    result['metadata'] = meta
    return result


def write_inputs(result, out):
    out = Path(out)
    files = ['rest.json', 'firstframe.json', 'prepare.json'] + (['motion.npz'] if 'motion' in result else [])
    if any((out / f).exists() for f in files):
        raise FileExistsError(f'{out}: prepared inputs already exist; choose a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    for key in ('rest', 'firstframe'):
        (out / f'{key}.json').write_text(json.dumps(result[key], indent=2) + '\n')
    (out / 'prepare.json').write_text(json.dumps(result['metadata'], indent=2) + '\n')
    if 'motion' in result:
        np.savez_compressed(out / 'motion.npz', **result['motion'])
    return [str(out / f) for f in files]


def prepare_file(path, out, **kwargs):
    path = Path(path)
    if path.suffix.lower() == '.json':
        data = json.loads(path.read_text())
    elif path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as z:
            data = dict(z)
    else:
        raise ValueError('use .json or .npz; for GLB/GLTF/FBX/BVH use tools/prepare_asset.py in Blender')
    if 'rest_joints' not in data:
        raise ValueError('rest_joints (J, 3) is required for scale; positions must be absolute world coordinates')
    result = prepare(data['rest_joints'], data['parents'], data['joint_names'],
                     positions=data.get('positions'), fps=float(data.get('fps', 30)), **kwargs)
    return write_inputs(result, out)
