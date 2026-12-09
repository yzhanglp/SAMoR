"""Save and read back one generated result: ``<stem>.npz`` (arrays) + ``<stem>.json`` (metadata).

Arrays (float32 unless noted), T = frames, J = joints:

* rest family: ``world`` (T, J, 3) = ``body`` (T, J, 3, relative to the root) + ``root_path`` (T, 3: x, y from (0, 0), z = root
  height above the ground);
* first-frame family: ``positions`` (T, J, 3), root-free (no global trajectory is generated);
* both: ``tokens`` (int16), ``input_joints`` (J, 3: the condition the rig was built from), ``parents`` (J,) int32,
  ``joint_names`` (J,) str.

The JSON records the config, the checkpoint ids / files / SHA-256, the text, the duration, the seed, the encoders, the software
versions and the SHA-256 of the npz. It contains no machine-specific directory (see ``_portable``), so result files can be shared.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time

import numpy as np

ARRAYS = ('world', 'body', 'root_path', 'positions', 'tokens')


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _portable(x):
    """Metadata without machine-specific directories: the encoder cache -> $SAMOR_ENCODER_CACHE, the weights directory ->
    $SAMOR_WEIGHTS_DIR, the home directory -> ~ (so result files can be shared)."""
    if isinstance(x, dict):
        return {k: _portable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_portable(v) for v in x]
    if not isinstance(x, str):
        return x
    for env in ('SAMOR_ENCODER_CACHE', 'SAMOR_WEIGHTS_DIR'):
        d = os.environ.get(env)
        if d:
            x = x.replace(os.path.abspath(os.path.expanduser(d)), f'${env}')
    home = os.path.expanduser('~')
    return x.replace(home, '~') if home not in ('', '/') else x


def environment():
    import torch
    env = dict(python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
               torch_cuda=torch.version.cuda, numpy=np.__version__)
    if torch.cuda.is_available():
        env['gpu'] = torch.cuda.get_device_name(torch.cuda.current_device())
    try:
        import samor
        env['samor'] = samor.__version__
    except Exception:   # pragma: no cover
        pass
    return env


def save(path, out, rig, generator=None, extra=None):
    """Write ``path`` (.npz, parent directories are created) and the .json next to it. -> metadata dict."""
    from .registry import catalog
    from .text import LOADED, encoder_cache_dir
    path = os.path.abspath(path if path.endswith('.npz') else path + '.npz')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    J = rig.n_joints
    arr = {k: np.asarray(out[k]) for k in ARRAYS if k in out}
    for k in ('world', 'body', 'root_path', 'positions'):
        if k in arr:
            arr[k] = arr[k].astype(np.float32)
    arr['input_joints'] = np.asarray(rig.tpose[:J], np.float32)
    arr['parents'] = np.asarray(rig.parents, np.int32)
    arr['joint_names'] = np.array([str(n) for n in rig.joint_names])
    np.savez_compressed(path, **arr)
    meta = {k: v for k, v in out.items() if not isinstance(v, np.ndarray)}
    fps = out.get('fps')
    meta['seconds'] = (out['n_frames'] / fps) if fps else None
    meta['root'] = ('world = body + root_path; root_path x, y start at (0, 0), z = root height above the ground'
                    if 'world' in out else 'root-free: positions as generated, no global trajectory')
    if generator is not None:
        b = generator.b
        cat = catalog()
        meta['checkpoints'] = {r: dict(id=b.ids[r], file=cat.get(b.ids[r], {}).get('filename'), sha256=b.sha256[r]) for r in b.ids}
        meta['tokenizer_hash'] = b.tokenizer_hash
        meta['title'] = generator.cfg.get('title')
    meta['encoders'] = _portable(dict(LOADED, SAMOR_ENCODER_CACHE='set' if encoder_cache_dir() else 'not set (library default caches)'))
    meta['environment'] = environment()
    meta['arrays'] = {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in arr.items()}
    meta['npz'] = os.path.basename(path)
    meta['npz_sha256'] = _sha(path)
    meta['created_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    if extra:
        meta.update(_portable(extra))
    with open(os.path.splitext(path)[0] + '.json', 'w') as f:
        json.dump(meta, f, indent=1, default=str)
    return meta


def load(path):
    """-> dict of the arrays plus ``meta`` (the JSON, or None if it is absent). The npz SHA-256 is checked when recorded."""
    path = path if path.endswith('.npz') else path + '.npz'
    js = os.path.splitext(path)[0] + '.json'
    meta = None
    if os.path.exists(js):
        with open(js) as f:
            meta = json.load(f)
        if meta.get('npz_sha256') and meta['npz_sha256'] != _sha(path):
            raise ValueError(f'{path}: SHA-256 differs from the one recorded in {js}')
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d['meta'] = meta
    return d
