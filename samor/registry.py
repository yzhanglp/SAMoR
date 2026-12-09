"""Weight registry: which checkpoint file is which, and how to find it.

``samor/configs/weights.json`` lists every checkpoint id with its release file name, SHA-256, family, role and the tokenizer it
requires. Files are located (first match wins):

1. ``weights_dir`` argument, or the ``SAMOR_WEIGHTS_DIR`` environment variable: ``<dir>/<filename>``;
2. ``SAMOR_DEV_REGISTRY``: a JSON file ``{"weights": {id: path}}`` (development use: checkpoints referenced in place).

A located file is always checked against the registered SHA-256 before it is used. Pending entries (no SHA-256 yet) refuse to
load unless ``allow_pending=True`` (development checks only); then the embedded checkpoint metadata is still verified.
"""
import glob
import hashlib
import json
import os

from .errors import ChecksumError, PendingWeightError, WeightNotFoundError

_HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_JSON = os.path.join(_HERE, 'configs', 'weights.json')
_SHA_CACHE = {}


def catalog():
    with open(WEIGHTS_JSON) as f:
        return json.load(f)['weights']


def entry(wid):
    cat = catalog()
    if wid not in cat:
        raise KeyError(f'unknown weight id {wid!r}; known: {sorted(cat)}')
    return dict(cat[wid], id=wid)


def sha256_file(path):
    st = os.stat(path)
    key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for b in iter(lambda: f.read(1 << 22), b''):
                h.update(b)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def identify(path):
    """Registry id of a file by its SHA-256 (None if the file is not a registered checkpoint)."""
    s = sha256_file(path)
    for wid, e in catalog().items():
        if e.get('sha256') == s:
            return wid
    return None


def _dev_registry():
    p = os.environ.get('SAMOR_DEV_REGISTRY')
    if not p:
        return {}
    with open(p) as f:
        return json.load(f).get('weights', {})


def locate(wid, weights_dir=None, allow_pending=False):
    """-> absolute path of the checkpoint ``wid`` (SHA-256 verified unless the entry is pending and allow_pending)."""
    e = entry(wid)
    pending = e.get('status') != 'available' or not e.get('sha256')
    if pending and not allow_pending:
        raise PendingWeightError(f'{wid}: registry entry is {e.get("status")!r} (no SHA-256 registered yet); '
                                 'register the checkpoint first (tools/register_weight.py) or pass allow_pending=True for a development check')
    cands = []
    for d in (weights_dir, os.environ.get('SAMOR_WEIGHTS_DIR')):
        if d:
            cands.append(os.path.join(d, e['filename']))
    dev = _dev_registry().get(wid)
    if dev:
        hits = sorted(glob.glob(dev)) if any(c in dev for c in '*?[') else [dev]
        if len(hits) > 1:
            raise WeightNotFoundError(f'{wid}: development registry pattern matches {len(hits)} files; choose one and register it')
        cands += hits
    for p in cands:
        if os.path.isfile(p):
            if not pending:
                got = sha256_file(p)
                if got != e['sha256']:
                    raise ChecksumError(f'{wid}: {p} has sha256 {got}, registry expects {e["sha256"]}')
            return os.path.abspath(p)
    where = ', '.join(os.path.abspath(d) for d in (weights_dir, os.environ.get('SAMOR_WEIGHTS_DIR')) if d) or 'nowhere: SAMOR_WEIGHTS_DIR is not set'
    raise WeightNotFoundError(f'{wid}: file {e["filename"]} not found (searched {where}). Put the file in the weights directory and '
                              'set SAMOR_WEIGHTS_DIR (or pass weights_dir); WEIGHTS_MANIFEST.json lists the files of every config')


def status(wid, weights_dir=None):
    """-> 'ok' | 'missing' | 'pending' | 'ChecksumError: ...' for one registry id."""
    try:
        locate(wid, weights_dir)
        return 'ok'
    except PendingWeightError:
        return 'pending'
    except WeightNotFoundError:
        return 'missing'
    except ChecksumError as ex:
        return f'ChecksumError: {ex}'


def verify_all(weights_dir=None):
    """-> {id: status} for every registry entry ('ok', 'missing', 'pending' or 'ChecksumError: ...'); every located file is
    SHA-256 checked."""
    return {wid: status(wid, weights_dir) for wid in catalog()}


def config_weight_ids(cfg, variant=None):
    """-> {role: registry id} of one generator config (dict) and MaskT option (default: the config's maskT_default)."""
    w = cfg['weights']
    opt = variant or w.get('maskT_default')
    if opt not in w['maskT_options']:
        raise ValueError(f"{cfg['name']}: choose variant from {sorted(w['maskT_options'])} (got {opt!r})")
    return {'tokenizer': w['tokenizer'], 'maskT': w['maskT_options'][opt], 'resT': w['resT']}
