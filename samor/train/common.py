"""Helpers shared by the re-encoding and training entry points."""
import collections
import hashlib
import json
import math
import os

import numpy as np
import torch

from .. import registry
from ..models.root_token import tokenizer_hash
from ..models.stage1 import Stage1PartVQVAE

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH_A = os.path.join(_HERE, 'configs', 'train', 's2_arch_A.json')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def load_tokenizer(spec, expect_family, weights_dir=None, preserve_rng=True):
    """spec: a registry id (e.g. 'ff_s1_ep83', 'rest_s1') or a checkpoint path. Returns (s1 (eval, frozen), checkpoint dict,
    sha256, tokenizer fingerprint). Refuses a tokenizer registered for the other family or as a non-generator tokenizer, and a
    file whose fingerprint differs from the registered one. preserve_rng: build the S1 network without moving the global CPU RNG
    (the first-frame trainer never builds S1; the rest trainer builds it after seeding, so it passes False to keep the research
    initialisation stream)."""
    cat = registry.catalog()
    if spec in cat:
        wid, path = spec, registry.locate(spec, weights_dir)
    else:
        path = os.path.abspath(spec); wid = registry.identify(path)
    if wid is None:
        raise ValueError(f'{path} is not a registered tokenizer')
    e = cat[wid]
    if e.get('role') != 'tokenizer' or not e.get('generator_tokenizer') or e.get('family') != expect_family:
        raise ValueError(f'{wid!r} is not the {expect_family} generator tokenizer (role {e.get("role")}, family {e.get("family")}, '
                         f'generator_tokenizer {e.get("generator_tokenizer")})')
    ck = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if preserve_rng:
        with torch.random.fork_rng(devices=[]):
            s1 = Stage1PartVQVAE(ck['config'])
    else:
        s1 = Stage1PartVQVAE(ck['config'])
    s1.load_state_dict(ck['model_state_dict'], strict=True); s1.eval()
    for p in s1.parameters():
        p.requires_grad_(False)
    th = tokenizer_hash(s1)
    if e.get('tokenizer_hash') and th != e['tokenizer_hash']:
        raise ValueError(f'{wid}: tokenizer fingerprint {th} != registered {e["tokenizer_hash"]}')
    return s1, ck, registry.sha256_file(path), th, wid


def arch_config(path=None):
    with open(path or ARCH_A) as f:
        a = json.load(f)
    a.pop('_note', None)
    return a


def mixture_weights(sids_of_rows, clip_meta, source_weights, type_alpha):
    """UniMate MixtureSampler weights per row (copied formula): per clip = source share x n_type^(1-alpha) / Z_source / n_type,
    split evenly over the clip's rows. sids_of_rows: list of the clip index of every row; clip_meta: {clip index: (source, type)}."""
    cl = np.asarray(sids_of_rows); nw = np.bincount(cl, minlength=int(cl.max()) + 1); clips = sorted(set(cl.tolist()))
    typ = {c: tuple(clip_meta[c]) for c in clips}; ntype = collections.Counter(typ.values()); a = float(type_alpha); sw = source_weights
    srcs = sorted({t[0] for t in typ.values()}); wsum = sum(float(sw[x]) for x in srcs)
    zz = {x: sum(n ** (1 - a) for t, n in ntype.items() if t[0] == x) for x in srcs}
    cw = {c: float(sw[typ[c][0]]) / wsum * ntype[typ[c]] ** (1 - a) / zz[typ[c][0]] / ntype[typ[c]] for c in clips}
    return torch.tensor([cw[c] / nw[c] for c in cl], dtype=torch.double), {x: round(float(sum(cw[c] for c in clips if typ[c][0] == x)), 4) for x in srcs}


def lr_lambda(warmup, max_steps, lr_floor):
    WU, MAXS, LRF = int(warmup), int(max_steps), float(lr_floor or 0.0)
    return lambda s: (s + 1) / WU if s < WU else LRF + (1 - LRF) * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - WU) / max(1, MAXS - WU))))


def atomic_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp); os.replace(tmp, path)


def init_s2_from_s1(model, kind, s1_state_dict, root_codebook='shared'):
    """Part queries (and, for ResT, per-level code embeddings, incl. the independent root codebooks) from the S1 tokenizer."""
    model.load_s1_part_queries(s1_state_dict)
    if kind == 'resT':
        with torch.no_grad():
            split = root_codebook == 'independent'
            for q in range(model.num_quantizers):
                cb = s1_state_dict[f'vq.body.quantizers.{q}.embedding' if split else f'vq.quantizers.{q}.embedding']
                model.code_embs.data[q, :cb.shape[0]] = cb
                if split:
                    rc = s1_state_dict[f'vq.root.quantizers.{q}.embedding']
                    model.root_code_embs.data[q, :rc.shape[0]] = rc
