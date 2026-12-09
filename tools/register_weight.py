#!/usr/bin/env python3
"""Check a checkpoint against its registry entry and (with --write) record its SHA-256 / size in samor/configs/weights.json.

    python tools/register_weight.py <weight_id> <path/to/checkpoint.pth> [--write]

Checks (S2 entries): embedded config builds with the release builders and loads with strict=True; embedded ``family``,
``root_slot`` and ``tokenizer_sha256`` / ``tokenizer_hash`` (when present) match the entry's family and required tokenizer;
slot count / RVQ depth / codebook size match that tokenizer; a small synthetic forward pass is finite (interface check only,
not a quality check). Tokenizer entries: strict load and fingerprint. Nothing is written unless every check passes.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from samor import registry  # noqa: E402
from samor.models.root_token import tokenizer_hash  # noqa: E402
from samor.models.stage1 import Stage1PartVQVAE  # noqa: E402
from samor.models.variants import build_maskT, build_resT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('weight_id'); ap.add_argument('path'); ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    e = registry.entry(a.weight_id); cat = registry.catalog()
    sha = registry.sha256_file(a.path); size = os.path.getsize(a.path)
    ck = torch.load(a.path, map_location='cpu', weights_only=True, mmap=True); cfg = ck['config']
    report = dict(id=a.weight_id, sha256=sha, bytes=size, checks={})
    ok = True

    def chk(name, cond, detail=''):
        nonlocal ok
        report['checks'][name] = dict(ok=bool(cond), detail=detail); ok &= bool(cond)

    if e.get('sha256'):
        chk('sha256 equals registered value', sha == e['sha256'], f'{sha} vs {e["sha256"]}')
    if e['role'] == 'tokenizer':
        m = Stage1PartVQVAE(cfg); m.load_state_dict(ck['model_state_dict'], strict=True)
        th = tokenizer_hash(m)
        chk('strict load', True)
        if e.get('tokenizer_hash'):
            chk('tokenizer fingerprint', th == e['tokenizer_hash'], th)
    else:
        tok = cat[e['requires_tokenizer']]
        tck = torch.load(registry.locate(e['requires_tokenizer']), map_location='cpu', weights_only=True, mmap=True)['config']
        s1_root = bool(tck.get('use_root_token'))
        chk('family', ck.get('family', e['family']) == e['family'], str(ck.get('family')))
        chk('root slot', bool(cfg.get('root_slot')) == s1_root and bool(ck.get('root_slot', cfg.get('root_slot'))) == s1_root,
            f"config root_slot={cfg.get('root_slot')}, top-level root_slot={ck.get('root_slot')}, tokenizer root token={s1_root}")
        for k in ('num_parts', 'num_quantizers', 'codebook_size'):
            chk(f'{k} matches tokenizer', int(cfg[k]) == int(tck[k]), f'{cfg[k]} vs {tck[k]}')
        if 'tokenizer_sha256' in ck:
            chk('embedded tokenizer_sha256', ck['tokenizer_sha256'] == tok['sha256'], ck['tokenizer_sha256'])
        wck = (e.get('cache_keys') or {}).get('train_window_cache')
        if wck and 'cache_key' in ck:
            chk('embedded cache_key equals the registered training cache', ck['cache_key'] == wck, f"{ck['cache_key']} vs {wck}")
        if 'group_cache_key' in e:
            chk('embedded group_cache_key equals the registered group cache', ck.get('group_cache_key') == e['group_cache_key'], f"{ck.get('group_cache_key')} vs {e['group_cache_key']}")
        if 'tokenizer_hash' in ck:
            chk('embedded tokenizer_hash', ck['tokenizer_hash'] == tok.get('tokenizer_hash'), ck['tokenizer_hash'])
        m = (build_maskT if e['role'] == 'maskT' else build_resT)(cfg)
        m.load_state_dict(ck['model_state_dict'], strict=True); m.eval()
        chk('strict load with release builder', True, f"token_scale={getattr(m, '_samor_tok_scale', None)} tied_head={getattr(m, '_samor_tied_head', None)}")
        B, J, T = 1, 5, 4; K = m.num_tokens
        tp = torch.randn(B, J, 3, generator=torch.Generator().manual_seed(0)) * .1
        ne = torch.zeros(B, J, 512); te = torch.zeros(B, cfg.get('clip_dim', 768)); gr = torch.zeros(B, J, J, dtype=torch.long); jm = torch.zeros(B, J, dtype=torch.bool)
        with torch.no_grad():
            if e['role'] == 'resT':
                out = m(torch.zeros(B, T, K, int(cfg['num_quantizers']), dtype=torch.long), torch.ones(B, dtype=torch.long), tp, ne, te, gr, gr, gr, jm)
            else:
                out = m(torch.full((B, T, K), m.mask_token_id, dtype=torch.long), tp, ne, te, gr, gr, gr, jm)
        chk('synthetic forward finite', bool(torch.isfinite(out).all()), str(tuple(out.shape)))
        report['embedded'] = {k: ck[k] for k in ('step', 'global_step', 'kind', 'weights', 'cache_key', 'cache_schema') if k in ck}
    report['all_ok'] = ok
    print(json.dumps(report, indent=1, default=str))
    if a.write:
        if not ok:
            sys.exit('not writing: checks failed')
        with open(registry.WEIGHTS_JSON) as f:
            W = json.load(f)
        W['weights'][a.weight_id].update(sha256=sha, bytes=size, status='available')
        if report.get('embedded', {}).get('step') is not None:
            W['weights'][a.weight_id]['step'] = report['embedded']['step']
        with open(registry.WEIGHTS_JSON, 'w') as f:
            json.dump(W, f, indent=1)
        print('registered', a.weight_id)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
