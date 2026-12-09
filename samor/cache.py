"""Token-cache fingerprints: a cache may only be used with the tokenizer, anchor convention and slot layout it was built with.

Two cache formats exist:
* rest: ``samor_token_cache_v2_longseq*`` (``<split>.npz.json`` with ``cache_key`` and ``key_parts``: tokenizer fingerprint,
  long-sequence strategy hash, token schema, loader settings);
* first-frame window cache: ``samor_firstframe_window_cache_v1`` / ``_v2`` (``META.json``: tokenizer file sha256, root_slot False,
  window 64, fps, cache key, graph edges (v2: 8-type; v1: 6-type), per-window anchor fingerprints ``anchor_fp`` =
  sha1(float32 padded anchor)[:16]). The cache key must equal the one stored in the S2 checkpoints trained on it.
"""
from .errors import IncompatibleCheckpointError


def check_cache_meta(meta, bundle):
    """Raise IncompatibleCheckpointError if the cache described by ``meta`` was not built for ``bundle``."""
    cfg = bundle.config; fam = bundle.family; reasons = []
    if str(meta.get('schema', '')).startswith('samor_firstframe_window_cache_v'):
        if fam != 'firstframe':
            reasons.append(f"first-frame window cache cannot be used with the {fam!r} family")
        if meta.get('s1_sha256') != bundle.sha256['tokenizer']:
            reasons.append(f"cache tokenizer sha256 {str(meta.get('s1_sha256'))[:16]}... != loaded tokenizer {bundle.sha256['tokenizer'][:16]}...")
        if meta.get('root_slot') not in (False, None) or int(cfg['slots']['root']) != 0:
            reasons.append(f"root slot: cache root_slot={meta.get('root_slot')}, config root slots={cfg['slots']['root']}")
        want = cfg.get('cache') or {}
        if want.get('format') and meta.get('schema') != want['format']:
            reasons.append(f"cache schema {meta.get('schema')!r} != config cache format {want['format']!r}")
        if want.get('cache_key') and meta.get('cache_key') and meta['cache_key'] != want['cache_key']:
            reasons.append(f"cache key {meta['cache_key']} != config cache key {want['cache_key']}")
        for r_ in ('maskT', 'resT'):
            k_ = (bundle.s2_meta.get(r_) or {}).get('cache_key')
            if k_ and meta.get('cache_key') and k_ != meta['cache_key']:
                reasons.append(f"{r_} was trained on cache {k_}, this cache is {meta['cache_key']}")
        m_edges = 'chain8' if '8-type' in str(meta.get('edges', '')) else ('basic6' if meta.get('schema') == 'samor_firstframe_window_cache_v1' else None)
        if m_edges and m_edges != cfg['skeleton']['edge_scheme']:
            reasons.append(f"cache graph edges {m_edges} != config edge scheme {cfg['skeleton']['edge_scheme']}")
        for k in ('window', 'fps', 'parts', 'levels', 'codebook'):
            if k in want and meta.get(k) != want[k]:
                reasons.append(f"cache {k}={meta.get(k)} != config {want[k]}")
    elif str((meta.get('key_parts') or {}).get('format', '')).startswith('samor_token_cache_v2_longseq'):
        kp = meta['key_parts']; sc = kp.get('schema') or {}; ld = kp.get('loader') or {}
        if fam != 'rest':
            reasons.append(f"rest long-sequence token cache cannot be used with the {fam!r} family")
        if kp.get('tokenizer') != bundle.tokenizer_hash:
            reasons.append(f"cache tokenizer fingerprint {str(kp.get('tokenizer'))[:16]}... != loaded tokenizer {bundle.tokenizer_hash[:16]}...")
        sh = (cfg.get('decode') or {}).get('strategy_hash')
        if sh and kp.get('strategy') != sh:
            reasons.append(f"cache strategy {str(kp.get('strategy'))[:16]}... != config strategy {sh[:16]}...")
        nt = int(cfg['slots']['body']) + int(cfg['slots']['root'])
        if int(sc.get('num_tokens', -1)) != nt:
            reasons.append(f"cache has {sc.get('num_tokens')} token slots, config expects {nt}")
        if bool(ld.get('tpose_from_frame0', False)) != (cfg['anchor']['type'] == 'first_frame'):
            reasons.append(f"cache anchor convention tpose_from_frame0={ld.get('tpose_from_frame0')} does not match anchor {cfg['anchor']['type']!r}")
    else:
        reasons.append('unknown cache format (no first-frame schema and no rest key_parts)')
    if reasons:
        raise IncompatibleCheckpointError(f"token cache is not compatible with config {cfg['name']!r}", reasons)


def check_window_anchor(rig, anchor_fp):
    """The S2 condition must be the exact anchor the window was encoded with (first-frame window caches)."""
    got = rig.anchor_fingerprint()
    if got != anchor_fp:
        raise IncompatibleCheckpointError('anchor fingerprint mismatch',
                                          [f'rig anchor fingerprint {got} != cached window anchor fingerprint {anchor_fp} '
                                           '(tokens encoded under a different first-frame anchor must not be paired with this rig)'])
