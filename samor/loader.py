"""Family-aware checkpoint loading with compatibility checks.

``load_bundle`` resolves the tokenizer (S1), MaskT and ResT of a config, verifies them, and only then builds the networks.
It REJECTS (``IncompatibleCheckpointError``, listing every failed check) instead of loading a dimension-compatible but wrong
combination:

* registry pairing: each file is identified by SHA-256; the tokenizer must be the config's tokenizer and registered as a
  generator tokenizer (the ep85 reconstruction-table S1 and the RVQ-4 transfer S1 are not), every S2 file must belong to the
  config's family and require exactly that tokenizer;
* family / anchor convention: S1 ``tpose_from_frame0`` must match the family anchor (first-frame vs rest);
* slot layout: body slots, root slot count (S1 root token vs S2 ``root_slot``), root vocabulary, RVQ depth and codebook size;
* tokenizer fingerprint: ``tokenizer_hash`` of the loaded S1 (sha256 over its state and config) must equal the registered value,
  and any fingerprint embedded in an S2 checkpoint (``tokenizer_hash``, ``tokenizer_sha256``, ``stage1_path`` basename,
  ``family``, ``root_slot``) must agree.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch

from . import registry
from .config import load_config
from .errors import IncompatibleCheckpointError, MalformedCheckpointError, UnsupportedConfigError, WeightNotFoundError
from .models.root_token import tokenizer_hash as _tokenizer_hash
from .models.stage1 import Stage1PartVQVAE
from .models.variants import build_maskT, build_resT

# S1 options whose code is not part of the release (no released tokenizer uses them)
_S1_BLOCKED = ('use_1d_branch', 'use_global_branch', 'use_plan_cond', 'use_foot_cond', 'use_hand_cond', 'use_mogents_vq',
               'use_mogents_fusion', 'use_mogents_aligned_fusion', 'clip_part_init', 'continuous', 'use_trans_head', 'use_contact_head')
# basename of the ep83 file as recorded by older first-frame S2 configs (``stage1_path``); the current S2 files embed the S1
# SHA-256 / fingerprint instead, and a file given by path that records a different stage1_path is refused
_EMBEDDED_S1_BASENAME = {'ff_s1_ep83': 'nDrpRvqd_ep83_best_pos_snapshot.pth'}


def _load_ckpt(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def _check_s1_config(cfg):
    bad = [k for k in _S1_BLOCKED if cfg.get(k)]
    if cfg.get('feature_mode', 'unified') != 'unified':
        bad.append(f"feature_mode={cfg.get('feature_mode')!r} (HumanML3D-263 branch is not part of this release)")
    if cfg.get('vq_mode', 'rvq') != 'rvq':
        bad.append(f"vq_mode={cfg.get('vq_mode')!r}")
    if bad:
        raise UnsupportedConfigError(f'S1 config uses options outside the release: {bad}')


@dataclass
class Bundle:
    config: dict
    family: str
    s1: torch.nn.Module
    maskT: torch.nn.Module
    resT: torch.nn.Module
    ids: dict
    paths: dict
    sha256: dict
    tokenizer_hash: str
    device: str
    maskT_option: str = None
    s2_meta: dict = field(default_factory=dict)

    def summary(self):
        return dict(config=self.config['name'], family=self.family, variant=self.config['variant'], maskT_option=self.maskT_option,
                    weights={k: dict(id=self.ids[k], sha256=self.sha256[k]) for k in self.ids}, tokenizer_hash=self.tokenizer_hash,
                    token_scale=getattr(self.maskT, '_samor_tok_scale', None), resT_tied_head=getattr(self.resT, '_samor_tied_head', False),
                    maskT_layers=len(self.maskT.blocks), resT_layers=len(self.resT.blocks))


def _resolve(role, cfg, option, overrides, weights_dir, allow_pending):
    """-> (registry id or None, path)."""
    ov = (overrides or {}).get(f'{role}_path')
    if ov:
        p = os.path.abspath(ov)
        return registry.identify(p), p
    if role == 'maskT':
        wid = cfg['weights']['maskT_options'][option]
    else:
        wid = cfg['weights'][role]
    return wid, registry.locate(wid, weights_dir, allow_pending=allow_pending)


def load_bundle(config, device='cuda', variant=None, weights_dir=None, overrides=None, allow_pending=False, strict_registry=True):
    """config: name or dict. variant: key of ``weights.maskT_options`` (default ``maskT_default``).
    overrides: {'tokenizer_path'|'maskT_path'|'resT_path': path} to load files by path (they are identified by SHA-256).
    strict_registry=False skips the registry-pairing check (the structural and fingerprint checks always run)."""
    cfg = load_config(config) if isinstance(config, str) else config
    fam = cfg['family']
    option = variant or cfg['weights'].get('maskT_default')
    if option not in cfg['weights']['maskT_options']:
        raise ValueError(f"{cfg['name']}: choose variant from {sorted(cfg['weights']['maskT_options'])} (got {option!r})")
    ids, paths = {}, {}
    for role in ('tokenizer', 'maskT', 'resT'):
        try:
            ids[role], paths[role] = _resolve(role, cfg, option, overrides, weights_dir, allow_pending)
        except WeightNotFoundError as e:
            need = [registry.entry(w)['filename'] for w in registry.config_weight_ids(cfg, option).values()]
            raise WeightNotFoundError(f"config {cfg['name']!r} (maskT option {option!r}) needs the files {need}. {e}") from None
    sha = {r: registry.sha256_file(p) for r, p in paths.items()}
    reasons = []
    expect_tok = cfg['weights']['tokenizer']

    # ---- 1. registry pairing -------------------------------------------------------------------------------------------
    cat = registry.catalog()
    if strict_registry:
        for role in ('tokenizer', 'maskT', 'resT'):
            if ids[role] is None:
                reasons.append(f'{role}: {paths[role]} (sha256 {sha[role][:16]}...) is not a registered checkpoint')
        t = ids['tokenizer']
        if t is not None:
            te = cat[t]
            if t != expect_tok:
                reasons.append(f"tokenizer is registry entry {t!r} but config {cfg['name']!r} requires {expect_tok!r}")
            if te.get('role') != 'tokenizer':
                reasons.append(f"tokenizer file is registered as a {te.get('role')!r}, not a tokenizer")
            elif not te.get('generator_tokenizer'):
                reasons.append(f"{t!r} is registered as a non-generator tokenizer ({te.get('label', '')[:80]}...)")
            if te.get('family') != fam:
                reasons.append(f"tokenizer {t!r} belongs to family {te.get('family')!r}, config family is {fam!r}")
        for role in ('maskT', 'resT'):
            w = ids[role]
            if w is None:
                continue
            e = cat[w]
            if e.get('role') != role:
                reasons.append(f"{role} file is registry entry {w!r} with role {e.get('role')!r}")
            if e.get('family') != fam:
                reasons.append(f"{role} {w!r} belongs to family {e.get('family')!r}, config family is {fam!r}")
            if t is not None and e.get('requires_tokenizer') != t:
                reasons.append(f"{role} {w!r} requires tokenizer {e.get('requires_tokenizer')!r}, got {t!r}")
            allowed = set(cfg['weights']['maskT_options'].values()) if role == 'maskT' else {cfg['weights']['resT']}
            if w not in allowed:
                reasons.append(f"{role} {w!r} is registered for variant {e.get('variant')!r}, not part of config {cfg['name']!r} "
                               f"(expects {sorted(allowed)})")

    # ---- 2. structural checks from the checkpoint configs (no weights built yet) -------------------------------------
    def _read(role):
        try:
            ck = _load_ckpt(paths[role])
        except Exception as e:   # truncated / not a torch zip / unsafe pickle: a typed refusal, never a raw torch error
            raise MalformedCheckpointError(f"refusing to load config {cfg['name']!r} (maskT option {option!r})", reasons + [
                f"{role}: {os.path.basename(paths[role])} is not a readable PyTorch checkpoint ({type(e).__name__}: {str(e)[:120]})"])
        if not isinstance(ck, dict) or not isinstance(ck.get('config'), dict) or 'model_state_dict' not in ck:
            raise MalformedCheckpointError(f"refusing to load config {cfg['name']!r} (maskT option {option!r})", reasons + [
                f"{role}: {os.path.basename(paths[role])} is not a SAMoR checkpoint (needs 'config' and 'model_state_dict')"])
        return ck
    ck1 = _read('tokenizer'); c1 = ck1['config']
    ck_mt = _read('maskT'); ck_rs = _read('resT')
    _check_s1_config(c1)
    want_f0 = cfg['anchor']['type'] == 'first_frame'
    if bool(c1.get('tpose_from_frame0', False)) != want_f0:
        reasons.append(f"anchor convention: S1 tpose_from_frame0={c1.get('tpose_from_frame0')} but family {fam!r} uses anchor "
                       f"{cfg['anchor']['type']!r}")
    s1_root = 1 if c1.get('use_root_token') else 0
    if s1_root != int(cfg['slots']['root']):
        reasons.append(f"root slots: S1 has {s1_root} root slot(s), family {fam!r} expects {cfg['slots']['root']}")
    if int(c1.get('num_parts', 8)) != int(cfg['slots']['body']):
        reasons.append(f"body slots: S1 has {c1.get('num_parts')}, config expects {cfg['slots']['body']}")
    s1_rootcb = str(c1.get('root_codebook', 'shared'))
    for role, ck in (('maskT', ck_mt), ('resT', ck_rs)):
        c2 = ck['config']
        r2 = 1 if c2.get('root_slot') else 0
        if r2 != s1_root:
            reasons.append(f"root slots: {role} has {r2} root slot(s) ({int(c2.get('num_parts', 8)) + r2} token slots), "
                           f"S1 tokenizer has {s1_root} ({int(c1.get('num_parts', 8)) + s1_root} token slots)")
        if r2 and str(c2.get('root_codebook', 'shared')) != s1_rootcb:
            reasons.append(f"root vocabulary: {role} root_codebook={c2.get('root_codebook')!r}, S1 root_codebook={s1_rootcb!r}")
        for k in ('num_parts', 'num_quantizers', 'codebook_size'):
            if k in c2 and int(c2[k]) != int(c1[k]):
                reasons.append(f'{role} {k}={c2[k]} but S1 {k}={c1[k]}')
        if 'family' in ck and ck['family'] != fam:
            reasons.append(f"{role} checkpoint declares family {ck['family']!r}, config family is {fam!r}")
        if 'root_slot' in ck and bool(ck['root_slot']) != bool(s1_root):
            reasons.append(f"{role} checkpoint declares root_slot={ck['root_slot']}, S1 has root token={bool(s1_root)}")
        if 'tokenizer_sha256' in ck and ck['tokenizer_sha256'] != sha['tokenizer']:
            reasons.append(f"{role} was trained against tokenizer file sha256 {ck['tokenizer_sha256'][:16]}..., "
                           f"loaded tokenizer is {sha['tokenizer'][:16]}...")
        want_ck = (cfg.get('cache') or {}).get('cache_key')
        if want_ck and 'cache_key' in ck and ck['cache_key'] != want_ck:
            reasons.append(f"{role} was trained on token cache {ck['cache_key']} ({ck.get('cache_schema')}), config expects cache {want_ck} "
                           f"({(cfg.get('cache') or {}).get('format')})")
        if 'group_cache_key' in (cfg.get('cache') or {}):                # Gait-group cache (MaskT only; ResT trained without a group)
            want_g = cfg['cache']['group_cache_key'] if role == 'maskT' else None
            if ck.get('group_cache_key') != want_g:
                reasons.append(f"{role} group cache {ck.get('group_cache_key')} != config group cache {want_g} "
                               f"(variant {cfg.get('variant')!r}: {'trained with' if want_g else 'trained without'} a group exposure cache)")
        sp = c2.get('stage1_path')
        exp_base = _EMBEDDED_S1_BASENAME.get(expect_tok)
        if sp and exp_base and os.path.basename(sp) != exp_base:
            reasons.append(f"{role} config stage1_path basename {os.path.basename(sp)!r} != {exp_base!r} (the {expect_tok} tokenizer)")
        if sp and ids['tokenizer'] in _EMBEDDED_S1_BASENAME and os.path.basename(sp) != _EMBEDDED_S1_BASENAME[ids['tokenizer']]:
            reasons.append(f"{role} config stage1_path basename {os.path.basename(sp)!r} does not name the loaded tokenizer")

    # ---- 3. tokenizer fingerprint (needs the S1 network; S2 weights are still untouched) ------------------------------
    s1 = Stage1PartVQVAE(c1)
    try:
        s1.load_state_dict(ck1['model_state_dict'], strict=True)
    except RuntimeError as e:
        raise MalformedCheckpointError(f"refusing to load config {cfg['name']!r}", reasons + [f'tokenizer state does not match its config: {str(e)[:200]}'])
    th = _tokenizer_hash(s1)
    exp_th = cat[expect_tok].get('tokenizer_hash')
    if exp_th and th != exp_th:
        reasons.append(f"tokenizer fingerprint {th[:16]}... != registered {expect_tok} fingerprint {exp_th[:16]}... "
                       f"(a different codebook even if shapes match)")
    for role, ck in (('maskT', ck_mt), ('resT', ck_rs)):
        if 'tokenizer_hash' in ck and ck['tokenizer_hash'] != th:
            reasons.append(f"{role} embeds tokenizer fingerprint {ck['tokenizer_hash'][:16]}..., loaded S1 is {th[:16]}...")
    if fam == 'rest':
        sh = cat[expect_tok].get('strategy_hash')
        if 'strategy_hash' in ck_rs and sh and ck_rs['strategy_hash'] != sh:
            reasons.append(f"resT long-sequence strategy {ck_rs['strategy_hash'][:16]}... != {sh[:16]}...")
    if reasons:
        raise IncompatibleCheckpointError(f"refusing to load config {cfg['name']!r} (maskT option {option!r})", reasons)

    # ---- 4. build S2 (with the parameter-free behaviours) and load strictly ------------------------------------------
    try:
        mt = build_maskT(ck_mt['config']); mt.load_state_dict(ck_mt['model_state_dict'], strict=True)
        rs = build_resT(ck_rs['config']); rs.load_state_dict(ck_rs['model_state_dict'], strict=True)
    except RuntimeError as e:
        raise MalformedCheckpointError(f"refusing to load config {cfg['name']!r}", [f'S2 state does not match its config: {str(e)[:200]}'])
    for m in (s1, mt, rs):
        m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
    meta = {r: {k: ck[k] for k in ('step', 'global_step', 'epoch', 'weights', 'kind', 'cache_key', 'cache_schema', 'cache_keys') if k in ck}
            for r, ck in (('maskT', ck_mt), ('resT', ck_rs))}
    return Bundle(config=cfg, family=fam, s1=s1, maskT=mt, resT=rs, ids=ids, paths=paths, sha256=sha, tokenizer_hash=th,
                  device=str(device), maskT_option=option, s2_meta=meta)
