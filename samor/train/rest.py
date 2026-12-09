"""Rest family: long-sequence token cache (``encode-rest``), cache builder (format
``samor_token_cache_v2_longseq``; the UniML3D caches use the tag ``samor_token_cache_v2_longseq__r17_v3src_v1``).

Per clip (frozen rest tokenizer + frozen long-sequence strategy E1/D2):
* the clip is loaded once with a 256-frame long load (``rest_data.load_item``; clips longer than 256 frames keep their first 256);
* full token sequence (N = ceil(F/4), 9, 6): one padded 16-token window if N <= 16, else the E1 encode (16-token windows at hop 8,
  mid-overlap ownership; ``longseq_v1.encode_long``);
* S2 windows: 16-token crops at token stride 8 plus the final aligned crop (N <= 16: the single padded window), each with its
  token-valid mask, seq_len and the caption embedding row of chunk (4 * start) // 64;
* cache key = sha256 of (format, tokenizer fingerprint, token schema, strategy hash, sorted-id sha256, list file path + sha256,
  loader settings, caption directory, sha256 of the text rows).
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import torch

from .. import longseq_v1 as LS
from ..models import root_token as RT
from .common import load_tokenizer, sha_file
from .rest_data import caption_rows, load_item, text_row

FORMAT = 'samor_token_cache_v2_longseq'
WLONG = 256


def loader_settings(split):
    return dict(window=64, long_load_window=WLONG, min_frames=16, max_joints=72, tpose_from_frame0=False, name_source='gt',
                root_schema='fixed_xy_height_v1', pad_mode='last_frame',
                windows='16-token crops at token stride 8 + final aligned crop; N<=16: one padded window', split=split)


def cache_key(fmt, tok_hash, schema, strategy_hash, ids, list_file, loader, caption_dir, text_sha):
    blob = json.dumps(dict(format=fmt, tokenizer=tok_hash, schema=schema, strategy=strategy_hash,
                           ids=hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest(), list_file=list_file, loader=loader,
                           caption_embs_dir=caption_dir, text_rows_sha256=text_sha), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest(), json.loads(blob)


def strategy(s1_ck_entry_hash=None):
    sv, sh = LS.strategy_version('E1', 'D2')
    if s1_ck_entry_hash and sh != s1_ck_entry_hash:
        raise ValueError(f'long-sequence strategy hash {sh} != registered {s1_ck_entry_hash}')
    return sv, sh


def windows_for(N):
    return [0] if N <= LS.W_TOK else LS.window_starts_tok(N, 8)


@torch.no_grad()
def build_split(s1, tok_hash, strat_hash, motions_dir, proc_dir, caption_dir, list_file, split, out_path, device, sids=None, fmt=FORMAT,
                variant_dirs=None):
    dev = torch.device(device)
    lists = list_file if isinstance(list_file, (list, tuple)) else [list_file]
    ids = []
    for lf in lists:                                                    # several lists are concatenated
        ids += [l.strip() for l in open(lf) if l.strip() and l.strip() not in ids]
    if sids:
        keep = set(sids); ids = [s for s in ids if s in keep]
    caps = {s: caption_rows(caption_dir, s) for s in ids}
    ids = [s for s in ids if caps[s]]                                   # require_caption (the research loader's caption filter)
    TOK, TOKOFF, IDX, TV, SL, T0, CLIP, TXT, SIDS, FR = [], [0], [], [], [], [], [], [], [], []
    t_ = time.time()
    for ci, sid in enumerate(ids):
        x = load_item(os.path.join(motions_dir, f'{sid}.npz'), os.path.join(proc_dir, f'{sid}.npz'), window=WLONG)
        F = int(x['seq_len']); N = LS.n_tokens(F)
        if N <= LS.W_TOK:
            full16 = LS.encode_windows(s1, [LS.slice_window(x, 0, F)], dev)[0].cpu(); toks = full16[:N]; wins = [(0, full16)]
        else:
            toks, _, _ = LS.encode_long(s1, x, F, 'E1', dev); toks = toks.cpu(); wins = [(st, toks[st:st + 16]) for st in windows_for(N)]
        TOK.append(toks.numpy().astype(np.int16)); TOKOFF.append(TOKOFF[-1] + N); SIDS.append(sid); FR.append(F)
        for st, w16 in wins:
            sl = min(64, F - 4 * st)
            tv = RT.token_valid_mask(torch.tensor([sl]), 16, 2, 9, B=1)[0].numpy()
            te = text_row(caps[sid], (4 * st) // 64)
            if not np.abs(te).sum() > 0:
                raise RuntimeError(f'{sid}: no caption embedding')
            IDX.append(w16.numpy().astype(np.int16)); TV.append(tv); SL.append(sl); T0.append(4 * st); CLIP.append(ci); TXT.append(te)
    TXT = np.stack(TXT); text_sha = hashlib.sha256(TXT.tobytes()).hexdigest()
    loader = loader_settings(split)
    lf_key = dict(path=lists[0], sha256=sha_file(lists[0])) if len(lists) == 1 else [dict(path=x, sha256=sha_file(x)) for x in lists]
    key, parts = cache_key(fmt, tok_hash, RT.token_schema(s1), strat_hash, SIDS, lf_key, loader, caption_dir, text_sha)
    np.savez(out_path, tokens=np.concatenate(TOK), tok_offset=np.array(TOKOFF, np.int64), clip_sid=np.array(SIDS), clip_frames=np.array(FR, np.int32),
             indices=np.stack(IDX), token_valid=np.stack(TV), seq_len=np.array(SL, np.int32), t0=np.array(T0, np.int32),
             clip=np.array(CLIP, np.int32), text=TXT, cache_key=np.str_(key))
    meta = dict(cache_key=key, key_parts=parts, n_clips=len(SIDS), n_windows=len(IDX), frames=dict(min=int(min(FR)), max=int(max(FR)), mean=float(np.mean(FR))),
                n_clips_le64=int(sum(f <= 64 for f in FR)), windows_per_clip_max=int(np.bincount(CLIP).max()),
                real_token_fraction=float(np.stack(TV).mean()), text_rows_sha256=text_sha, text_norm_mean=float(np.linalg.norm(TXT, axis=1).mean()),
                npz_sha256=sha_file(out_path), wall_s=round(time.time() - t_, 1), limit_clips=None, subset_of_list=bool(sids))
    with open(out_path + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    tv_out = None
    if variant_dirs:                                                    # caption / generic / detail rows in cache clip order (for training)
        E = np.zeros((len(SIDS), 3, 768), np.float32)
        for i, s in enumerate(SIDS):
            for v, dname in enumerate(variant_dirs):
                E[i, v] = np.load(os.path.join(dname, f'{s}.npz'), allow_pickle=True)['embs'][0]
        tv_out = (np.array(SIDS), E)
    return meta, tv_out


def build_cache(motions_dir, proc_dir, caption_dir, split_files, out_dir, tokenizer='rest_s1', device='cuda', weights_dir=None, sids=None,
                fmt=FORMAT, variant_dirs=None):
    """split_files: {'train': list file or [list files] (several are concatenated), 'val': list file}; sids: optional {split: [sid, ...]} subset. variant_dirs: optional
    [caption_dir, generic_dir, detail_dir] -> also writes <out_dir>/text_variants.npz (train_/val_ sid + embs) in cache clip order."""
    os.makedirs(out_dir, exist_ok=True)
    s1, ck, s1_sha, th, wid = load_tokenizer(tokenizer, 'rest', weights_dir)
    from .. import registry
    _, sh = strategy(registry.catalog()[wid].get('strategy_hash'))
    s1.to(device)
    allm = {}; TVO = {}
    for split in ('val', 'train'):
        meta, tvo = build_split(s1, th, sh, motions_dir, proc_dir, caption_dir, split_files[split], split, os.path.join(out_dir, f'{split}.npz'), device,
                                sids=(sids or {}).get(split), fmt=fmt, variant_dirs=variant_dirs)
        allm[split] = meta
        if tvo is not None:
            TVO[f'{split}_sid'], TVO[f'{split}_embs'] = tvo
    if TVO:
        np.savez(os.path.join(out_dir, 'text_variants.npz'), version=np.str_('text_variants'), variants=np.array(['caption', 'generic', 'detail']), **TVO)
    allm['tokenizer'] = dict(id=wid, sha256=s1_sha, fingerprint=th); allm['strategy_hash'] = sh
    with open(os.path.join(out_dir, 'caches.json'), 'w') as f:
        json.dump(allm, f, indent=1)
    return allm
