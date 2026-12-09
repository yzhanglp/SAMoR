"""Rest family S2 trainer (``train-rest``): MaskT NEW and ResT B1 training (it also accepts optional ``r30_budget`` groups / ``init_from`` continuation, unused by the released recipes). Only the options those recipes use are
kept; the random draws are made in the same order with the same generators:

* data: the rest long-sequence token cache (``encode-rest``) of the train / val split; rigs loaded per clip in cache order;
  ``r22_wholeclip``: every sample is a whole clip's token sequence (<= 64 tokens, padded) with its caption row, else the cached
  16-token windows (ResT B1);
* ``text_variants`` + ``text_variant_p``: per-sample caption / generic / detail draw (own generator, seed*13+5);
* ``r26_views`` {short_p, crop_npz}: with prob short_p a random motion-verified 16-token crop of the whole clip, only when the drawn
  caption variant is single-phase (own generator, seed*31+11);
* ``r26_aug`` {topo_p, topo_npz, jitter_p, jitter_sigma}: MaskT rig-condition views (precomputed mid-bone joint insertions,
  condition-only rest-pose jitter sigma x 0.94; own generator, seed*37+13); targets unchanged;
* ``window_weighting='unimate_mixture'`` (clip_meta, source_weights, type_alpha) and optional ``r30_budget`` groups;
* MaskT: masking 'orig' (cosine mix of temporal / token masks, force-full p, GT prefix p up to kmax, BERT 10 % random / 88 % MASK),
  CE with label smoothing on masked real tokens; ResT: all levels 1..R-1, CE on real tokens; cond drop (text zeroed), per-joint
  name dropout, bf16 autocast, AdamW, warm-up + cosine to lr_floor x lr, grad clip, optional parameter EMA (``r26_ema``);
* validation (val_seed generator reset per family): MaskT 'mix' + 'prefix8', ResT 'all_q'; selection = their sum;
* checkpoints: best.pth / latest.pth in log_dir and ``ckpt_steps`` snapshots (online + EMA) in snap_dir, each with tokenizer
  fingerprint, strategy hash and cache keys. Resume is not supported by this port.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from .. import registry
from ..models import root_token as RT
from ..models.variants import build_maskT, build_resT
from .common import arch_config, atomic_save, init_s2_from_s1, load_tokenizer, lr_lambda, mixture_weights
from .rest import strategy
from .rest_data import load_item

RIG_KEYS = RT.RIG_KEYS


def cosine_schedule(t):
    return torch.cos(t * math.pi * 0.5)


def get_variable_mask_f(B, T, K, device, force_mask_prob=0.0, g=None):
    r = torch.rand(B, device=device, generator=g)
    rand_probs = cosine_schedule(r)
    forced = torch.zeros(B, dtype=torch.bool, device=device)
    if force_mask_prob > 0:
        forced = torch.rand(B, device=device, generator=g) < force_mask_prob
        rand_probs[forced] = 1.0
    n_frames = torch.round(rand_probs * T).clamp(min=1).long()
    perm_t = torch.rand(B, T, device=device, generator=g).argsort(dim=-1)
    mask_t = perm_t < n_frames.unsqueeze(-1)
    mask_temporal = mask_t.unsqueeze(-1).expand(B, T, K)
    n_total = T * K
    n_rand = torch.round(rand_probs * n_total).clamp(min=1).long()
    perm_all = torch.rand(B, n_total, device=device, generator=g).argsort(dim=-1)
    mask_s = (perm_all < n_rand.unsqueeze(-1)).reshape(B, T, K)
    return mask_temporal | (mask_s & ~mask_temporal), forced


def apply_bert_masking(indices, mask, codebook_size, mask_token_id, g=None):
    def sub(m, p):
        return (torch.rand(m.shape, device=m.device, generator=g) < p) & m
    inp = indices.clone()
    mask_random = sub(mask, 0.1)
    rnd = torch.randint(0, codebook_size, indices.shape, device=indices.device, generator=g)
    inp[mask_random] = rnd[mask_random]
    remain = mask & ~mask_random
    inp[sub(remain, 0.88)] = mask_token_id
    return inp


def prefix_k(tv, prob, kmax, g=None, fixed=None):
    nv = tv.any(-1).sum(1)
    Bn = tv.shape[0]
    if fixed is not None:
        k = torch.full((Bn,), fixed, device=tv.device)
        return torch.where(nv > fixed, k, torch.zeros_like(k))
    use = torch.rand(Bn, device=tv.device, generator=g) < prob
    k = torch.randint(1, kmax + 1, (Bn,), device=tv.device, generator=g)
    k = torch.minimum(k, (nv - 1).clamp(min=0))
    return torch.where(use, k, torch.zeros_like(k))


def name_drop(rb, p, g=None):
    if p <= 0:
        return rb
    real = ~rb['mask']
    drop = (torch.rand(real.shape, device=real.device, generator=g) < p) & real
    rb = dict(rb); rb['name_embs'] = rb['name_embs'].masked_fill(drop.unsqueeze(-1), 0.0); rb['name_known'] = rb['name_known'] & ~drop
    return rb


def _reindex(sids_file, sids_cache, what, allow_missing=False):
    """rows of a per-clip file for the cache clips (matched by clip id). allow_missing: missing clips get -1 (caller fills 'no view' rows)."""
    pos = {str(s): i for i, s in enumerate(sids_file)}
    missing = [s for s in sids_cache if s not in pos]
    if missing and not allow_missing:
        raise ValueError(f'{what}: {len(missing)} cache clips missing (e.g. {missing[:3]})')
    return np.array([pos.get(s, -1) for s in sids_cache], np.int64)


def _take(arr, rows, fill=0):
    out = np.full((len(rows),) + arr.shape[1:], fill, dtype=arr.dtype)
    ok = rows >= 0; out[ok] = arr[rows[ok]]
    return out


class Trainer:
    def __init__(self, C, device='cuda', weights_dir=None):
        self.C = C
        random.seed(C['seed']); np.random.seed(C['seed']); torch.manual_seed(C['seed']); torch.cuda.manual_seed_all(C['seed'])
        self.dev = dev = torch.device(device)
        if C.get('mask_strategy', 'orig') != 'orig':
            raise ValueError('only mask_strategy "orig" is part of the released recipes')
        # S1 is built after seeding, as in the research trainer (its construction is part of the initialisation stream)
        self.s1, ck1, self.s1_sha, self.th, wid = load_tokenizer(C.get('tokenizer', 'rest_s1'), 'rest', weights_dir, preserve_rng=False)
        c1 = ck1['config']; _, self.sh = strategy(registry.catalog()[wid].get('strategy_hash'))
        self.caches = {}
        for split in ('train', 'val'):
            z = np.load(f"{C['cache_dir']}/{split}.npz", allow_pickle=False)
            meta = json.load(open(f"{C['cache_dir']}/{split}.npz.json"))
            if str(z['cache_key']) != meta['cache_key']:
                raise ValueError('cache npz/json key mismatch')
            if meta['key_parts']['tokenizer'] != self.th or meta['key_parts']['strategy'] != self.sh:
                raise ValueError('cache built with another tokenizer / strategy')
            sids = [str(s) for s in z['clip_sid']]
            if hashlib.sha256('\n'.join(sorted(sids)).encode()).hexdigest() != meta['key_parts']['ids']:
                raise ValueError('cache id hash mismatch')
            self.caches[split] = dict(z=z, meta=meta, sids=sids)
        self.rig = {}
        for split in ('train', 'val'):
            cols = {k: [] for k in RIG_KEYS}
            for s in self.caches[split]['sids']:
                x = load_item(os.path.join(C['motions_dir'], f'{s}.npz'), os.path.join(C['proc_dir'], f'{s}.npz'), window=64)
                for k in RIG_KEYS:
                    cols[k].append(torch.as_tensor(np.asarray(x[k])))
            r = {k: torch.stack(v) for k, v in cols.items()}
            r['tpose'] = r['tpose'].float(); r['name_embs'] = r['name_embs'].float(); r['mask'] = r['mask'].bool(); r['name_known'] = r['name_known'].bool()
            for k in ('dist', 'edge', 'same_chain'):
                r[k] = r[k].long()
            self.rig[split] = {k: v.to(dev) for k, v in r.items()}
        self.TR, self.VA = self._tensors('train'), self._tensors('val')
        if C.get('val_sids_file'):
            keep = set(l.strip() for l in open(C['val_sids_file']) if l.strip())
            kc = torch.tensor([i for i, x in enumerate(self.caches['val']['sids']) if x in keep], device=dev, dtype=torch.long)
            w = torch.isin(self.VA['clip'], kc).nonzero()[:, 0]
            self.VA = {k: (v[w] if torch.is_tensor(v) and v.shape[0] == self.VA['n'] else v) for k, v in self.VA.items()}; self.VA['n'] = int(len(w))
        tr_sids = self.caches['train']['sids']; TR = self.TR
        self.TVAR = None
        if C.get('text_variants'):
            tz = np.load(C['text_variants'], allow_pickle=False)
            rows = _reindex([str(x) for x in tz['train_sid']], tr_sids, 'text_variants')
            self.TVAR = torch.from_numpy(tz['train_embs'][rows]).float().to(dev)
            assert torch.equal(self.TVAR[TR['clip'], 0].cpu(), TR['text'].cpu()), 'variant 0 must equal the cached caption rows'
            self.TV_P = torch.tensor(C.get('text_variant_p', [1 / 3, 1 / 3, 1 / 3]), dtype=torch.float, device=dev)
            self.G_TV = torch.Generator(device=dev).manual_seed(int(C['seed']) * 13 + 5)
        self.R26V, self.R26A, self.R26E = C.get('r26_views'), C.get('r26_aug'), C.get('r26_ema')
        if C.get('aux_missing', 'error') not in ('error', 'disable'):
            raise ValueError(f"aux_missing {C.get('aux_missing')!r}")
        AM = C.get('aux_missing', 'error') == 'disable'                 # option: clips without crop / topology rows get no view
        self.aux_missing_rows = {}
        if self.R26V:
            assert C.get('r22_wholeclip') and self.TVAR is not None
            ce = np.load(self.R26V['crop_npz'], allow_pickle=False); rows = _reindex([str(x) for x in ce['sid']], tr_sids, 'crop_npz', AM)
            self.CROP_TEXT = torch.from_numpy(_take(ce['elig_text'], rows, False)).to(dev); self.CROP_OK = torch.from_numpy(_take(ce['starts_ok'], rows, False)).to(dev)
            Nn = _take(ce['N'], rows, 0); Nn[rows < 0] = TR['tv'].any(-1).sum(1).cpu().numpy()[rows < 0]
            self.CROP_N = torch.from_numpy(Nn).long().to(dev); self.aux_missing_rows['crop'] = int((rows < 0).sum())
            assert torch.equal(self.CROP_N.cpu(), TR['tv'].any(-1).sum(1).cpu()), 'crop npz N != whole-clip token counts'
            self.G_VIEW = torch.Generator(device=dev).manual_seed(int(C['seed']) * 31 + 11); self.SHORT_P = float(self.R26V['short_p']); self.CROP_T = 16
        if self.R26A:
            tz = np.load(self.R26A['topo_npz'], allow_pickle=False); rows = _reindex([str(x) for x in tz['sid']], tr_sids, 'topo_npz', AM)
            self.TOPO = {k: torch.from_numpy(_take(tz[k], rows, 0)).to(dev) for k in ('dist', 'edge', 'same_chain')}
            self.TOPO.update({k: torch.from_numpy(_take(tz[k], rows, 0).astype(np.int64)).to(dev) for k in ('p', 'c', 'J')})
            self.TOPO['ok'] = torch.from_numpy(_take(tz['ok'], rows, False)).to(dev)
            self.aux_missing_rows['topo'] = int((rows < 0).sum())
            self.G_AUG = torch.Generator(device=dev).manual_seed(int(C['seed']) * 37 + 13); self.NV_TOPO = int(tz['ok'].shape[1])
        # ---- model (arch config + S1 slot layout; part queries / ResT code embeddings from S1) ----
        self.KIND = KIND = C['kind']
        mcfg = arch_config(C.get('arch_config'))
        for k in ('num_parts', 'num_quantizers', 'codebook_size'):
            mcfg[k] = c1[k]
        mcfg['root_slot'] = True
        mcfg.update(C.get('arch_override') or {})
        mcfg['root_codebook'] = str(c1.get('root_codebook', 'shared'))
        for k in ('token_cache_train', 'token_cache_val', 'stage1_path', 'log_dir'):
            mcfg.pop(k, None)
        self.mcfg = mcfg
        self.model = model = build_maskT(mcfg) if KIND == 'maskT' else build_resT(mcfg)
        init_s2_from_s1(model, KIND, ck1['model_state_dict'], mcfg['root_codebook'])
        model.to(dev)
        if C.get('init_from'):                                           # optional continuation (fresh optimiser / schedule)
            model.load_state_dict(torch.load(C['init_from']['model'], map_location='cpu', weights_only=True)['model_state_dict'], strict=True)
        self.EMA = None
        if self.R26E:
            self.EMA = copy.deepcopy(model).eval()
            for p in self.EMA.parameters():
                p.requires_grad_(False)
            self.EMA_DECAY = float(self.R26E['decay'])
            if C.get('init_from', {}).get('ema'):
                self.EMA.load_state_dict(torch.load(C['init_from']['ema'], map_location='cpu', weights_only=True)['model_state_dict'], strict=True)
        self.opt = torch.optim.AdamW(model.parameters(), lr=C['lr'], weight_decay=C['weight_decay'])
        self.MAXS = int(C['max_steps'])
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda(C['warmup'], self.MAXS, C.get('lr_floor', 0.0)))
        self.crit = nn.CrossEntropyLoss(label_smoothing=C['label_smoothing'])
        self.CB = model.codebook_size; self.MASK_ID = getattr(model, 'mask_token_id', self.CB); self.R = int(c1['num_quantizers'])
        self.B = int(C['batch_size']); self.SPE = max(1, TR['n'] // self.B); self.SMALL = TR['n'] < self.B
        self.WW = C.get('window_weighting', 'uniform')
        if self.WW == 'unimate_mixture':
            meta_c = json.load(open(C['clip_meta'])); cl = TR['clip'].cpu().numpy()
            self.W_SAMPLE, self.shares = mixture_weights(cl, {c: meta_c[tr_sids[c]] for c in set(cl.tolist())}, C['source_weights'], C.get('type_alpha', 0.5))
            bud = C.get('r30_budget')
            if bud and (bud.get('groups') or float(bud.get('q', 0)) > 0):
                groups = bud.get('groups') or [dict(q=bud['q'], clips_file=bud['clips_file'])]
                qs = sum(float(g['q']) for g in groups); Wn = (1 - qs) * self.W_SAMPLE / self.W_SAMPLE.sum(); cl_list = TR['clip'].cpu().tolist()
                for g in groups:
                    bs = set(json.load(open(g['clips_file']))); bm = torch.tensor([tr_sids[int(c)] in bs for c in cl_list], dtype=torch.double)
                    if bm.sum() > 0:
                        Wn = Wn + float(g['q']) * bm / bm.sum()
                self.W_SAMPLE = Wn
        elif self.WW != 'uniform':
            raise ValueError(f'window_weighting {self.WW!r}')
        self.step, self.best, self.best_step, self.hist, self.losses = 0, float('inf'), 0, [], []

    # ------------------------------------------------------------------------------------------------ data views
    def _tensors(self, split):
        z = self.caches[split]['z']; dev = self.dev
        if self.C.get('r22_wholeclip'):
            off = z['tok_offset'].astype(np.int64); nc = len(off) - 1; Tm = int(np.diff(off).max())
            tok = z['tokens']; txt_all = z['text']; clip_all = z['clip']
            first = {}
            for i, c in enumerate(clip_all):
                first.setdefault(int(c), i)
            idx = np.zeros((nc, Tm) + tok.shape[1:], np.int64); tv = np.zeros((nc, Tm, tok.shape[1]), bool)
            for c in range(nc):
                n = int(off[c + 1] - off[c]); idx[c, :n] = tok[off[c]:off[c + 1]]; tv[c, :n] = True
            txt = np.stack([txt_all[first[c]] for c in range(nc)])
            return dict(idx=torch.from_numpy(idx).to(dev), tv=torch.from_numpy(tv).to(dev), text=torch.from_numpy(txt).float().to(dev),
                        clip=torch.arange(nc, device=dev), n=nc)
        n = len(z['clip'])
        return dict(idx=torch.from_numpy(z['indices'][:n].astype(np.int64)).to(dev), tv=torch.from_numpy(z['token_valid'][:n]).to(dev),
                    text=torch.from_numpy(z['text'][:n]).float().to(dev), clip=torch.from_numpy(z['clip'][:n].astype(np.int64)).to(dev), n=n)

    def batch_rig(self, split, clip):
        return {k: v[clip] for k, v in self.rig[split].items()}

    def r26_aug(self, rb, cl):
        dev = self.dev; A = self.R26A; TOPO = self.TOPO; G = self.G_AUG
        Bn = len(cl); MJ_ = rb['tpose'].shape[1]
        u1 = torch.rand(Bn, device=dev, generator=G); vs = torch.randint(0, self.NV_TOPO, (Bn,), device=dev, generator=G)
        u2 = torch.rand(Bn, device=dev, generator=G); nz = torch.randn(Bn, MJ_, 3, device=dev, generator=G)
        topo = (u1 < float(A['topo_p'])) & TOPO['ok'][cl, vs]; jit = u2 < float(A['jitter_p'])
        rb = {k: v.clone() for k, v in rb.items()}
        if topo.any():
            r = topo.nonzero()[:, 0]; c_, v_ = cl[r], vs[r]; J_, p_, ch_ = TOPO['J'][c_, v_], TOPO['p'][c_, v_], TOPO['c'][c_, v_]
            assert bool(rb['mask'][r, J_].all()) and not bool(rb['mask'][r, J_ - 1].any()), 'inserted joint must take the first padded slot'
            for k in ('dist', 'edge', 'same_chain'):
                rb[k][r] = TOPO[k][c_, v_].to(rb[k].dtype)
            rb['tpose'][r, J_] = 0.5 * (rb['tpose'][r, p_] + rb['tpose'][r, ch_])
            rb['mask'][r, J_] = False; rb['name_embs'][r, J_] = 0.0; rb['name_known'][r, J_] = False
        if jit.any():
            real = ~rb['mask']; real[:, 0] = False
            rb['tpose'] = rb['tpose'] + nz * (float(A['jitter_sigma']) * 0.94) * (real & jit[:, None]).unsqueeze(-1).float()
        return rb

    # ------------------------------------------------------------------------------------------------ objectives
    def maskT_loss(self, ids, tv, text, rb, g=None, train=True, fixed_prefix=None):
        C = self.C; Bn, T, K = ids.shape
        mask, forced = get_variable_mask_f(Bn, T, K, ids.device, C['force_mask_prob'] if train else 0.0, g=g)
        if train:
            k = prefix_k(tv, C['prefix_prob'], C['prefix_kmax'], g=g)
        else:
            k = prefix_k(tv, 0, 0, fixed=fixed_prefix) if fixed_prefix else torch.zeros(Bn, dtype=torch.long, device=ids.device)
        pre = torch.arange(T, device=ids.device)[None] < k[:, None]
        mask = mask & ~pre.unsqueeze(-1)
        mask = RT.restrict_to_valid(mask, tv)
        if fixed_prefix:
            mask = mask & (tv.any(-1).sum(1) > fixed_prefix)[:, None, None]
        inp = apply_bert_masking(ids, mask, self.CB, self.MASK_ID, g=g)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.dev.type == 'cuda'):
            lg = self.model(inp, rb['tpose'], rb['name_embs'], text, rb['dist'], rb['edge'], rb['same_chain'], rb['mask'], token_valid=tv)
        lg = lg.float()
        if mask.sum() == 0:
            return 0.0 * lg.sum(), 0, 0
        return self.crit(lg[mask], ids[mask]), int(mask.sum()), int((lg[mask].argmax(-1) == ids[mask]).sum())

    def resT_loss(self, full, tv, text, rb):
        R = self.R; Bn, T, K, _ = full.shape
        rep = lambda x: x.unsqueeze(0).expand(R - 1, *x.shape).reshape((R - 1) * Bn, *x.shape[1:])    # noqa: E731
        q = torch.arange(1, R, device=full.device).repeat_interleave(Bn)
        fi, tvr = rep(full), rep(tv)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.dev.type == 'cuda'):
            lg = self.model(fi, q, rep(rb['tpose']), rep(rb['name_embs']), rep(text), rep(rb['dist']), rep(rb['edge']), rep(rb['same_chain']),
                            rep(rb['mask']), token_valid=tvr)
        lg = lg.float()
        tgt = fi.gather(-1, q[:, None, None, None].expand(-1, T, K, 1)).squeeze(-1)
        return self.crit(lg[tvr], tgt[tvr]), int(tvr.sum()), int((lg[tvr].argmax(-1) == tgt[tvr]).sum())

    @torch.no_grad()
    def validate(self):
        C = self.C; VA = self.VA; dev = self.dev
        self.model.eval(); g = torch.Generator(device=dev).manual_seed(int(C['val_seed'])); out = {}
        fams = [('mix', None), ('prefix8', 8)] if self.KIND == 'maskT' else [('all_q', None)]
        for name, fp in fams:
            g.manual_seed(int(C['val_seed'])); lsum, n, corr = 0.0, 0, 0
            for a in range(0, VA['n'], int(C['val_batch'])):
                sl = slice(a, min(a + int(C['val_batch']), VA['n'])); rb = self.batch_rig('val', VA['clip'][sl])
                if self.KIND == 'maskT':
                    l, m, c = self.maskT_loss(VA['idx'][sl][..., 0], VA['tv'][sl], VA['text'][sl], rb, g=g, train=False, fixed_prefix=fp)
                else:
                    l, m, c = self.resT_loss(VA['idx'][sl], VA['tv'][sl], VA['text'][sl], rb)
                lsum += float(l) * m; n += m; corr += c
            out[name] = dict(ce=lsum / max(n, 1), acc=corr / max(n, 1), n_tokens=n)
        out['select'] = sum(v['ce'] for v in out.values() if isinstance(v, dict))
        self.model.train()
        return out

    def meta(self):
        return dict(family='rest', root_slot=True, tokenizer_hash=self.th, tokenizer_sha256=self.s1_sha, strategy_hash=self.sh,
                    cache_keys={s: self.caches[s]['meta']['cache_key'] for s in self.caches})

    # ------------------------------------------------------------------------------------------------ one step / loop
    def train_step(self):
        C = self.C; dev = self.dev; TR = self.TR; B = self.B
        ep, pos = divmod(self.step, self.SPE)
        if self.SMALL:
            perm = torch.randint(0, TR['n'], (B,), generator=torch.Generator().manual_seed(int(C['seed']) * 100003 + self.step)).to(dev); pos = 0
        elif self.WW == 'uniform':
            perm = torch.randperm(TR['n'], generator=torch.Generator().manual_seed(int(C['seed']) * 100003 + ep)).to(dev)
        else:
            perm = torch.multinomial(self.W_SAMPLE, self.SPE * B, replacement=True, generator=torch.Generator().manual_seed(int(C['seed']) * 100003 + ep)).to(dev)
        sel = perm[pos * B:(pos + 1) * B]
        rb = name_drop(self.batch_rig('train', TR['clip'][sel]), C['name_dropout'])
        text = TR['text'][sel].clone()
        v = None
        if self.TVAR is not None:
            v = torch.multinomial(self.TV_P.expand(len(sel), -1), 1, generator=self.G_TV)[:, 0]
            text = self.TVAR[TR['clip'][sel], v].clone()
        IDX, TVB = TR['idx'][sel], TR['tv'][sel]
        if self.R26V:
            cl = TR['clip'][sel]; Bn = len(sel)
            short = torch.rand(Bn, device=dev, generator=self.G_VIEW) < self.SHORT_P
            okw = self.CROP_OK[cl].float(); okw[:, 0] = okw[:, 0] + (okw.sum(1) == 0).float()
            st = torch.multinomial(okw, 1, generator=self.G_VIEW)[:, 0]
            do = short & self.CROP_TEXT[cl, v] & self.CROP_OK[cl].any(1) & (self.CROP_N[cl] > self.CROP_T)
            if do.any():
                r = do.nonzero()[:, 0]; tt = st[r][:, None] + torch.arange(self.CROP_T, device=dev)[None]
                assert bool((tt < self.CROP_N[cl[r]][:, None]).all())
                seg_i = TR['idx'][cl[r][:, None], tt]; seg_v = TR['tv'][cl[r][:, None], tt]
                IDX = IDX.clone(); TVB = TVB.clone(); IDX[r] = 0; TVB[r] = False; IDX[r, :self.CROP_T] = seg_i; TVB[r, :self.CROP_T] = seg_v
        if self.R26A:
            rb = self.r26_aug(rb, TR['clip'][sel])
        drop = torch.rand(len(text), device=dev) < C['cond_drop_prob']; text[drop] = 0.0
        if self.KIND == 'maskT':
            loss, _, _ = self.maskT_loss(IDX[..., 0], TVB, text, rb, train=True)
        else:
            loss, _, _ = self.resT_loss(TR['idx'][sel], TR['tv'][sel], text, rb)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if C.get('grad_clip'):
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(C['grad_clip']))
        self.opt.step(); self.sched.step(); self.step += 1
        if self.EMA is not None:
            with torch.no_grad():
                d = min(self.EMA_DECAY, (1.0 + self.step) / (10.0 + self.step))
                ep_ = list(self.EMA.parameters()); mp = [q.detach() for q in self.model.parameters()]
                torch._foreach_mul_(ep_, d); torch._foreach_add_(ep_, mp, alpha=1.0 - d)
                for be, bm in zip(self.EMA.buffers(), self.model.buffers()):
                    be.copy_(bm)
        self.losses.append(float(loss))
        return float(loss)

    def run(self):
        C = self.C; os.makedirs(C['log_dir'], exist_ok=True); t0 = time.time()
        if self.aux_missing_rows:
            print(f'[aux] clips without crop / topology rows (no view for them): {self.aux_missing_rows}', flush=True)
        self.model.train()
        while self.step < self.MAXS:
            self.train_step()
            if self.step % 100 == 0:
                print(f'[train] step {self.step} loss {np.mean(self.losses[-100:]):.4f} lr {self.sched.get_last_lr()[0]:.2e}', flush=True)
            if self.step % int(C['val_every']) == 0 or self.step == self.MAXS:
                v = self.validate(); v['step'] = self.step
                if self.EMA is not None:
                    self.model, self.EMA = self.EMA, self.model
                    try:
                        ve = self.validate()
                    finally:
                        self.model, self.EMA = self.EMA, self.model; self.EMA.eval(); self.model.train()
                    for k, x in ve.items():
                        if isinstance(x, dict):
                            v[f'ema_{k}'] = x
                self.hist.append(v)
                improved = v['select'] < self.best
                if improved:
                    self.best, self.best_step = v['select'], self.step
                print(f"[val] step {self.step} " + ' '.join(f"{k} ce {x['ce']:.4f}" for k, x in v.items() if isinstance(x, dict)) + f" best {self.best:.4f} @ {self.best_step}", flush=True)
                cd = dict(model_state_dict=self.model.state_dict(), step=self.step, global_step=self.step, best=self.best, best_step=self.best_step, history=self.hist,
                          config=self.mcfg, train_config=C, kind=self.KIND, **self.meta(),
                          **(dict(ema_state_dict=self.EMA.state_dict(), ema_decay=self.EMA_DECAY) if self.EMA is not None else {}))
                if improved:
                    atomic_save(cd, f"{C['log_dir']}/best.pth")
                atomic_save(dict(cd, optimizer_state_dict=self.opt.state_dict(), scheduler_state_dict=self.sched.state_dict()), f"{C['log_dir']}/latest.pth")
                if self.step in [int(x) for x in C.get('ckpt_steps', [])]:
                    sd = C.get('snap_dir') or os.path.join(C['log_dir'], 'snaps'); os.makedirs(sd, exist_ok=True)
                    atomic_save(dict(model_state_dict=self.model.state_dict(), config=self.mcfg, train_config=C, step=self.step, global_step=self.step, kind=self.KIND,
                                     weights='online', **self.meta()), f'{sd}/step{self.step}.pth')
                    if self.EMA is not None:
                        atomic_save(dict(model_state_dict=self.EMA.state_dict(), config=self.mcfg, train_config=C, step=self.step, global_step=self.step, kind=self.KIND,
                                         weights='ema', ema_decay=self.EMA_DECAY, **self.meta()), f'{sd}/step{self.step}_ema.pth')
                if self.step >= int(C.get('min_steps', 0)) and self.step - self.best_step >= int(C.get('patience', 10 ** 9)) * int(C['val_every']):
                    print(f'[done] early stop at {self.step}', flush=True); break
        json.dump(dict(kind=self.KIND, steps=self.step, best=self.best, best_step=self.best_step, history=self.hist, train_loss=self.losses,
                       wall_s=round(time.time() - t0, 1)), open(f"{C['log_dir']}/done.json", 'w'), indent=1)
        return self.hist


def train(C, device='cuda', weights_dir=None):
    return Trainer(C, device=device, weights_dir=weights_dir).run()
