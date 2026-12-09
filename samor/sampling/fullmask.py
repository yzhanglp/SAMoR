"""Current full-MASK sampler (rest family and the updated first-frame generator).

Level 0: MaskGIT from an all-MASK grid (N = ceil(frames / 4) tokens x K slots), ``num_steps`` steps, confidence order (the
sampled token's probability, no choice noise), linear commit schedule, top-k filtering (``topk=0.9`` keeps the top
ceil(0.1 * 512) = 52 logits), temperature 1, classifier-free guidance with the null condition = text zeroed, skeleton kept.
Residual levels 1..R-1: ResT per 16-token chunk with its own generator seeded 0, top-k keep ceil(0.1 * CB), temperature 1.

"""
import math

import numpy as np
import torch

from .. import longseq_v1 as LS


def topk_filter(logits, thres):
    if not 0 < thres < 1:
        return logits
    k = max(1, int(math.ceil((1 - thres) * logits.shape[-1])))
    val, ind = logits.topk(k, dim=-1)
    out = torch.full_like(logits, float('-inf')); out.scatter_(-1, ind, val)
    return out


def n_target(U, step, num_steps, schedule):
    r = (step + 1) / num_steps
    if schedule == 'cosine':
        return int(math.ceil(U * (1.0 - math.cos(r * math.pi * 0.5))))
    if schedule == 'linear':
        return int(math.ceil(U * r))
    raise ValueError(schedule)


@torch.no_grad()
def sample_window(maskT, resT, rig, text, g, init_ids, init_full, num_steps=10, topk=0.9, temperature=1.0, cfg_scale=1.0,
                  order='confidence', schedule='cosine', choice_temp=0.0, res_temperature=None, res_mode='sample'):
    B, T, K = init_ids.shape; CB = maskT.codebook_size; MASK = maskT.mask_token_id
    a = (rig['tpose'], rig['name_embs'], text, rig['dist'], rig['edge'], rig['same_chain'], rig['mask'])
    a0 = (rig['tpose'], rig['name_embs'], torch.zeros_like(text), rig['dist'], rig['edge'], rig['same_chain'], rig['mask'])

    def _mt(x):
        c = maskT(x, *a)
        if cfg_scale == 1.0:
            return c
        u = maskT(x, *a0)
        return u + cfg_scale * (c - u)
    ids = init_ids.clone(); unknown0 = ids == MASK; U = int(unknown0.reshape(B, -1).sum(1).min())
    for step in range(num_steps):
        lg = topk_filter(_mt(ids), topk)
        probs = torch.softmax(lg / max(temperature, 1e-6), -1)
        pred = torch.multinomial(probs.reshape(-1, CB), 1, generator=g).reshape(B, T, K)
        conf = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
        if order == 'gumbel':
            u = torch.rand(conf.shape, device=conf.device, generator=g).clamp(1e-20, 1.0)
            conf = torch.log(conf.clamp_min(1e-30)) + choice_temp * (1.0 - (step + 1) / num_steps) * (-torch.log(-torch.log(u)))
        elif order == 'random':
            conf = torch.rand(conf.shape, device=conf.device, generator=g)
        elif order not in ('confidence', 'fx'):
            raise ValueError(order)
        still = ids == MASK
        conf = conf.masked_fill(~still, float('-inf'))
        if order == 'fx':
            rk = conf.argsort(-1, descending=True).argsort(-1).float()
            conf = torch.where(still, conf - rk, conf)
        nt = n_target(U, step, num_steps, schedule)
        done_new = int((unknown0 & ~still).reshape(B, -1).sum(1).min())
        n_un = max(0, nt - done_new)
        if n_un > 0:
            _, top = conf.reshape(B, -1).topk(min(n_un, int(still.reshape(B, -1).sum(1).min())), -1)
            f = ids.reshape(B, -1).clone(); f.scatter_(1, top, pred.reshape(B, -1).gather(1, top)); ids = f.reshape(B, T, K)
    still = ids == MASK
    if still.any():
        probs = torch.softmax(topk_filter(_mt(ids), topk) / max(temperature, 1e-6), -1)
        pred = torch.multinomial(probs.reshape(-1, CB), 1, generator=g).reshape(B, T, K)
        ids = torch.where(still, pred, ids)
    R = resT.num_quantizers; rt = temperature if res_temperature is None else res_temperature
    full = init_full.clone(); full[..., 0] = ids
    for q in range(1, R):
        if res_mode == 'none':
            full[..., q] = torch.where(unknown0, torch.full_like(full[..., q], -1), full[..., q]); continue
        lg = topk_filter(resT(full.clamp(min=0), torch.full((B,), q, dtype=torch.long, device=full.device), *a), topk)
        if res_mode == 'argmax':
            smp = lg.argmax(-1)
        else:
            probs = torch.softmax(lg / max(rt, 1e-6), -1)
            smp = torch.multinomial(probs.reshape(-1, resT.codebook_size), 1, generator=g).reshape(B, T, K)
        full[..., q] = torch.where(unknown0, smp, full[..., q])
    return full


def _window_kw(s):
    return dict(num_steps=int(s['num_steps']), topk=float(s['topk']), temperature=float(s['temperature']), cfg_scale=float(s['cfg_scale']),
                order=s['order'], schedule=s['schedule'])


@torch.no_grad()
def single_l0(maskT, resT, rig, text, seed, n_frames, sampler, device):
    """One full-MASK window over all N tokens -> level-0 ids (N, K)."""
    N = LS.n_tokens(n_frames); K = maskT.num_tokens; MASK = maskT.mask_token_id
    g = torch.Generator(device=device).manual_seed(int(seed))
    full = sample_window(maskT, resT, rig, text, g, torch.full((1, N, K), MASK, dtype=torch.long, device=device),
                         torch.zeros(1, N, K, resT.num_quantizers, dtype=torch.long, device=device), res_mode='none', **_window_kw(sampler))
    return full[0][..., 0]


@torch.no_grad()
def continue_l0(maskT, resT, rig, text, seed, n_frames, sampler, device):
    """16-token windows at hop ``continue_hop``; each window keeps the tokens (all levels) of earlier windows and samples the
    rest (level 0 by MaskGIT, residuals by ResT inside the window, consuming the same generator). Returns level-0 ids (N, K)."""
    g = torch.Generator(device=device).manual_seed(int(seed))
    N = LS.n_tokens(n_frames); K = maskT.num_tokens; R = resT.num_quantizers; MASK = maskT.mask_token_id; B = 1
    kw = _window_kw(sampler)
    if N <= LS.W_TOK:
        full = sample_window(maskT, resT, rig, text, g, torch.full((B, N, K), MASK, dtype=torch.long, device=device),
                             torch.zeros(B, N, K, R, dtype=torch.long, device=device), **kw)
        return full[0][..., 0]
    full = torch.zeros(B, N, K, R, dtype=torch.long, device=device)
    done = 0
    for s in LS.window_starts_tok(N, int(sampler.get('continue_hop', 8))):
        e = s + LS.W_TOK; kn = max(0, done - s)
        ids = torch.full((B, LS.W_TOK, K), MASK, dtype=torch.long, device=device)
        ids[:, :kn] = full[:, s:s + kn, :, 0]
        init = torch.zeros(B, LS.W_TOK, K, R, dtype=torch.long, device=device); init[:, :kn] = full[:, s:s + kn]
        w = sample_window(maskT, resT, rig, text, g, ids, init, **kw)
        full[:, s + kn:e] = w[:, kn:]; done = e
    return full[0][..., 0]


@torch.no_grad()
def residual_chunks(resT, L0, rig, text, residual, device):
    """Levels 1..R-1 for level-0 ids L0 (N, K): per 16-token chunk, own generator seeded ``residual['seed']``."""
    N, K = L0.shape; R = resT.num_quantizers; CB = resT.codebook_size; C = int(residual.get('chunk_tokens', 16))
    full = torch.zeros(N, K, R, dtype=torch.long, device=device); full[..., 0] = L0
    g = torch.Generator(device=device).manual_seed(int(residual.get('seed', 0)))
    keep = max(1, int(np.ceil(0.1 * CB)))
    temp = float(residual.get('temperature', 1.0))
    if float(residual.get('cfg_scale', 1.0)) != 1.0:
        raise ValueError('residual CFG is not part of the released full-mask recipe')
    for s in range(0, N, C):
        f = full[s:s + C].unsqueeze(0).clone()
        for q in range(1, R):
            lg = resT(f, torch.full((1,), q, dtype=torch.long, device=device), rig['tpose'], rig['name_embs'], text, rig['dist'], rig['edge'],
                      rig['same_chain'], rig['mask']).float()
            v, ix = lg.topk(keep, -1); lf = torch.full_like(lg, float('-inf')).scatter(-1, ix, v)
            if temp != 1.0:
                lf = lf / max(temp, 1e-6)
            f[..., q] = torch.multinomial(torch.softmax(lf, -1).reshape(-1, CB), 1, generator=g).reshape(f.shape[:3])
        full[s:s + C] = f[0]
    return full
