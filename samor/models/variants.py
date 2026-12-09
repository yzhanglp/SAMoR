"""Builders for the released S2 networks.

The released checkpoints need two parameter-free behaviours that a plain ``load_state_dict`` does NOT capture:

* ``r19_tok_scale`` (rest MaskT NEW, first-frame MaskT EXPO): the outputs of the token embedding tables
  (``motion_token_emb`` and, with an independent root vocabulary, ``root_token_emb``; MASK token included) are multiplied
  by a constant (``'sqrt'`` = sqrt(latent_dim) = 22.627...) through forward hooks. Building the base class and loading the
  weights strictly succeeds but computes a different function, so the hook is part of the model definition here.
* ``r19_tied_head`` (rest ResT B1, updated first-frame ResT): level-q logits are ``out_norm(h) . code_embs[q][:CB]^T + b_q``
  (tied to the per-level code embeddings); the active level is captured by a forward pre-hook.

Other experimental options found in research checkpoints (``r15_*``, ``r18_*``, ``r20_*``, text FiLM, root read-out) are rejected, because no
released checkpoint uses it.
"""
import math

import torch
import torch.nn as nn

from .maskt import PartMaskedMotionTransformer
from .rest import PartResidualMotionTransformer
from ..errors import UnsupportedConfigError

R19_KEYS = ('r19_tok_scale', 'r19_tied_head')


def _reject_research_keys(cfg, kind):
    bad = sorted(k for k, v in cfg.items() if v and (k.startswith(('r15_', 'r18_', 'r20_')) or k in ('text_part_film',)))
    if int(cfg.get('root_xattn_layers', 0) or 0):
        bad.append('root_xattn_layers')
    if kind == 'maskT' and cfg.get('r19_tied_head'):
        bad.append('r19_tied_head (ResT-only option on a MaskT config)')
    if kind == 'resT' and cfg.get('r19_tok_scale'):
        bad.append('r19_tok_scale (MaskT-only option on a ResT config)')
    if bad:
        raise UnsupportedConfigError(f'{kind} config uses options that are not part of the release: {bad}')


def build_maskT(cfg):
    """PartMaskedMotionTransformer with the configured token-embedding scale."""
    _reject_research_keys(cfg, 'maskT')
    m = PartMaskedMotionTransformer({k: v for k, v in cfg.items() if k not in R19_KEYS})
    s = cfg.get('r19_tok_scale')
    m._samor_tok_scale = None
    if s:
        f = math.sqrt(m.latent_dim) if s == 'sqrt' else float(s)
        m._samor_tok_scale = f
        m._r19_tok_scale = f                        # same attribute name as the research builder (introspection only)
        hook = lambda mod, inp, out: out * f       # noqa: E731
        m.motion_token_emb.register_forward_hook(hook)
        if hasattr(m, 'root_token_emb'):
            m.root_token_emb.register_forward_hook(hook)
    return m


class TiedHead(nn.Module):
    """Per-level tied logits (copied from the research builder, unchanged)."""

    def __init__(self, owner, table, R, CB):
        super().__init__()
        self._owner = [owner]; self.table = table; self.bias = nn.Parameter(torch.zeros(R, CB)); self.CB = CB

    def forward(self, h):
        m = self._owner[0]; q = m._r19_q                                   # (B,) active level
        W = getattr(m, self.table)[:, :self.CB]                            # (R, CB, D)
        Wq = W[q]                                                          # (B, CB, D)
        shp = h.shape; hb = h.reshape(shp[0], -1, shp[-1])
        lg = torch.einsum('bnd,bcd->bnc', hb, Wq) + self.bias[q].unsqueeze(1)
        return lg.reshape(*shp[:-1], self.CB)


def build_resT(cfg):
    """PartResidualMotionTransformer with the configured tied output head."""
    _reject_research_keys(cfg, 'resT')
    m = PartResidualMotionTransformer({k: v for k, v in cfg.items() if k not in R19_KEYS})
    m._samor_tied_head = bool(cfg.get('r19_tied_head'))
    if cfg.get('r19_tied_head'):
        R, CB = m.num_quantizers, m.codebook_size
        m.head = TiedHead(m, 'code_embs', R, CB)
        if hasattr(m, 'root_head'):
            m.root_head = TiedHead(m, 'root_code_embs', R, CB)
        m._r19_q = None

        def _pre(mod, args, kwargs):
            q = args[1] if len(args) > 1 else kwargs['active_q']
            mod._r19_q = q.clamp(0, R - 1)
        m.register_forward_pre_hook(_pre, with_kwargs=True)
    return m
