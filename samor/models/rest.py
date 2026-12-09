"""Stage 2 Residual Transformer for Part-VQ H3D-263.

Complements PartMaskedMotionTransformer (which predicts level 0) by predicting
residual levels 1..R-1 of the RVQ codebook given all earlier levels + text.

Training:
  - sample random active_q ∈ [1, R) per-sample
  - input: sum of codebook embeddings for levels 0..q-1  (per-(T, K) position)
  - target: level-q indices (B, T, K)
  - loss: CE

Generation:
  - given level-0 indices from MaskT + text
  - iterate q = 1..R-1:
      h_sum = Σ_{k=0..q-1} codebook_emb(indices[..., k])
      logits = self.forward(h_sum, q, text_feat, ...)
      indices[..., q] = sample(logits)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .maskt import (
    SkeletonEncoder, PartQueryInit, GenerationBlock, get_sinusoidal_pe,
)


class PartResidualMotionTransformer(nn.Module):
    """
    Config keys (same as MaskT + one extra):
      latent_dim, codebook_size, num_parts, num_quantizers, max_joints,
      skel_encoder_layers, num_layers, nhead, clip_dim, name_dim,
      use_kinematic_chain, dropout
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        D   = config.get('latent_dim', 512)
        CB  = config.get('codebook_size', 512)
        K   = config.get('num_parts', 8)
        R   = config.get('num_quantizers', 6)

        self.latent_dim     = D
        self.codebook_size  = CB
        self.num_parts      = K
        self.num_quantizers = R
        self.max_joints     = config.get('max_joints', 22)
        num_edge_types = 8 if config.get('use_kinematic_chain', False) else 6
        nhead   = config.get('nhead', 8)
        dropout = config.get('dropout', 0.1)

        # ── Phase 1: Skeleton Encoder (same as MaskT) ─────────────
        skel_layers = config.get('skel_encoder_layers', 4)
        self.skel_encoder = SkeletonEncoder(
            d_model=D, nhead=min(nhead, 4), num_layers=skel_layers,
            dropout=dropout, name_dim=config.get('name_dim', 512),
            num_edge_types=num_edge_types,
            use_chain_bias=config.get('use_kinematic_chain', False),
        )

        # ── Phase 2: Part Query Init ─────────────────────────────
        self.part_init = PartQueryInit(D, K, nhead=min(nhead, 4), dropout=dropout)

        # ── Per-level code embeddings (MoGenTS cumsum form) ──
        # RVQ has SEPARATE codebook per level: C_0, C_1, ..., C_{R-1}. An index k at
        # level q maps to codebook C_q[k] (different from C_{q'}[k]). We need R tables
        # of shape (CB+1, D). Last row CB is a pad/mask slot.
        # Stored as (R, CB+1, D) for efficient cumsum-based history.
        self.code_embs = nn.Parameter(torch.randn(R, CB + 1, D) * 0.02)
        self.pad_id    = CB

        # ── Quant-level indicator ───────────────────────────────
        self.quant_emb = nn.Linear(R, D, bias=False)

        # ── Text projection (same as MaskT, concat-frame style) ──
        clip_dim = config.get('clip_dim', 768)
        self.text_proj = nn.Sequential(
            nn.Linear(clip_dim, D), nn.GELU(), nn.Linear(D, D),
        )

        # ── Generation blocks ───────────────────────────────────
        gen_layers = config.get('num_layers', 10)
        self.blocks = nn.ModuleList([
            GenerationBlock(D, nhead, dropout) for _ in range(gen_layers)
        ])

        # ── Output head (predicts level-q token) ─────────────────
        self.out_norm = nn.LayerNorm(D)
        self.head     = nn.Linear(D, CB)

        self.apply(self._init_weights)

        # ── Root slot (model/root_token_v1.py): K body slots + 1 root slot with its own learned
        # slot embedding; part_init / load_s1_part_queries stay K. Created last (root-off build unchanged).
        self.root_slot = bool(config.get('root_slot', False))
        self.num_body_parts = K
        self.num_tokens = K + (1 if self.root_slot else 0)
        if self.root_slot:
            self.root_slot_emb = nn.Parameter(torch.randn(1, D) * 0.02)
        # ── Optional independent root head, built last: own per-level ROOT code embeddings + output
        # norm/head when the S1 root slot has its own RVQ; explicit root->body cross-attention when root_xattn_layers > 0.
        self.root_codebook = str(config.get('root_codebook', 'shared'))
        self.root_xattn_layers = int(config.get('root_xattn_layers', 0) or 0)
        if self.root_codebook not in ('shared', 'independent'):
            raise ValueError(f'unknown root_codebook {self.root_codebook!r}')
        if (self.root_codebook != 'shared' or self.root_xattn_layers) and not self.root_slot:
            raise ValueError('root_codebook/root_xattn_layers need root_slot=True')
        if self.root_codebook == 'independent':
            self.root_code_embs = nn.Parameter(torch.randn(R, CB + 1, D) * 0.02)
            self.root_out_norm = nn.LayerNorm(D)
            self.root_head = nn.Linear(D, CB)
            self._init_weights(self.root_head)
        if self.root_xattn_layers:
            from .root_token import RootReadout
            self.root_readout = RootReadout(D, nhead, self.root_xattn_layers, dropout)
            self.root_readout.apply(self._init_weights)
            self.root_readout.zero_init_outputs()

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            m.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.LayerNorm):
            m.bias.data.zero_()
            m.weight.data.fill_(1.0)

    def load_s1_part_queries(self, s1_state_dict):
        key = 'part_pool.part_queries'
        if key in s1_state_dict:
            self.part_init.part_queries.data.copy_(s1_state_dict[key])
            print(f"[Stage2-Res] Initialized part_queries from S1 ({key})")

    def _history_sum(self, indices, active_q, table=None):
        """Sum per-level codebook embeddings for levels 0..active_q-1 (MoGenTS cumsum).

        indices  : (B, T, K, R) long
        active_q : (B,)          long — per-sample active quant level in [1, R]
        Returns  : (B, T, K, D)
        """
        B, T, K, R = indices.shape
        device = indices.device
        idx = indices.clamp(0, self.pad_id)                           # (B, T, K, R)

        # Per-level gather: for level q, look up self.code_embs[q][idx[..., q]]
        # Using gather: reshape indices and embed table
        # code_embs: (R, CB+1, D)
        # idx:       (B, T, K, R) — values in [0, CB]
        #
        # Efficient gather: flatten to (R, B*T*K), lookup per-level, reshape back
        idx_r = idx.permute(3, 0, 1, 2).reshape(R, B * T * K)         # (R, BTK)
        emb_per_level = []
        for q in range(R):
            emb_per_level.append((self.code_embs if table is None else table)[q][idx_r[q]])   # (BTK, D)
        all_codes = torch.stack(emb_per_level, dim=0)                 # (R, BTK, D)
        all_codes = all_codes.view(R, B, T, K, -1).permute(1, 2, 3, 0, 4)  # (B, T, K, R, D)

        # Cumulative sum along level dim — cumsum[..., q-1, :] = sum of levels 0..q-1
        cumsum_codes = torch.cumsum(all_codes, dim=3)                 # (B, T, K, R, D)

        # Pick the sum up to active_q-1 for each sample
        gather_q = (active_q - 1).clamp(min=0)[:, None, None, None, None].expand(
            -1, T, K, 1, cumsum_codes.shape[-1])                      # (B, T, K, 1, D)
        history = cumsum_codes.gather(3, gather_q).squeeze(3)         # (B, T, K, D)
        return history

    def forward(self, indices, active_q, tpose, name_embs, text_feat,
                graph_dist, edge_type, same_chain, joint_mask, token_valid=None):
        """
        indices    : (B, T, K, R) — full indices (any levels >= active_q may be anything)
                     with root_slot=True, K = num_parts + 1 (root in slot num_parts)
        active_q   : (B,)         — which level to predict (1..R-1)
        token_valid: optional (B, T) or (B, T, K) bool, True = real frame (padded frames not attended to)
        Returns logits: (B, T, K, CB).
        """
        B, T, K, R = indices.shape
        D = self.latent_dim
        device = indices.device
        if K != getattr(self, 'num_tokens', self.num_parts):
            raise ValueError(f'ResT: {K} token slots, model built for {self.num_tokens} '
                             f'(num_parts={self.num_parts}, root_slot={self.root_slot})')

        graph_dist = torch.clamp(graph_dist, 0, 20)
        edge_type  = torch.clamp(edge_type, 0, 7)

        # ── Skeleton encoding ──
        joint_emb = self.skel_encoder(
            tpose, graph_dist, edge_type, same_chain, joint_mask,
            name_embs=name_embs)                                       # (B, J, D)
        part_emb = self.part_init(joint_emb, joint_mask)               # (B, K, D)
        if self.root_slot:                                             # (B, K+1, D)
            part_emb = torch.cat([part_emb, self.root_slot_emb.unsqueeze(0).expand(B, -1, -1)], dim=1)

        # ── Motion history embedding (sum of levels 0..active_q-1) ──
        if self.root_slot and getattr(self, 'root_codebook', 'shared') == 'independent':
            Kb = self.num_body_parts
            x = torch.cat([self._history_sum(indices[:, :, :Kb], active_q),
                           self._history_sum(indices[:, :, Kb:], active_q, self.root_code_embs)], dim=2)
        else:
            x = self._history_sum(indices, active_q)                   # (B, T, K, D)
        x = x + part_emb.unsqueeze(1)                                  # broadcast over T

        # Add level indicator (one-hot → linear → D)
        q_onehot = F.one_hot(active_q.clamp(0, R - 1), num_classes=R).float()
        q_feat   = self.quant_emb(q_onehot)                            # (B, D)
        x = x + q_feat[:, None, None, :]

        # Temporal PE
        pe = get_sinusoidal_pe(T, D, device)
        x = x + pe.view(1, T, 1, D)

        # Text concat: prepend as extra temporal frame
        text_emb = self.text_proj(text_feat)                           # (B, D)
        text_frame = text_emb.unsqueeze(1).unsqueeze(2).expand(B, 1, K, D)
        x = torch.cat([text_frame, x], dim=1)                          # (B, T+1, K, D)

        frame_pad = None
        if token_valid is not None:                                    # text frame (index 0) is always real
            fv = token_valid if token_valid.dim() == 2 else token_valid.any(-1)
            frame_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=device),
                                   ~fv.to(device=device, dtype=torch.bool)], 1)
        for blk in self.blocks:
            x = blk(x) if frame_pad is None else blk(x, frame_pad)

        x = x[:, 1:]                                                   # drop text frame
        if self.root_slot and (getattr(self, 'root_codebook', 'shared') == 'independent'
                               or getattr(self, 'root_xattn_layers', 0)):
            Kb = self.num_body_parts
            xb, xr = x[:, :, :Kb], x[:, :, Kb]
            if self.root_xattn_layers:
                xr = self.root_readout(xr, xb, None if frame_pad is None else frame_pad[:, 1:])
            lr = self.root_head(self.root_out_norm(xr)) if self.root_codebook == 'independent' else self.head(self.out_norm(xr))
            return torch.cat([self.head(self.out_norm(xb)), lr.unsqueeze(2)], dim=2)
        x = self.out_norm(x)
        logits = self.head(x)                                          # (B, T, K, CB)
        return logits

    @torch.no_grad()
    def generate(self, level0_indices, tpose, name_embs, text_feat,
                 graph_dist, edge_type, same_chain, joint_mask,
                 temperature=1.0, cfg_scale=1.0, topk_filter_thres=0.9):
        """
        level0_indices: (B, T, K) int  — from MaskT
        Returns: (B, T, K, R) int — full RVQ indices
        """
        B, T, K = level0_indices.shape
        device = level0_indices.device
        R = self.num_quantizers

        all_indices = torch.zeros(B, T, K, R, dtype=torch.long, device=device)
        all_indices[..., 0] = level0_indices

        for q in range(1, R):
            active_q = torch.full((B,), q, dtype=torch.long, device=device)
            if cfg_scale > 1.0:
                logits_c = self.forward(all_indices, active_q, tpose, name_embs,
                                        text_feat, graph_dist, edge_type, same_chain,
                                        joint_mask)
                null_text = torch.zeros_like(text_feat)
                logits_u = self.forward(all_indices, active_q, tpose, name_embs,
                                        null_text, graph_dist, edge_type, same_chain,
                                        joint_mask)
                logits = logits_u + cfg_scale * (logits_c - logits_u)
            else:
                logits = self.forward(all_indices, active_q, tpose, name_embs,
                                      text_feat, graph_dist, edge_type, same_chain,
                                      joint_mask)

            # Top-k filter (MoGenTS trick)
            if 0 < topk_filter_thres < 1:
                import math as _m
                k_top = max(1, int(_m.ceil((1 - topk_filter_thres) * logits.shape[-1])))
                val, ind = logits.topk(k_top, dim=-1)
                logits_f = torch.full_like(logits, float('-inf'))
                logits_f.scatter_(-1, ind, val)
                logits = logits_f
            probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
            pred  = torch.multinomial(probs.reshape(-1, self.codebook_size), 1)
            pred  = pred.view(B, T, K)
            all_indices[..., q] = pred

        return all_indices
