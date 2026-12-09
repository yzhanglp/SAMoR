"""
model/stage2_part_model.py — Stage 2 MaskGIT for Part VQ-VAE tokens.

Architecture (v2 — simplified):
  Phase 1: Skeleton Encoder (J-level, Graph Transformer)
    tpose(B,J,3) + name_embs(B,J,512) → SpatialGraphBlock × N_skel → joint_emb(B,J,D)

  Phase 2: Part Initialization (J→K, Cross-Attention)
    part_queries(K,D) cross-attend to joint_emb → part_emb(B,K,D)
    (part_queries initialized from S1 PartPoolingAttention)

  Phase 3: Motion Generation (K-level, MaskGIT)
    x = motion_token_emb(indices) + part_emb + temporal_PE
    x = concat([text_frame, x], dim=1)   → (B, T+1, K, D)
    GenerationBlock × N_gen: part self-attn + temporal attn + FFN
    head(x[:,1:]) → logits (B, T, K, codebook_size)

Forward:
    stage2(motion_indices_l0, tpose, name_embs, text_feat,
           graph_dist, edge_type, same_chain, joint_mask)
    → logits (B, T, K, codebook_size)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stage1 import ChainAwareGraphMHAttention


# ═══════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════

def get_sinusoidal_pe(T: int, d_model: int, device) -> torch.Tensor:
    """Returns (T, d_model) sinusoidal positional encoding."""
    assert d_model % 2 == 0
    half = d_model // 2
    div  = torch.exp(torch.arange(half, device=device).float() * -(math.log(10000.0) / half))
    pos  = torch.arange(T, device=device).float().unsqueeze(1)
    pe   = torch.zeros(T, d_model, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


# ═══════════════════════════════════════════════════
# Phase 1: Skeleton Encoder (J-level, Graph Transformer)
# ═══════════════════════════════════════════════════

class _SpatialGraphBlock(nn.Module):
    """Spatial-only graph transformer block (no temporal dim)."""

    def __init__(self, d_model, nhead, dropout=0.1,
                 num_edge_types=8, use_chain_bias=True):
        super().__init__()
        self.spatial_attn = ChainAwareGraphMHAttention(
            d_model, nhead, dropout,
            num_edge_types=num_edge_types,
            use_chain_bias=use_chain_bias,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, graph_dist, edge_type, same_chain, joint_mask=None):
        """x: (B, J, D)"""
        sp = self.spatial_attn(x, graph_dist, edge_type, same_chain, joint_mask)
        x = self.norm1(x + sp)
        x = self.norm2(x + self.ff(x))
        if joint_mask is not None:
            x = x.masked_fill(joint_mask.unsqueeze(-1), 0.0)
        return x


class SkeletonEncoder(nn.Module):
    """
    Lightweight skeleton encoder using graph transformer.
    Input:  tpose (B,J,3) + name_embs (B,J,512) + graph structure
    Output: joint_emb (B,J,D)
    """

    def __init__(self, d_model=512, nhead=4, num_layers=4, dropout=0.1,
                 name_dim=512, num_edge_types=8, use_chain_bias=True):
        super().__init__()
        self.tpose_proj = nn.Sequential(
            nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.name_proj = nn.Sequential(
            nn.Linear(name_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([
            _SpatialGraphBlock(d_model, nhead, dropout,
                               num_edge_types=num_edge_types,
                               use_chain_bias=use_chain_bias)
            for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, tpose, graph_dist, edge_type, same_chain, joint_mask,
                name_embs=None):
        """
        Returns: joint_emb (B, J, D)
        """
        x = self.tpose_proj(tpose)
        if name_embs is not None:
            x = x + self.name_proj(name_embs)
        for blk in self.blocks:
            x = blk(x, graph_dist, edge_type, same_chain, joint_mask)
        return self.out_norm(x)


# ═══════════════════════════════════════════════════
# Phase 2: Part Query Initialization (J→K)
# ═══════════════════════════════════════════════════

class PartQueryInit(nn.Module):
    """
    K part queries cross-attend to J joint embeddings.
    part_queries can be initialized from S1's PartPoolingAttention.part_queries.
    Caches attention weights (B, K, J) to _last_attn when compute_attn_sup=True.
    """

    def __init__(self, d_model, num_parts, nhead=4, dropout=0.1):
        super().__init__()
        self.num_parts = num_parts
        self.part_queries = nn.Parameter(torch.randn(num_parts, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.compute_attn_sup = False   # set by parent model
        self._last_attn = None

    def forward(self, joint_emb, joint_mask=None):
        """
        joint_emb:  (B, J, D)
        joint_mask: (B, J) bool, True=padded
        Returns:    (B, K, D)
        """
        B = joint_emb.shape[0]
        Q = self.part_queries.unsqueeze(0).expand(B, -1, -1)
        # need_weights=True returns (B, K, J) attention matrix
        out, attn_w = self.cross_attn(
            Q, joint_emb, joint_emb,
            key_padding_mask=joint_mask,
            need_weights=self.compute_attn_sup,
            average_attn_weights=True)
        if self.compute_attn_sup:
            # attn_w: (B, K, J) averaged over heads — keep grad for loss
            self._last_attn = attn_w
        else:
            self._last_attn = None
        return self.norm(Q + out)


# ═══════════════════════════════════════════════════
# Phase 3: Generation Block (simple)
# ═══════════════════════════════════════════════════

class GenerationBlock(nn.Module):
    """
    Part self-attn + Temporal attn + FFN.
    No AdaLN, no skeleton cross-attn.
    """

    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.part_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)

        self.temp_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, frame_pad=None):
        """x: (B, T, K, D); frame_pad: optional (B, T) bool, True = padded frame (never attended to)."""
        B, T, K, D = x.shape

        # Part self-attention
        x_bt = x.reshape(B * T, K, D)
        xn = self.norm1(x_bt)
        out, _ = self.part_attn(xn, xn, xn)
        x = (x_bt + out).reshape(B, T, K, D)

        # Temporal attention
        x_bk = x.permute(0, 2, 1, 3).reshape(B * K, T, D)
        xn = self.norm2(x_bk)
        if frame_pad is None:
            out, _ = self.temp_attn(xn, xn, xn)
        else:
            kpm = frame_pad.unsqueeze(1).expand(B, K, T).reshape(B * K, T)
            out, _ = self.temp_attn(xn, xn, xn, key_padding_mask=kpm)
        x = (x_bk + out).reshape(B, K, T, D).permute(0, 2, 1, 3)

        # FFN
        xn = self.norm3(x)
        x = x + self.ff(xn)

        return x


# ═══════════════════════════════════════════════════
# Main Model
# ═══════════════════════════════════════════════════

class PartMaskedMotionTransformer(nn.Module):
    """
    Stage 2 MaskGIT for Part VQ-VAE (v2 — simplified).

    Config keys:
        latent_dim          int   D (default 512)
        codebook_size       int   CB (default 128)
        num_parts           int   K (default 8)
        num_quantizers      int   R (default 1)
        max_joints          int   J padded
        skel_encoder_layers int   graph transformer depth (default 4)
        num_layers          int   generation transformer depth (default 10)
        nhead               int   attention heads (default 8)
        clip_dim            int   CLIP embedding dim (default 768)
        name_dim            int   CLIP joint name dim (default 512)
        use_kinematic_chain bool
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        D   = config.get('latent_dim', 512)
        CB  = config.get('codebook_size', 128)
        K   = config.get('num_parts', 8)
        R   = config.get('num_quantizers', 1)

        self.latent_dim      = D
        self.codebook_size   = CB
        self.mask_token_id   = CB        # mask token = CB
        self.num_parts       = K
        self.num_quantizers  = R
        self.max_joints      = config.get('max_joints', 72)
        # Attention supervision: supervise PartQueryInit's cross-attn vs part_labels
        self.compute_attn_sup = config.get('weights', {}).get('attn_sup', 0.0) > 0
        # Design B.2: per-part FiLM text injection.
        #   part_key_source ∈ {'clip', 'learned'}:
        #     'clip'    — key = precomputed CLIP part-name embeddings (H3D / humanoid)
        #     'learned' — key = S1-initialised part_queries (topology-agnostic,
        #                 works on any K / any skeleton; preferred for unified data)
        self.text_part_film   = bool(config.get('text_part_film', False))
        self.part_key_source  = str(config.get('part_key_source', 'clip'))
        assert self.part_key_source in ('clip', 'learned'), \
            f'part_key_source must be clip|learned, got {self.part_key_source}'
        num_edge_types = 8 if config.get('use_kinematic_chain', False) else 6

        nhead   = config.get('nhead', 8)
        dropout = config.get('dropout', 0.1)

        # ── Phase 1: Skeleton Encoder ─────────────────────────
        skel_layers = config.get('skel_encoder_layers', 4)
        self.skel_encoder = SkeletonEncoder(
            d_model=D, nhead=min(nhead, 4), num_layers=skel_layers,
            dropout=dropout, name_dim=config.get('name_dim', 512),
            num_edge_types=num_edge_types,
            use_chain_bias=config.get('use_kinematic_chain', False),
        )

        # ── Phase 2: Part Query Init ─────────────────────────
        self.part_init = PartQueryInit(D, K, nhead=min(nhead, 4), dropout=dropout)
        self.part_init.compute_attn_sup = self.compute_attn_sup

        # ── Motion token embedding ────────────────────────────
        self.motion_token_emb = nn.Embedding(CB + 1, D)   # +1 for mask token

        # ── Text projection (concat as temporal frame; only when FiLM is OFF
        # to avoid DDP unused-param errors when this module is bypassed) ────────
        clip_dim = config.get('clip_dim', 768)
        if not self.text_part_film:
            self.text_proj = nn.Sequential(
                nn.Linear(clip_dim, D), nn.GELU(), nn.Linear(D, D),
            )

        # ── Design B.2: per-part text-FiLM (replaces text_frame concat when on) ──
        if self.text_part_film:
            # Shared components (both key sources)
            # Text projection used for FiLM (bias=False so text_feat=0 → zero injection,
            # which preserves CFG drop semantics)
            self.text_proj_film = nn.Linear(clip_dim, D, bias=False)
            # FiLM head: each part_key → a D-dim multiplicative gate. Scale-only (no shift),
            # so text_feat=0 → text_d=0 → injection=0 with no need for explicit gating.
            self.part_film = nn.Linear(D, D)

            if self.part_key_source == 'clip':
                part_name_embs_path = config['part_name_embs_path']   # no default path in the release


                import numpy as _np
                _pn = _np.load(part_name_embs_path)
                _embs = torch.from_numpy(_pn['embs']).float()  # (K, 512)
                assert _embs.shape[0] == K, \
                    f'part_name_embs K={_embs.shape[0]} != model K={K}'
                self.register_buffer('part_name_embs', _embs)
                self.part_name_dim = _embs.shape[1]
                self.part_keys_proj = nn.Linear(self.part_name_dim, D)
                print(f'[Stage2] text_part_film=ON [clip]: K={K} part-name embs loaded from {part_name_embs_path}')
            else:  # 'learned'
                # No extra params: FiLM keys read directly from self.part_init.part_queries at forward time.
                # Detached so FiLM gradient does not perturb the attention-supervised part_queries.
                print(f'[Stage2] text_part_film=ON [learned]: K={K} FiLM keys read from part_init.part_queries (topology-agnostic)')

            # Remember whether to use identity init for part_film; applied AFTER
            # self.apply(_init_weights) so the default random init is overridden.
            self._film_part_identity_init = (
                config.get('film_part_init', 'default') == 'identity')

        # ── Phase 3: Generation Blocks ────────────────────────
        gen_layers = config.get('num_layers', 10)
        self.blocks = nn.ModuleList([
            GenerationBlock(D, nhead, dropout)
            for _ in range(gen_layers)
        ])

        # ── Output head ───────────────────────────────────────
        self.out_norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, CB)

        self.apply(self._init_weights)

        # Identity-init for part_film (Linear D→D), applied AFTER default init so it
        # sticks. Makes FiLM gate start as gate[k] = part_keys[k] itself — skips the
        # cold-start where random Linear scrambles the (already-meaningful) part_keys.
        if self.text_part_film and getattr(self, '_film_part_identity_init', False):
            with torch.no_grad():
                nn.init.eye_(self.part_film.weight)
                nn.init.zeros_(self.part_film.bias)
            print(f'[Stage2] part_film initialized as identity (W=I, b=0)')

        # ── Root slot (model/root_token_v1.py) ─────────────────────
        # With an S1 root token the sequence has K body slots + 1 root slot (slot K). The root gets its OWN
        # learned slot/type embedding; part_init and load_s1_part_queries stay K (the root is not a part).
        # Created last, so a root-off model is built with exactly the old parameters and RNG sequence.
        self.root_slot = bool(config.get('root_slot', False))
        self.num_body_parts = K
        self.num_tokens = K + (1 if self.root_slot else 0)
        if self.root_slot:
            self.root_slot_emb = nn.Parameter(torch.randn(1, D) * 0.02)

        # ── Independent root vocabulary. Opt-in; built after everything else (old configs unchanged). ──
        # root_codebook 'independent': the root slot indexes the S1 ROOT codebooks -> own token embedding, own output
        #   norm + head. root_xattn_layers > 0: the root output additionally reads all body slots through explicit
        #   cross-attention (RootReadout). Without either, the root slot shares embedding/head with the body and reads
        #   the body only through the shared per-frame slot self-attention of every GenerationBlock.
        self.root_codebook = str(config.get('root_codebook', 'shared'))
        self.root_xattn_layers = int(config.get('root_xattn_layers', 0) or 0)
        if self.root_codebook not in ('shared', 'independent'):
            raise ValueError(f'unknown root_codebook {self.root_codebook!r}')
        if (self.root_codebook != 'shared' or self.root_xattn_layers) and not self.root_slot:
            raise ValueError('root_codebook/root_xattn_layers need root_slot=True')
        if self.text_part_film and (self.root_codebook != 'shared' or self.root_xattn_layers):
            raise ValueError('round-9 root options are not wired for text_part_film')
        if self.root_codebook == 'independent':
            self.root_token_emb = nn.Embedding(CB + 1, D)                # +1: mask token (id CB, as for the body)
            self.root_out_norm = nn.LayerNorm(D)
            self.root_head = nn.Linear(D, CB)
            for _m in (self.root_token_emb, self.root_out_norm, self.root_head):
                self._init_weights(_m)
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
        """Initialize part_queries from Stage 1 PartPoolingAttention."""
        key = 'part_pool.part_queries'
        if key in s1_state_dict:
            self.part_init.part_queries.data.copy_(s1_state_dict[key])
            print(f"[Stage2] Initialized part_queries from S1 ({key})")
        else:
            print(f"[Stage2] Warning: '{key}' not found in S1 state dict")

    def forward(self, motion_indices_l0, tpose, name_embs, text_feat,
                graph_dist, edge_type, same_chain, joint_mask,
                skel_drop_mask=None, part_labels=None,
                return_attn_sup=False, token_valid=None):
        """
        token_valid       : optional (B, T) or (B, T, K) bool, True = real token frame; padded frames are
                            excluded from temporal attention (losses must use the same mask).
        With root_slot=True, K = num_parts + 1 (root in slot num_parts).
        motion_indices_l0 : (B, T, K) int   — level-0 tokens (masked for training)
        tpose             : (B, J, 3)
        name_embs         : (B, J, 512)     — CLIP joint name embeddings
        text_feat         : (B, clip_dim)   — CLIP caption embedding
        graph_dist        : (B, J, J) int
        edge_type         : (B, J, J) int
        same_chain        : (B, J, J) int
        joint_mask        : (B, J) bool, True = padded
        skel_drop_mask    : (B,) bool or None — if True, zero out skeleton signal for that sample
        part_labels       : (B, J) int or None — body-part labels for attn_sup
        return_attn_sup   : if True, also return attn_sup_loss (scalar tensor)

        Returns: logits (B, T, K, codebook_size), [optional] attn_sup_loss
        """
        B, T, K = motion_indices_l0.shape
        D = self.latent_dim
        device = motion_indices_l0.device
        if K != getattr(self, 'num_tokens', self.num_parts):
            raise ValueError(f'MaskT: {K} token slots, model built for {self.num_tokens} '
                             f'(num_parts={self.num_parts}, root_slot={self.root_slot})')
        Kb = self.num_parts                                  # body part slots (part_init / attn_sup)

        graph_dist = torch.clamp(graph_dist, 0, 20)
        edge_type  = torch.clamp(edge_type, 0, 7)

        # ── Phase 1: Skeleton Encoding ────────────────────────
        joint_emb = self.skel_encoder(
            tpose, graph_dist, edge_type, same_chain, joint_mask,
            name_embs=name_embs)                            # (B, J, D)

        # ── Phase 2: Part Initialization ──────────────────────
        part_emb = self.part_init(joint_emb, joint_mask)    # (B, K, D)

        # ── Attention supervision loss (uses PartQueryInit cross-attn weights) ──
        # ALWAYS compute (even if target is all-zero) to keep DDP reduce graph
        # consistent across ranks. Previous conditional `if known.any()` caused
        # NCCL timeouts when one rank's batch had no known part_labels (quadruped
        # with unrecognized joint names) — backward graph diverged.
        if self.compute_attn_sup and part_labels is not None and self.part_init._last_attn is not None:
            attn_w = self.part_init._last_attn   # (B, Kb, J)
            J_max = part_labels.shape[1]
            target = torch.zeros(B, Kb, J_max, device=device)
            for k_idx in range(Kb):
                target[:, k_idx, :] = (part_labels == k_idx).float()
            target = target / (target.sum(dim=-1, keepdim=True) + 1e-8)  # all-zero → stays zero
            # -target * log(attn); target=0 for unknown joints contributes 0 loss
            log_attn = torch.log(attn_w[:, :, :J_max] + 1e-8)
            ce = -(target * log_attn).sum(dim=-1)  # (B, K)
            attn_sup_loss = ce.mean()  # always differentiable tensor
        else:
            attn_sup_loss = torch.tensor(0.0, device=device)

        # Skeleton dropout: zero out part_emb for selected samples
        if skel_drop_mask is not None:
            keep = (~skel_drop_mask).float().view(B, 1, 1)
            part_emb = part_emb * keep

        # Root slot: its own learned embedding (not skeleton-derived, so skeleton dropout leaves it)
        if self.root_slot:
            part_emb = torch.cat([part_emb, self.root_slot_emb.unsqueeze(0).expand(B, -1, -1)], dim=1)  # (B,Kb+1,D)

        # ── Design B.2: per-part FiLM text injection (before temporal assembly) ──
        if self.text_part_film:
            if self.part_key_source == 'clip':
                part_keys_d = self.part_keys_proj(self.part_name_embs)         # (K, D)
            else:  # 'learned' — use S1-initialised, attn-supervised part_queries
                part_keys_d = self.part_init.part_queries.detach()             # (K, D)
            if self.root_slot:                                                 # root FiLM key = its slot embedding
                part_keys_d = torch.cat([part_keys_d, self.root_slot_emb.detach()], dim=0)
            gate_per_part = self.part_film(part_keys_d)                        # (K, D), per-part scale
            text_d = self.text_proj_film(text_feat)                            # (B, D); 0 in → 0 out (bias=False)
            text_per_part = gate_per_part.unsqueeze(0) * text_d.unsqueeze(1)   # (B, K, D)
            part_emb = part_emb + text_per_part

        # ── Phase 3: Token Assembly ───────────────────────────
        if self.root_slot and getattr(self, 'root_codebook', 'shared') == 'independent':
            x = torch.cat([self.motion_token_emb(motion_indices_l0[:, :, :Kb]),
                           self.root_token_emb(motion_indices_l0[:, :, Kb:])], dim=2)   # root vocab = S1 root RVQ
        else:
            x = self.motion_token_emb(motion_indices_l0)    # (B, T, K, D)
        x = x + part_emb.unsqueeze(1)                       # broadcast over T

        # Temporal PE
        time_pe = get_sinusoidal_pe(T, D, device)
        x = x + time_pe.view(1, T, 1, D)

        # Text concat: prepend as extra temporal frame
        # When text_part_film is ON, also DROP this redundant text frame (cleaner ablation)
        if not self.text_part_film:
            text_emb = self.text_proj(text_feat)                # (B, D)
            text_frame = text_emb.unsqueeze(1).unsqueeze(2).expand(B, 1, K, D)
            x = torch.cat([text_frame, x], dim=1)              # (B, T+1, K, D)

        # ── Phase 3: Generation Blocks ────────────────────────
        frame_pad = None
        if token_valid is not None:
            fv = token_valid if token_valid.dim() == 2 else token_valid.any(-1)          # (B, T)
            frame_pad = ~fv.to(device=device, dtype=torch.bool)
            if not self.text_part_film:                                                    # text frame is real
                frame_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=device), frame_pad], 1)
        for blk in self.blocks:
            x = blk(x) if frame_pad is None else blk(x, frame_pad)

        # Remove text frame (only present when text_part_film is OFF), project to logits
        if not self.text_part_film:
            x = x[:, 1:]                                    # (B, T, K, D)
        if self.root_slot and (getattr(self, 'root_codebook', 'shared') == 'independent'
                               or getattr(self, 'root_xattn_layers', 0)):
            xb, xr = x[:, :, :Kb], x[:, :, Kb]                                   # body (B,T,Kb,D), root (B,T,D)
            if self.root_xattn_layers:
                fp = None if frame_pad is None else (frame_pad if self.text_part_film else frame_pad[:, 1:])
                xr = self.root_readout(xr, xb, fp)
            if self.root_codebook == 'independent':
                lr = self.root_head(self.root_out_norm(xr))
            else:
                lr = self.head(self.out_norm(xr))
            logits = torch.cat([self.head(self.out_norm(xb)), lr.unsqueeze(2)], dim=2)   # (B, T, Kb+1, CB)
        else:
            x = self.out_norm(x)
            logits = self.head(x)                           # (B, T, K, CB)

        if return_attn_sup:
            return logits, attn_sup_loss
        return logits
