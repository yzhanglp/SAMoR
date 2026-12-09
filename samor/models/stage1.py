"""
model/stage1_part_vqvae.py — Part-Level VQ-VAE for topology-agnostic motion.

Architecture overview:
  Encoder:
    motion_proj → temporal_encoder → +tpose/geo conditions →
    ChainAwareGraphTransformerBlock × N →
    PartPoolingAttention (J → K, cross-attn + part self-attn + FFN) →
    ResidualVectorQuantizer

  Decoder:
    RVQ → LightweightPartTransformer (K × K self-attn + FFN) →
    PartToJointExpansion (K → J, global_motion + joint_query cross-attn) →
    +tpose/geo conditions → ChainAwareGraphTransformerBlock × N →
    temporal_decoder → rot_head / pos_head

Key innovations vs Stage1AnyTopVQVAE:
  1. Part-level quantization: VQ on (B, T/4, K, D) instead of (B, T/4, J, D)
     → Stage 2 token count: 16×K vs 16×J (e.g. 128 vs 1024)
  2. Chain-aware spatial attention: same_chain(i,j) ∈ {0,1} bias added to
     every GraphTransformer spatial attention layer (Embedding(2, D) × 2)
  3. Part pooling: K learnable queries cross-attend over J joint features,
     followed by inter-part self-attention so parts can coordinate
  4. Symmetric post-VQ transformer: mirrors the pre-VQ part transformer to
     smooth quantization artifacts before joint expansion
  5. Motion-conditioned expansion: PartToJointExpansion uses
     joint_id_emb + global_motion as Q (not just static tpose_emb)
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .stage1_base import (
    create_sin_embedding,
    ResidualVectorQuantizer,
    VectorQuantizer,
    TemporalEncoder,
    TemporalDecoder,
)


# ══════════════════════════════════════════════════════════════════
# Conv1D building blocks (MoMask-style)
# ══════════════════════════════════════════════════════════════════

class _Swish(nn.Module):
    """x * sigmoid(x) — SiLU / Swish activation."""
    def forward(self, x):
        return x * torch.sigmoid(x)


class ResConv1DBlock(nn.Module):
    def __init__(self, n_in, n_state, dilation=1, activation='silu', norm=None, dropout=0.2):
        super().__init__()
        padding = dilation
        self.norm = norm

        if norm == "LN":
            self.norm1 = nn.LayerNorm(n_in)
            self.norm2 = nn.LayerNorm(n_in)
        elif norm == "GN":
            self.norm1 = nn.GroupNorm(num_groups=32, num_channels=n_in, eps=1e-6, affine=True)
            self.norm2 = nn.GroupNorm(num_groups=32, num_channels=n_in, eps=1e-6, affine=True)
        elif norm == "BN":
            self.norm1 = nn.BatchNorm1d(num_features=n_in, eps=1e-6, affine=True)
            self.norm2 = nn.BatchNorm1d(num_features=n_in, eps=1e-6, affine=True)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()

        if activation == "relu":
            self.activation1 = nn.ReLU()
            self.activation2 = nn.ReLU()
        elif activation == "silu":
            self.activation1 = _Swish()
            self.activation2 = _Swish()
        elif activation == "gelu":
            self.activation1 = nn.GELU()
            self.activation2 = nn.GELU()

        self.conv1 = nn.Conv1d(n_in, n_state, 3, 1, padding, dilation)
        self.conv2 = nn.Conv1d(n_state, n_in, 1, 1, 0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x_orig = x
        if self.norm == "LN":
            x = self.norm1(x.transpose(-2, -1))
            x = self.activation1(x.transpose(-2, -1))
        else:
            x = self.norm1(x)
            x = self.activation1(x)

        x = self.conv1(x)

        if self.norm == "LN":
            x = self.norm2(x.transpose(-2, -1))
            x = self.activation2(x.transpose(-2, -1))
        else:
            x = self.norm2(x)
            x = self.activation2(x)

        x = self.conv2(x)
        x = self.dropout(x)
        x = x + x_orig
        return x


class Resnet1D(nn.Module):
    def __init__(self, n_in, n_depth, dilation_growth_rate=1, reverse_dilation=True,
                 activation='relu', norm=None):
        super().__init__()
        blocks = [ResConv1DBlock(n_in, n_in, dilation=dilation_growth_rate ** depth,
                                 activation=activation, norm=norm)
                  for depth in range(n_depth)]
        if reverse_dilation:
            blocks = blocks[::-1]
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)


class Encoder1D(nn.Module):
    """MoMask-style 1D conv encoder with strided downsampling."""
    def __init__(self, input_emb_width=3, output_emb_width=512,
                 down_t=2, stride_t=2, width=512, depth=3,
                 dilation_growth_rate=3, activation='relu', norm=None):
        super().__init__()
        blocks = []
        filter_t, pad_t = stride_t * 2, stride_t // 2
        blocks.append(nn.Conv1d(input_emb_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        for i in range(down_t):
            input_dim = width
            block = nn.Sequential(
                nn.Conv1d(input_dim, width, filter_t, stride_t, pad_t),
                Resnet1D(width, depth, dilation_growth_rate,
                         activation=activation, norm=norm),
            )
            blocks.append(block)
        blocks.append(nn.Conv1d(width, output_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)


class Decoder1D(nn.Module):
    """MoMask-style 1D conv decoder with upsampling."""
    def __init__(self, input_emb_width=3, output_emb_width=512,
                 down_t=2, stride_t=2, width=512, depth=3,
                 dilation_growth_rate=3, activation='relu', norm=None):
        super().__init__()
        blocks = []
        blocks.append(nn.Conv1d(output_emb_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        for i in range(down_t):
            out_dim = width
            block = nn.Sequential(
                Resnet1D(width, depth, dilation_growth_rate, reverse_dilation=True,
                         activation=activation, norm=norm),
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv1d(width, out_dim, 3, 1, 1)
            )
            blocks.append(block)
        blocks.append(nn.Conv1d(width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        blocks.append(nn.Conv1d(width, input_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.model(x)
        return x.permute(0, 2, 1)


class Branch1D(nn.Module):
    """MoMask-style 1D conv VQ-VAE on raw 263-D HumanML3D features.

    Runs in parallel with the Part-VQ (2D per-joint) branch to capture
    root trajectory channels that the part branch struggles with.
    """
    def __init__(self, input_dim=263, code_dim=512, nb_code=512,
                 num_quantizers=6, down_t=2, stride_t=2, width=512, depth=3,
                 dilation_growth_rate=3, quantize_dropout_prob=0.2, use_ema=True,
                 normalize_input=True, data_driven_init=False, euclidean_assign=False,
                 reset_interval=500, reset_threshold=0.1, use_mogents_vq=False,
                 mogents_vq_mu=0.99, mogents_vq_sample_temp=0.5):
        super().__init__()
        self.encoder = Encoder1D(
            input_emb_width=input_dim, output_emb_width=code_dim,
            down_t=down_t, stride_t=stride_t, width=width, depth=depth,
            dilation_growth_rate=dilation_growth_rate, activation='relu', norm=None)
        self.decoder = Decoder1D(
            input_emb_width=input_dim, output_emb_width=code_dim,
            down_t=down_t, stride_t=stride_t, width=width, depth=depth,
            dilation_growth_rate=dilation_growth_rate, activation='relu', norm=None)
        self.use_mogents_vq = use_mogents_vq
        if use_mogents_vq:
            MogentsRVQ = _unsupported('model.mogents_vq_port')
            self.quantizer = MogentsRVQ(
                codebook_size=nb_code, codebook_dim=code_dim,
                num_quantizers=num_quantizers,
                quantize_dropout_prob=quantize_dropout_prob,
                quantize_dropout_cutoff_index=0,
                mu=mogents_vq_mu, sample_temp=mogents_vq_sample_temp,
            )
        else:
            self.quantizer = ResidualVectorQuantizer(
                codebook_size=nb_code, codebook_dim=code_dim,
                num_quantizers=num_quantizers,
                quantize_dropout_prob=quantize_dropout_prob,
                normalize_input=normalize_input,
                data_driven_init=data_driven_init,
                euclidean_assign=euclidean_assign,
                use_ema=use_ema,
                reset_interval=reset_interval,
                reset_threshold=reset_threshold,
            )

    def forward(self, x263, seq_len=None):
        """x263: (B, T, 263). Returns (x_out, vq_loss, indices)."""
        x = x263.permute(0, 2, 1)               # (B, 263, T)
        z = self.encoder(x)                      # (B, code_dim, T_down)
        # Reshape for RVQ: (B, T_down, 1, code_dim)
        z = z.permute(0, 2, 1).unsqueeze(2)     # (B, T_down, 1, code_dim)
        z_q, vq_loss, indices, entropy = self.quantizer(z)
        # Back to (B, code_dim, T_down) for decoder
        z_q = z_q.squeeze(2).permute(0, 2, 1)   # (B, code_dim, T_down)
        x_out = self.decoder(z_q)                # (B, T_out, 263)
        return x_out, vq_loss, indices

    @torch.no_grad()
    def encode(self, x263):
        """x263: (B, T, 263). Returns indices."""
        x = x263.permute(0, 2, 1)
        z = self.encoder(x)
        z = z.permute(0, 2, 1).unsqueeze(2)
        indices = self.quantizer.encode(z)
        return indices

    @torch.no_grad()
    def decode_indices(self, indices):
        """Returns (B, T, 263) from RVQ indices."""
        z_q = self.quantizer.decode_indices(indices)
        z_q = z_q.squeeze(2).permute(0, 2, 1)
        return self.decoder(z_q)


# ══════════════════════════════════════════════════════════════════
# 0. Tpose Fourier Positional Encoding
# ══════════════════════════════════════════════════════════════════

class TposeFourierPE(nn.Module):
    """
    Fourier positional encoding from tpose joint positions.
    Produces a per-joint embedding that can be added to motion tokens
    at every transformer layer, giving each joint persistent spatial awareness.
    """

    def __init__(self, d_model: int, n_freq: int = 64):
        super().__init__()
        self.register_buffer('basis', torch.randn(3, n_freq) * 10.0)
        self.mlp = nn.Sequential(
            nn.Linear(n_freq * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, tpose):
        """tpose: (B, J, 3) → (B, J, D)"""
        proj = torch.matmul(tpose, self.basis)  # (B, J, n_freq)
        feat = torch.cat([proj.sin(), proj.cos()], dim=-1)  # (B, J, 2*n_freq)
        return self.mlp(feat)  # (B, J, D)
SkeletonCompletionModel = None   # research-only module, not included





# ══════════════════════════════════════════════════════════════════
# 0b. Root Translation Head (γ-K cross-attention)
# ══════════════════════════════════════════════════════════════════

class RootTransHead(nn.Module):
    """
    Predicts root translation (pos + vel, 6 channels) from post-VQ K-part
    bottleneck features.

    Architecture:
      - 1 learnable trans_query token (D-dim)
      - Per-bottleneck-frame, the query cross-attends to K=8 part tokens
      - The aggregated D-dim feature is projected and temporally upsampled
        from T/r → T frames via ConvTranspose1d
      - Final MLP outputs 6 channels per frame: [pos(3), vel(3)]

    Stage 1 use: tap z_q (post post-VQ transformer) with shape (B, T_down, K, D)
    Stage 2 use: same head can be applied to the codebook lookup of
                 MaskGIT-generated tokens.
    """
    def __init__(self, d_model=512, K=8, n_heads=4, T_factor=4, hidden=128):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.T_factor = T_factor

        self.trans_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_attn  = nn.MultiheadAttention(d_model, n_heads,
                                                 batch_first=True)
        self.norm        = nn.LayerNorm(d_model)
        self.proj        = nn.Linear(d_model, hidden)
        self.upsample    = nn.ConvTranspose1d(hidden, hidden,
                                              kernel_size=T_factor,
                                              stride=T_factor)
        self.head        = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, 6),         # 3 pos + 3 vel
        )

    def forward(self, parts):
        """
        parts: (B, T_down, K, D) — post-VQ K-part features
        returns: (B, T_down*T_factor, 6) — root translation [pos(3), vel(3)]
        """
        B, T_down, K, D = parts.shape
        keys = parts.reshape(B * T_down, K, D)
        q    = self.trans_query.expand(B * T_down, 1, D)

        out, _ = self.cross_attn(q, keys, keys)             # (B*T_down, 1, D)
        out = self.norm(out + q).squeeze(1)                 # (B*T_down, D)  residual+norm
        out = self.proj(out).reshape(B, T_down, -1)         # (B, T_down, hidden)

        out = out.transpose(1, 2)                            # (B, hidden, T_down)
        out = self.upsample(out)                             # (B, hidden, T_down*T_factor)
        out = out.transpose(1, 2)                            # (B, T, hidden)

        return self.head(out)                                # (B, T, 6)


# ══════════════════════════════════════════════════════════════════
# 0a2. Root TOKEN (independent K+1 latent DOF, cross-attends skeleton)
# ══════════════════════════════════════════════════════════════════

class RootTokenEncoder(nn.Module):
    """root_vel (B,T,3) + skeleton tpose_emb (B,J,D) -> 1 root token per T_down (B,T_down,D).
    Encodes the global root trajectory as an INDEPENDENT latent token; cross-attends the skeleton so gait
    scales to embodiment (leg length -> stride). Appended to the K part tokens => K+1."""
    def __init__(self, d_model, down_t, hidden=128, nhead=4):
        super().__init__()
        convs = []
        cin = 3
        for _ in range(down_t):                              # each stride-2 halves T -> total /2^down_t
            convs += [nn.Conv1d(cin, hidden, 4, 2, 1), nn.GELU()]; cin = hidden
        self.down = nn.Sequential(*convs)
        self.proj = nn.Linear(hidden, d_model)
        self.cross = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, root_vel, tpose_emb, joint_mask=None):
        x = self.down(root_vel.transpose(1, 2)).transpose(1, 2)   # (B,T_down,hidden)
        x = self.proj(x)                                          # (B,T_down,D)
        kpm = joint_mask if joint_mask is not None else None      # (B,J) True=pad
        out, _ = self.cross(x, tpose_emb, tpose_emb, key_padding_mask=kpm)
        return self.norm(x + out)                                # (B,T_down,D)


class RootDecodeHead(nn.Module):
    """root token (B,T_down,D) -> root translation (B,T,out_dim). Upsample T_down->T.
    out_dim 6 = legacy [pos(3),vel(3)] ('velocity3_legacy'); 3 = normalised [dx,dy,h] ('fixed_xy_height_v1').
    upsample:
      'convT'       (default; every existing checkpoint) ConvTranspose1d(kernel = stride = T_factor): NON-overlapping,
                    each token emits its own T_factor-frame block. Measured 2026-11-25 on the root smoke checkpoint:
                    the decoded height's |2nd difference| is 5.0x larger on frames that straddle a block boundary than
                    inside a block (GT: uniform) -> a staircase (root_training_loop/jitter/locate_jitter_smoke600.json).
      'interp_conv' linear interpolation of the projected tokens to frame rate (overlapping, continuous across token
                    boundaries) + a residual Conv1d(kernel 5) refinement. New parameter names (``refine``).
      'split_h_interp' (out_dim 3 only) per-channel: dx, dy through the 'convT' path (head_xy), height through the
                    'interp_conv' path (head_h). Added 2026-11-25 after the jitter study: interp_conv removed the height
                    staircase but its path ADE was worse than convT (root_training_loop/jitter/selection.json)."""
    def __init__(self, d_model, T_factor, hidden=128, out_dim=6, upsample='convT'):
        super().__init__()
        self.upsample, self.T_factor = upsample, T_factor
        self.proj = nn.Linear(d_model, hidden)
        if upsample == 'convT':
            self.up = nn.ConvTranspose1d(hidden, hidden, T_factor, T_factor)
        elif upsample == 'interp_conv':
            self.refine = nn.Sequential(nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU(),
                                        nn.Conv1d(hidden, hidden, 5, padding=2))
        elif upsample == 'split_h_interp':
            if out_dim != 3:
                raise ValueError('split_h_interp needs out_dim 3 ([dx, dy, h])')
            self.up = nn.ConvTranspose1d(hidden, hidden, T_factor, T_factor)
            self.refine = nn.Sequential(nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU(),
                                        nn.Conv1d(hidden, hidden, 5, padding=2))
            self.head_xy = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 2))
            self.head_h = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 1))
            return
        else:
            raise ValueError(f'unknown root head upsample {upsample!r}')
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, out_dim))

    def forward(self, root_tok):
        x = self.proj(root_tok).transpose(1, 2)                  # (B,hidden,T_down)
        if self.upsample == 'split_h_interp':
            xy = self.head_xy(self.up(x).transpose(1, 2))                                   # (B,T,2) dx, dy
            xh = F.interpolate(x, scale_factor=self.T_factor, mode='linear', align_corners=False)
            return torch.cat([xy, self.head_h((xh + self.refine(xh)).transpose(1, 2))], -1)  # (B,T,3)
        if self.upsample == 'convT':
            x = self.up(x)
        else:
            x = F.interpolate(x, scale_factor=self.T_factor, mode='linear', align_corners=False)
            x = x + self.refine(x)
        return self.head(x.transpose(1, 2))                      # (B,T,out_dim)


# ══════════════════════════════════════════════════════════════════
# 0b. Global Branch (1D RVQ over root+foot trajectory)
# ══════════════════════════════════════════════════════════════════

class GlobalBranch(nn.Module):
    """Separate 1D temporal VQ-VAE for global trajectory features.

    Output: always (B, T, 8) — the root_extra channels.

    Four `mode` variants for the input (ablation):
      - 'isolated'  : input only root_extra (8-D) — current default
      - 'joint_ctx' : input = concat(root_extra, pooled_joint_feat) (8 + d_ctx)
                      pooled joint_feat = mean over joints of motion_proj output (B,T,D)
      - 'full_263'  : input = raw 263-D normalized feat (MoGenTS-style)
      - 'cross_attn': input = root_extra (8-D); POST-encoder cross-attn over
                      joint latents (passed via forward kwarg `joint_ctx_post`)
    """

    def __init__(self, d_in=8, d_latent=128, down_t=2,
                 codebook_size=512, num_quantizers=2,
                 quantize_dropout_prob=0.2, use_ema=True,
                 reset_interval=500, reset_threshold=0.1,
                 upsample_conv=True,
                 mode='isolated',
                 joint_ctx_dim=None,   # D_joint of pooled joint feat (for A/C)
                 joint_ctx_project=64, # projection size for A (keeps in_proj small)
                 cross_attn_heads=4):
        super().__init__()
        self.d_in = d_in           # output dim (= 8 for root_extra)
        self.d_latent = d_latent
        self.down_t = down_t
        self.mode = mode

        # ── Input projection: size depends on mode ──
        if mode == 'isolated':
            in_dim = d_in
        elif mode == 'joint_ctx':
            assert joint_ctx_dim is not None, 'joint_ctx requires joint_ctx_dim'
            # Project joint ctx to a small dim, then concat
            self.joint_ctx_proj = nn.Linear(joint_ctx_dim, joint_ctx_project)
            in_dim = d_in + joint_ctx_project
        elif mode == 'full_263':
            in_dim = 263
        elif mode == 'cross_attn':
            in_dim = d_in
            assert joint_ctx_dim is not None, 'cross_attn requires joint_ctx_dim'
            # Cross-attn between global latent (Q, D) and joint ctx (K, D)
            # joint_ctx_proj brings joint latents into d_latent space
            self.joint_ctx_proj = nn.Linear(joint_ctx_dim, d_latent)
            self.cross_attn = nn.MultiheadAttention(d_latent, cross_attn_heads,
                                                    dropout=0.1, batch_first=True)
            self.cross_attn_ln = nn.LayerNorm(d_latent)
        else:
            raise ValueError(f'Unknown mode: {mode}')

        self.in_proj = nn.Linear(in_dim, d_latent)
        self.temporal_encoder = TemporalEncoder(d_latent, d_latent, down_t=down_t)
        self.vq = ResidualVectorQuantizer(
            codebook_size=codebook_size, codebook_dim=d_latent,
            num_quantizers=num_quantizers,
            quantize_dropout_prob=quantize_dropout_prob,
            use_ema=use_ema,
            reset_interval=reset_interval,
            reset_threshold=reset_threshold,
        )
        self.temporal_decoder = TemporalDecoder(d_latent, d_latent,
                                                 down_t=down_t,
                                                 upsample_conv=upsample_conv)
        self.out_proj = nn.Linear(d_latent, d_in)

    def forward(self, x, seq_len=None, joint_ctx=None, joint_ctx_post=None,
                feat_263=None):
        """
        x              : (B, T, 8) root_extra  (used for isolated / cross_attn)
        joint_ctx      : (B, T, D_joint) pre-encoder joint context  (mode A)
        joint_ctx_post : (B, T_down, J_or_K, D_joint) post-encoder joint latents (mode C)
        feat_263       : (B, T, 263) raw normalized 263  (mode B)
        """
        B, T = x.shape[:2]

        # ── Build input according to mode ──
        if self.mode == 'isolated':
            inp = x
        elif self.mode == 'joint_ctx':
            assert joint_ctx is not None
            jp = self.joint_ctx_proj(joint_ctx)         # (B, T, joint_ctx_project)
            inp = torch.cat([x, jp], dim=-1)             # (B, T, 8 + p)
        elif self.mode == 'full_263':
            assert feat_263 is not None, 'full_263 requires feat_263'
            inp = feat_263
        else:   # cross_attn
            inp = x

        z = self.in_proj(inp)                            # (B, T, D)
        z = self.temporal_encoder(z.unsqueeze(2))        # (B, T_down, 1, D)
        T_down = z.shape[1]

        # ── Cross-attn post-encoder (mode C only) ──
        if self.mode == 'cross_attn':
            assert joint_ctx_post is not None
            # Pool joint_ctx_post over joint/part axis → (B, T_down, D_joint)
            if joint_ctx_post.dim() == 4:
                joint_kv = joint_ctx_post.mean(dim=2)   # (B, T_down, D_joint)
            else:
                joint_kv = joint_ctx_post               # already pooled
            joint_kv = self.joint_ctx_proj(joint_kv)    # (B, T_down, D)

            q = z.squeeze(2)                             # (B, T_down, D)
            attn_out, _ = self.cross_attn(q, joint_kv, joint_kv)   # (B, T_down, D)
            z = (self.cross_attn_ln(q + attn_out)).unsqueeze(2)   # residual + LN

        # VQ padding mask
        if seq_len is not None:
            t_idx = torch.arange(T_down, device=x.device).unsqueeze(0)
            frame_valid = (t_idx * (2 ** self.down_t)) < seq_len.to(x.device).unsqueeze(1)
            vq_pad = (~frame_valid).unsqueeze(-1)
        else:
            vq_pad = None

        z_q, vq_loss, indices, entropy = self.vq(z, vq_pad)
        self._last_indices = indices.detach()
        out = self.temporal_decoder(z_q).squeeze(2)
        out = self.out_proj(out)                         # (B, T, d_in=8)
        return out, vq_loss, indices, entropy

    @torch.no_grad()
    def encode(self, x, joint_ctx=None, feat_263=None, joint_ctx_post=None):
        # For inference — mirrors forward's input building
        if self.mode == 'isolated':
            inp = x
        elif self.mode == 'joint_ctx':
            inp = torch.cat([x, self.joint_ctx_proj(joint_ctx)], dim=-1)
        elif self.mode == 'full_263':
            inp = feat_263
        else:
            inp = x
        z = self.in_proj(inp).unsqueeze(2)
        z = self.temporal_encoder(z)
        if self.mode == 'cross_attn':
            joint_kv = joint_ctx_post.mean(dim=2) if joint_ctx_post.dim() == 4 else joint_ctx_post
            joint_kv = self.joint_ctx_proj(joint_kv)
            q = z.squeeze(2)
            attn_out, _ = self.cross_attn(q, joint_kv, joint_kv)
            z = (self.cross_attn_ln(q + attn_out)).unsqueeze(2)
        return self.vq.encode(z)

    @torch.no_grad()
    def decode_indices(self, indices):
        z_q = self.vq.decode_indices(indices)
        out = self.temporal_decoder(z_q).squeeze(2)
        return self.out_proj(out)


# ══════════════════════════════════════════════════════════════════
# 1. Chain-Aware Graph Multi-Head Attention
# ══════════════════════════════════════════════════════════════════

class ChainAwareGraphMHAttention(nn.Module):
    """
    Spatial multi-head attention with four types of structural bias:
      - topo_q/k : query/key-side hop-distance bias
      - edge_q/k : query/key-side semantic edge-type bias
      - chain_q/k: query/key-side same-chain binary bias  (NEW)

    All bias tables follow the same pattern as the base model:
        bias(i,j) += q_i · W_tq[dist(i,j)]  + k_j · W_tk[dist(i,j)]
                   + q_i · W_eq[edge(i,j)]  + k_j · W_ek[edge(i,j)]
                   + q_i · W_cq[chain(i,j)] + k_j · W_ck[chain(i,j)]

    chain(i,j) ∈ {0, 1}  →  Embedding(2, d_model) per side.
    When use_chain_bias=False the chain terms are skipped (zero cost).
    """

    def __init__(self, d_model: int, nheads: int, dropout: float,
                 max_path_len: int = 20, num_edge_types: int = 6,
                 use_chain_bias: bool = True,
                 no_graph_bias: bool = False):
        super().__init__()
        assert d_model % nheads == 0
        self.nheads       = nheads
        self.att_size     = d_model // nheads
        self.scale        = self.att_size ** -0.5
        self.use_chain_bias = use_chain_bias
        self.no_graph_bias  = no_graph_bias

        self.linear_q  = nn.Linear(d_model, d_model)
        self.linear_k  = nn.Linear(d_model, d_model)
        self.linear_v  = nn.Linear(d_model, d_model)
        self.out_proj  = nn.Linear(d_model, d_model)
        self.dropout   = nn.Dropout(dropout)

        # Topology + edge bias tables (same as base model)
        # Skipped entirely when no_graph_bias=True to avoid DDP unused param errors.
        if not no_graph_bias:
            self.topo_q = nn.Embedding(max_path_len + 1, d_model)
            self.topo_k = nn.Embedding(max_path_len + 1, d_model)
            self.edge_q = nn.Embedding(num_edge_types,   d_model)
            self.edge_k = nn.Embedding(num_edge_types,   d_model)

            # Chain pair bias: index 0 = different chain, 1 = same chain
            if use_chain_bias:
                self.chain_q = nn.Embedding(2, d_model)
                self.chain_k = nn.Embedding(2, d_model)

    def _prep(self, w: torch.Tensor) -> torch.Tensor:
        """(N_types, D) → (1, H, N_types, head_dim)"""
        return w.view(1, -1, self.nheads, self.att_size).permute(0, 2, 1, 3)

    def _gather(self, feat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """
        feat: (B, H, J, N_types)  idx: (B, H, J, J)
        → gather along last dim → (B, H, J, J)
        """
        return torch.gather(
            feat.unsqueeze(-2).expand(-1, -1, -1, idx.shape[-1], -1),
            -1, idx.unsqueeze(-1)
        ).squeeze(-1)

    def forward(self, x: torch.Tensor,
                graph_dist: torch.Tensor,
                edge_type: torch.Tensor,
                same_chain: torch.Tensor,
                key_padding_mask=None) -> torch.Tensor:
        """
        x           : (B, J, D)
        graph_dist  : (B, J, J)  int
        edge_type   : (B, J, J)  int
        same_chain  : (B, J, J)  int ∈ {0, 1}
        key_padding_mask: (B, J) bool, True = padded (masked out)
        """
        B, J, D = x.shape
        H, HS   = self.nheads, self.att_size

        Q = self.linear_q(x).view(B, J, H, HS).transpose(1, 2)  # (B,H,J,HS)
        K = self.linear_k(x).view(B, J, H, HS).transpose(1, 2)
        V = self.linear_v(x).view(B, J, H, HS).transpose(1, 2)

        # dot-product scores
        scores = torch.matmul(Q, K.transpose(-1, -2)) * self.scale  # (B,H,J,J)

        if not self.no_graph_bias:
            dist_idx = graph_dist.unsqueeze(1).expand(-1, H, -1, -1)
            edge_idx = edge_type.unsqueeze(1).expand(-1, H, -1, -1)
            tq = self._prep(self.topo_q.weight)
            tk = self._prep(self.topo_k.weight)
            eq = self._prep(self.edge_q.weight)
            ek = self._prep(self.edge_k.weight)
            # topology bias
            scores += self._gather(torch.matmul(Q, tq.transpose(-1, -2)), dist_idx)
            scores += self._gather(torch.matmul(K, tk.transpose(-1, -2)), dist_idx)
            # edge bias
            scores += self._gather(torch.matmul(Q, eq.transpose(-1, -2)), edge_idx)
            scores += self._gather(torch.matmul(K, ek.transpose(-1, -2)), edge_idx)

            # chain pair bias (optional)
            if self.use_chain_bias:
                chain_idx = same_chain.unsqueeze(1).expand(-1, H, -1, -1)
                cq = self._prep(self.chain_q.weight)
                ck = self._prep(self.chain_k.weight)
                scores += self._gather(torch.matmul(Q, cq.transpose(-1, -2)), chain_idx)
                scores += self._gather(torch.matmul(K, ck.transpose(-1, -2)), chain_idx)

        # mask padded joints
        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))

        attn = self.dropout(torch.softmax(scores, dim=-1))
        out  = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, J, D)
        return self.out_proj(out)


# ══════════════════════════════════════════════════════════════════
# 2. Chain-Aware Graph Transformer Block
# ══════════════════════════════════════════════════════════════════

class ChainAwareGraphTransformerBlock(nn.Module):
    """
    Spatial + Temporal transformer block with chain-aware spatial attention.

    Spatial:  ChainAwareGraphMHAttention  over J joints per timestep
    Temporal: standard nn.MultiheadAttention over T timesteps per joint
    FF:       Linear(D→4D) → GELU → Linear(4D→D)
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int,
                 dropout: float, max_path_len: int = 20,
                 num_edge_types: int = 6, use_chain_bias: bool = True,
                 no_graph_bias: bool = False):
        super().__init__()
        self.spatial_attn = ChainAwareGraphMHAttention(
            d_model, nhead, dropout, max_path_len, num_edge_types,
            use_chain_bias, no_graph_bias=no_graph_bias)
        self.temporal_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                graph_dist: torch.Tensor,
                edge_type: torch.Tensor,
                same_chain: torch.Tensor,
                joint_mask=None) -> torch.Tensor:
        """
        x          : (B, T, J, D)
        graph_dist : (B, J, J)
        edge_type  : (B, J, J)
        same_chain : (B, J, J)
        joint_mask : (B, J) bool, True = padded
        """
        B, T, J, D = x.shape

        # ── Spatial attention (flatten time) ────────────────────
        x_flat = x.reshape(B * T, J, D)
        dist_rep  = graph_dist.repeat_interleave(T, dim=0)   # (B*T, J, J)
        edge_rep  = edge_type.repeat_interleave(T, dim=0)
        chain_rep = same_chain.repeat_interleave(T, dim=0)
        mask_rep  = joint_mask.repeat_interleave(T, dim=0) if joint_mask is not None else None

        sp_out = self.spatial_attn(x_flat, dist_rep, edge_rep, chain_rep, mask_rep)
        x = self.norm1(x + self.dropout(sp_out.view(B, T, J, D)))

        # ── Temporal attention (flatten joints) ──────────────────
        x_temp = x.permute(0, 2, 1, 3).reshape(B * J, T, D)
        t_out, _ = self.temporal_attn(x_temp, x_temp, x_temp)
        x = self.norm2(x + self.dropout(t_out.view(B, J, T, D).permute(0, 2, 1, 3)))

        # ── Feed-forward ─────────────────────────────────────────
        x = self.norm3(x + self.ff(x))

        # Zero-fill padded joints
        if joint_mask is not None:
            x = x.masked_fill(joint_mask.unsqueeze(1).unsqueeze(-1), 0.0)

        return x


# ══════════════════════════════════════════════════════════════════
# 3. Part Pooling Attention  (J → K)
# ══════════════════════════════════════════════════════════════════

class PartPoolingAttention(nn.Module):
    """
    Aggregates J joint features into K part features via:
      1. Cross-attention  (Q = K learnable part queries, KV = joint features)
         Padded joints are masked out so they don't pollute part representations.
      2. Part self-attention  (inter-part coordination, O(K²) ≈ O(64))
      3. Feed-forward network

    Because joint features entering this module are already enriched by
    ChainAwareGraphTransformerBlock (same-chain joints have similar features),
    the cross-attention naturally groups same-chain joints into the same part.
    """

    def __init__(self, d_model: int, num_parts: int, nhead: int,
                 dim_feedforward: int, dropout: float,
                 compute_diversity: bool = False):
        super().__init__()
        self.num_parts = num_parts
        self.compute_diversity = compute_diversity
        self.compute_attn_sup = False  # set by Stage1PartVQVAE based on config
        self._last_diversity_loss = None
        self._last_attn = None

        # K learnable part concept vectors
        self.part_queries = nn.Parameter(torch.randn(num_parts, d_model) * 0.02)

        # Cross-attention: parts attend to joints
        self.cross_q  = nn.Linear(d_model, d_model)
        self.cross_k  = nn.Linear(d_model, d_model)
        self.cross_v  = nn.Linear(d_model, d_model)
        self.cross_out = nn.Linear(d_model, d_model)
        self.cross_norm = nn.LayerNorm(d_model)

        self.nhead    = nhead
        self.att_size = d_model // nhead
        self.scale    = self.att_size ** -0.5
        self.drop     = nn.Dropout(dropout)

        # Part self-attention (K × K)
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.self_norm = nn.LayerNorm(d_model)

        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.ff_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, joint_mask=None, name_bias=None) -> torch.Tensor:
        """
        x          : (BT, J, D)   joint features
        joint_mask : (B,  J) bool — expanded to (BT, J) inside
        name_bias  : (BT, K, J) or None — additive attention bias from name embeddings

        Returns: (BT, K, D)
        """
        BT, J, D = x.shape
        K = self.num_parts
        H, HS = self.nhead, self.att_size

        # ── Cross-attention: Q=part_queries, KV=joints ───────────
        Q = self.cross_q(
            self.part_queries.unsqueeze(0).expand(BT, -1, -1)
        ).view(BT, K, H, HS).transpose(1, 2)             # (BT,H,K,HS)
        Kf = self.cross_k(x).view(BT, J, H, HS).transpose(1, 2)   # (BT,H,J,HS)
        Vf = self.cross_v(x).view(BT, J, H, HS).transpose(1, 2)

        scores = torch.matmul(Q, Kf.transpose(-1, -2)) * self.scale  # (BT,H,K,J)

        # Add name-based semantic bias (optional)
        if name_bias is not None:
            # name_bias: (BT, K, J) → broadcast to (BT, H, K, J)
            scores = scores + name_bias.unsqueeze(1)

        if joint_mask is not None:
            # joint_mask: (B, J) → need (BT, J)
            # BT may be B*T; caller stores B separately — use the mask as-is
            # by repeating over the T dimension (already done by caller if needed)
            # Here we accept joint_mask already at (BT, J) shape or (B, J).
            # Safest: just use it broadcastable via unsqueeze.
            jm = joint_mask  # (BT, J) or (B, J) — both work via broadcasting
            scores = scores.masked_fill(jm.unsqueeze(1).unsqueeze(2), float('-inf'))

        attn = self.drop(torch.softmax(scores, dim=-1))

        # ── Cache attention for supervision loss ──
        if self.compute_attn_sup:
            self._last_attn = attn.mean(dim=1)              # (BT, K, J) with grad
        else:
            self._last_attn = None

        # ── Diversity loss: penalize similar attention across parts ──
        self._last_diversity_loss = torch.tensor(0.0, device=x.device)
        if self.compute_diversity and K > 1:
            attn_avg = attn.mean(dim=1)                          # (BT, K, J)
            attn_norm = attn_avg / (attn_avg.norm(dim=-1, keepdim=True) + 1e-8)
            sim = attn_norm @ attn_norm.transpose(-1, -2)        # (BT, K, K)
            eye = torch.eye(K, device=sim.device)
            self._last_diversity_loss = ((sim - eye) ** 2).mean()

        cross_out = torch.matmul(attn, Vf)   # (BT,H,K,HS)
        cross_out = cross_out.transpose(1, 2).contiguous().view(BT, K, D)
        cross_out = self.cross_out(cross_out)

        # Residual + norm (part_queries as residual identity)
        pq = self.part_queries.unsqueeze(0).expand(BT, -1, -1)
        parts = self.cross_norm(pq + self.drop(cross_out))   # (BT, K, D)

        # ── Part self-attention ──────────────────────────────────
        sa_out, _ = self.self_attn(parts, parts, parts)
        parts = self.self_norm(parts + sa_out)

        # ── Feed-forward ─────────────────────────────────────────
        parts = self.ff_norm(parts + self.ff(parts))

        return parts   # (BT, K, D)


# ══════════════════════════════════════════════════════════════════
# 4. Lightweight Part Transformer  (post-VQ, symmetric)
# ══════════════════════════════════════════════════════════════════

class LightweightPartTransformer(nn.Module):
    """
    Symmetric post-VQ transformer applied to K part tokens.
    Mirrors the part self-attention + FFN in PartPoolingAttention to:
      - Smooth quantization artifacts across parts
      - Allow inter-part coordination before joint expansion
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (BT, K, D)  →  (BT, K, D)"""
        sa, _ = self.self_attn(x, x, x)
        x = self.norm1(x + sa)
        x = self.norm2(x + self.ff(x))
        return x


# ══════════════════════════════════════════════════════════════════
# 5. Part-to-Joint Expansion  (K → J)
# ══════════════════════════════════════════════════════════════════

class PartToJointExpansion(nn.Module):
    """
    Expands K part tokens to J per-joint features via motion-conditioned
    cross-attention:

      global_motion = mean(z_parts, dim=K)            global motion summary
      joint_query   = joint_id_emb + motion_gate(global_motion)
                      [+ cls_gate(cls_out) if use_cls]
      out           = cross_attn(Q=joint_query, KV=z_parts)
      out           = out + joint_id_emb               identity residual
      out           = LayerNorm(out)

    The motion_gate (Linear D→D) lets each joint's query carry both
    structural identity (tpose_emb) and temporal motion context, so
    symmetric joints (e.g. left/right wrist) can be disambiguated
    when their motions differ.

    Optional cls_gate injects a global skeleton-type signal from the
    completion encoder's CLS token, helping the K→J expansion
    distinguish different skeleton topologies.
    """

    def __init__(self, d_model: int, nhead: int, dropout: float,
                 use_cls: bool = False, cls_dim: int = 512):
        super().__init__()
        self.nhead    = nhead
        self.att_size = d_model // nhead
        self.scale    = self.att_size ** -0.5
        self.use_cls  = use_cls

        self.motion_gate = nn.Linear(d_model, d_model)
        if use_cls:
            self.cls_gate = nn.Linear(cls_dim, d_model)
        self.q_proj  = nn.Linear(d_model, d_model)
        self.k_proj  = nn.Linear(d_model, d_model)
        self.v_proj  = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm     = nn.LayerNorm(d_model)
        self.drop     = nn.Dropout(dropout)

    def forward(self, z_parts: torch.Tensor,
                joint_id_emb: torch.Tensor,
                cls_out: torch.Tensor = None) -> torch.Tensor:
        """
        z_parts     : (BT, K, D)  quantized part tokens
        joint_id_emb: (BT, J, D)  per-joint structural identity (tpose_emb)
        cls_out     : (BT, cls_dim) global skeleton embedding (optional)

        Returns: (BT, J, D)
        """
        BT, K, D = z_parts.shape
        J = joint_id_emb.shape[1]
        H, HS = self.nhead, self.att_size

        # Global motion summary → broadcast to all joints
        global_motion = z_parts.mean(dim=1, keepdim=True).expand(-1, J, -1)  # (BT,J,D)

        # Motion-conditioned joint query
        joint_query = joint_id_emb + self.motion_gate(global_motion)  # (BT, J, D)

        # Optional: inject global skeleton type from CLS token
        if self.use_cls and cls_out is not None:
            joint_query = joint_query + self.cls_gate(cls_out).unsqueeze(1)  # broadcast J

        Q  = self.q_proj(joint_query).view(BT, J, H, HS).transpose(1, 2)   # (BT,H,J,HS)
        Kf = self.k_proj(z_parts).view(BT, K, H, HS).transpose(1, 2)       # (BT,H,K,HS)
        Vf = self.v_proj(z_parts).view(BT, K, H, HS).transpose(1, 2)

        scores = torch.matmul(Q, Kf.transpose(-1, -2)) * self.scale   # (BT,H,J,K)
        attn   = self.drop(torch.softmax(scores, dim=-1))
        out    = torch.matmul(attn, Vf).transpose(1, 2).contiguous().view(BT, J, D)
        out    = self.out_proj(out)

        # Identity residual + norm
        out = self.norm(out + joint_id_emb)
        return out   # (BT, J, D)


# ══════════════════════════════════════════════════════════════════
# 6. Main Model: Stage1PartVQVAE
# ══════════════════════════════════════════════════════════════════

class Stage1PartVQVAE(nn.Module):
    """
    Part-Level VQ-VAE for topology-agnostic motion generation.

    Skeleton conditioning: lightweight MLP on tpose positions + CLIP name embeddings
      → per-joint embedding (B, J, D)

    Token shape for Stage 2:  (B, T/4, num_parts, num_quantizers)
    e.g. default: (B, 16, 8, 4) = 128 tokens (vs 1024 per-joint)

    Config keys (beyond shared ones):
        num_parts        : int   K — number of part tokens (default 8)
        num_quantizers   : int   R — RVQ depth (default 4)
        codebook_size    : int   codebook entries per RVQ level (default 512)
        use_chain_bias   : bool  chain pair bias in spatial attention (default True)
        latent_dim       : int   D — feature dimension
        max_joints       : int   J — padded joint count
        down_t           : int   log2 of temporal downsampling factor
        use_ema          : bool
        use_upsample_conv: bool
        only_rotation    : bool
        use_kinematic_chain: bool  (controls edge type count)
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        D  = config['latent_dim']
        MJ = config['max_joints']
        K  = config.get('num_parts', 8)
        R  = config.get('num_quantizers', 4)
        CB = config['codebook_size']

        self.latent_dim    = D
        self.max_joints    = MJ
        self.num_parts     = K
        self.num_quantizers = R
        self.down_t        = config['down_t']
        self.only_rotation = config.get('only_rotation', False)
        self.position_only = config.get('position_only', False)
        self.use_chain_bias = config.get('use_chain_bias', True)
        self.vq_mode = config.get('vq_mode', 'rvq')
        self.use_rvq = (self.vq_mode == 'rvq')
        self.continuous = config.get('continuous', False)   # continuous AE: bypass VQ (EE-transfer variant)

        num_edge_types = 8 if config.get('use_kinematic_chain', False) else 6
        self.num_edge_types = num_edge_types

        # ── Motion input projection ─────────────────────────────
        # feature_mode:
        #   'unified'  — default, our multi-topo format (pos/rot/vel or subset)
        #   'h3d_263'  — MoMask/MoGenTS protocol: per-joint (3+6+3=12) from H3D
        #                263-D features. Pad root with zeros for joint-0 slot.
        #                Used only for H3D-benchmark comparison.
        self.feature_mode = config.get('feature_mode', 'unified')
        if self.feature_mode == 'h3d_263':
            motion_dim_in = 12       # per-joint [pos(3), rot6d(6), vel(3)]
        elif self.position_only:
            motion_dim_in = 6        # rel_pos(3) + vel(3)
        elif self.only_rotation:
            motion_dim_in = 6        # rot6d(6)
        else:
            motion_dim_in = 12       # rot6d(6) + rel_pos(3) + vel(3)
        self.motion_proj = nn.Linear(motion_dim_in, D)
        self.motion_dim_in = motion_dim_in

        # ── Skeleton condition encoding (lightweight MLP) ──────────
        self.tpose_mlp = nn.Sequential(
            nn.Linear(3, D), nn.GELU(), nn.Linear(D, D),
        )
        self.name_proj = nn.Sequential(
            nn.Linear(512, D), nn.GELU(), nn.Linear(D, D),
        )

        # ── Tpose Fourier PE (optional) ──────────────────────────
        self.use_tpose_pe = config.get('use_tpose_pe', False)
        if self.use_tpose_pe:
            self.tpose_pe = TposeFourierPE(D, n_freq=config.get('tpose_pe_freq', 64))

        # ── Part query name-emb init (optional) ──────────────────
        self.use_part_name_bias = config.get('use_part_name_bias', False)
        if self.use_part_name_bias:
            # Project CLIP name embeddings to part-query compatible space
            # Used as additive attention bias in PartPoolingAttention
            self.part_name_proj = nn.Linear(512, D)

        # ── Part semantic bias (optional) ──────────────────────
        # Uses precomputed part_labels (0-7) to add structured attention bias
        self.use_part_semantic_bias = config.get('use_part_semantic_bias', False)
        n_semantic_parts = config.get('n_semantic_parts', 8)  # 7 body parts + 1 other
        if self.use_part_semantic_bias:
            # Learnable bias strength per part (K,) — initialized positive
            self.part_bias_strength = nn.Parameter(torch.full((K,), 0.5))

        # ── CLIP part query init (deferred to after part_pool creation) ──
        self._clip_part_init_path = config.get('clip_part_init', None)

        # ── Temporal encoder / decoder ──────────────────────────
        self.temporal_encoder = TemporalEncoder(D, D, down_t=self.down_t)
        use_upsample_conv = config.get('use_upsample_conv', True)
        self.temporal_decoder = TemporalDecoder(D, D, down_t=self.down_t,
                                                upsample_conv=use_upsample_conv)

        # ── Encoder: Graph Transformer blocks ───────────────────
        n_enc = config.get('num_encoder_blocks', 4)
        _no_graph_bias = config.get('no_graph_bias', False)
        self.encoder_blocks = nn.ModuleList([
            ChainAwareGraphTransformerBlock(
                D, nhead=4, dim_feedforward=1024, dropout=0.1,
                num_edge_types=num_edge_types, use_chain_bias=self.use_chain_bias,
                no_graph_bias=_no_graph_bias,
            )
            for _ in range(n_enc)
        ])

        # ── Part Pooling (J → K) ─────────────────────────────────
        _compute_div = config.get('weights', {}).get('diversity', 0.0) > 0
        self.compute_attn_sup = config.get('weights', {}).get('attn_sup', 0.0) > 0
        self.part_pool = PartPoolingAttention(
            d_model=D, num_parts=K, nhead=4, dim_feedforward=1024, dropout=0.1,
            compute_diversity=_compute_div)
        self.part_pool.compute_attn_sup = self.compute_attn_sup
        self.pre_vq_norm = nn.LayerNorm(D)

        # ── Apply deferred CLIP part query init ───────────────
        if self._clip_part_init_path and os.path.exists(self._clip_part_init_path):
            self._init_part_queries_from_clip(self._clip_part_init_path, D, K)

        # ── Vector Quantizer ────────────────────────────────────
        vq_kwargs = dict(
            use_ema=config.get('use_ema', True),
            reset_interval=config.get('reset_interval', 100),
            reset_threshold=config.get('reset_threshold', 1.0),
            sample_temp=config.get('vq_sample_temp', 0.0),  # 0=argmin, 0.5=mogents-style gumbel
        )
        if self.use_rvq:
            # Optional: use MogentsRVQ (gumbel + per-step dead-code reset) for the
            # main 2D VQ, matching mogents's quantizer2d. Matches what Branch1D
            # already supports via branch_1d_use_mogents_vq.
            if config.get('use_mogents_vq', False):
                MogentsRVQ = _unsupported('model.mogents_vq_port')
                self.vq = MogentsRVQ(
                    codebook_size=CB, codebook_dim=D,
                    num_quantizers=R,
                    quantize_dropout_prob=config.get('quantize_dropout_prob', 0.5),
                    quantize_dropout_cutoff_index=0,
                    mu=config.get('mogents_vq_mu', 0.99),
                    sample_temp=config.get('mogents_vq_sample_temp', 0.5),
                )
            else:
                self.vq = ResidualVectorQuantizer(
                    codebook_size=CB, codebook_dim=D, num_quantizers=R,
                    quantize_dropout_prob=config.get('quantize_dropout_prob', 0.5),
                    normalize_input=config.get('rvq_normalize_input', True),
                    data_driven_init=config.get('rvq_data_driven_init', False),
                    euclidean_assign=config.get('rvq_euclidean_assign', False),
                    **vq_kwargs,
                )
        else:
            self.vq = VectorQuantizer(
                codebook_size=CB, codebook_dim=D,
                normalize=True, **vq_kwargs,
            )
            self.num_quantizers = 1

        # ── Optional: MoGenTS-style linear_merge (early latent fusion over K parts)
        # When enabled, applies a per-timestep nn.Linear(K*D, K*D) right after VQ,
        # before the post-VQ transformer and part_expand. Matches MoGenTS's
        # quantizer2d.linear_merge which mixes per-joint tokens at latent level
        # so the decoder sees cross-part-mixed features. Reduces the part-fragmentation
        # that causes L0 FID to be high.
        self.use_mogents_fusion = config.get('use_mogents_fusion', False)
        if self.use_mogents_fusion:
            self.part_merge = nn.Linear(K * D, K * D)
            # Zero-init: at start merged=0, so z_q = z_q + 0 = z_q (identity).
            # Training learns the cross-part mixing as a delta (LoRA/adapter pattern).
            nn.init.zeros_(self.part_merge.weight)
            nn.init.zeros_(self.part_merge.bias)

        # ── Post-VQ Part Transformer (symmetric) ────────────────
        self.post_vq_transformer = LightweightPartTransformer(
            d_model=D, nhead=4, dim_feedforward=1024, dropout=0.1)

        # ── Foot-plan condition on the LEG part tokens (P-A) ────
        # Zero-init residual, so an untrained model is bit-identical to one built without it and a
        # checkpoint that predates the flag still loads. Off unless the config asks for it.
        self.use_plan_cond = config.get('use_plan_cond', False)
        if self.use_plan_cond:
            PlanCondition, LEG_PARTS = _unsupported('model.plan_cond')
            _lp = tuple(config.get('plan_leg_parts', LEG_PARTS))
            if max(_lp) >= K:
                raise ValueError(f'plan_leg_parts {_lp} out of range for num_parts={K}')
            self.plan_cond = PlanCondition(D, parts=_lp)

        # ── The COMPILED foot condition on the LEG part tokens (Step 1b) ────
        # A THIRD instance of the same vehicle, and deliberately not a mode of `plan_cond`: the two
        # carry different quantities on the same tokens -- `plan_cond` takes the SEMANTIC plan
        # (mode, R*, active, stick) while this takes it already COMPILED against a prescribed root
        # into the body frame. They are alternatives, not layers, and a config asking for both on the
        # same tokens is a configuration error rather than an ensemble.
        self.use_foot_cond = config.get('use_foot_cond', False)
        if self.use_foot_cond:
            FootCondition, LEG_PARTS = _unsupported('model.plan_cond')
            _fp = tuple(config.get('plan_leg_parts', LEG_PARTS))
            if max(_fp) >= K:
                raise ValueError(f'plan_leg_parts {_fp} out of range for num_parts={K}')
            if self.use_plan_cond:
                raise ValueError('use_plan_cond and use_foot_cond both set on parts '
                                 f'{_fp}: they are two encodings of the same plan on the same '
                                 'tokens, so running both makes neither attributable')
            self.foot_cond = FootCondition(D, parts=_fp,
                                           temporal=bool(config.get('foot_cond_temporal', True)))

        # ── The HAND plan on the ARM part tokens. A SECOND instance of the same module, not a
        # widened one: the two plans are different quantities on disjoint tokens, and sharing an
        # encoder between them would let the foot condition leak into the arms. Zero-init like the
        # first, so building it changes nothing until it is trained.
        self.use_hand_cond = config.get('use_hand_cond', False)
        if self.use_hand_cond:
            PlanCondition, HAND_C, HAND_C_EXT, ARM_PARTS = _unsupported('model.plan_cond')
            _ap = tuple(config.get('plan_arm_parts', ARM_PARTS))
            if max(_ap) >= K:
                raise ValueError(f'plan_arm_parts {_ap} out of range for num_parts={K}')
            # `hand_body_frame` appends the composed grip point in the BODY frame. It adds no
            # information -- every input is already present -- so it tests whether the composition is
            # what the model was failing to learn, not whether it has enough to go on.
            self.hand_body_frame = bool(config.get('hand_body_frame', False))
            self.hand_cond = PlanCondition(
                D, in_ch=(HAND_C_EXT if self.hand_body_frame else HAND_C), parts=_ap)

        # ── Part-to-Joint Expansion (K → J) ─────────────────────
        use_cls = False  # cls_out only existed with completion encoder (removed)
        self.use_cls_in_expand = use_cls
        self.part_expand = PartToJointExpansion(
            d_model=D, nhead=4, dropout=0.1,
            use_cls=use_cls, cls_dim=512)

        # ── Decoder: Graph Transformer blocks ───────────────────
        n_dec = config.get('num_decoder_blocks', 4)
        self.decoder_blocks = nn.ModuleList([
            ChainAwareGraphTransformerBlock(
                D, nhead=4, dim_feedforward=1024, dropout=0.1,
                num_edge_types=num_edge_types, use_chain_bias=self.use_chain_bias,
                no_graph_bias=_no_graph_bias,
            )
            for _ in range(n_dec)
        ])

        # ── Output heads ─────────────────────────────────────────
        if self.feature_mode == 'h3d_263':
            # Single 12-dim head covers [pos(3), rot6d(6), vel(3)] per joint.
            self.feat_head = nn.Linear(D, 12)
            # Root-extra head only when NOT using mogents-aligned fusion.
            # In mogents-aligned mode, root (y/vx/vz/ω) and foot contacts are
            # exclusively produced by the 1D branch → linear_out, so the 2D
            # branch should not try to predict them (was causing redundancy +
            # dragging down L0 FID).
            _skip_root_head = config.get('use_mogents_aligned_fusion', False) \
                              and config.get('use_1d_branch', False)
            if _skip_root_head:
                self.root_extra_head = None
            else:
                self.root_extra_head = nn.Linear(D, 8)
        else:
            if not self.position_only:
                self.rot_head = nn.Linear(D, 6)
            if not self.only_rotation:
                self.pos_head = nn.Linear(D, 3)

        # ── Optional per-joint foot-contact logits head ──────────
        # Stance prediction companion of the world-frame foot loss: the model
        # declares its own contact so downstream (flow / render foot-lock) can
        # consume a generation-side stance signal instead of demo timing.
        self.use_contact_head = config.get('use_contact_head', False)
        if self.use_contact_head:
            self.contact_head = nn.Linear(D, 1)

        # ── Optional root translation head ──────────────────────
        # Predicts (T, 6) = [pos(3), vel(3)] from post-VQ K-part features.
        # Disabled by default (use_trans_head=False) for backward compat.
        self.use_trans_head = config.get('use_trans_head', False)
        if self.use_trans_head:
            self.trans_head = RootTransHead(
                d_model=D, K=K, n_heads=4,
                T_factor=2 ** self.down_t,
                hidden=config.get('trans_head_hidden', 128),
            )

        # ── Independent ROOT TOKEN (K+1 latent; encodes root_vel, cross-attends skeleton) ─
        # Adds a dedicated global-root token so the flow can GENERATE root as its own DOF
        # (not derived from body). Produces trans_pred via RootDecodeHead. Off by default.
        self.use_root_token = config.get('use_root_token', False)
        # Root representation VERSION (model/root_token_v1.py). 'velocity3_legacy' = the original token:
        # root_vel(T,3) in, [pos3,vel3] out, no root -> silently K tokens. 'fixed_xy_height_v1' = per-frame
        # [dx,dy,height] (training-only normalisation in config['root_norm'], kept as buffers), root REQUIRED.
        # Same input width, NOT checkpoint-compatible. Body parts stay K; the root is slot K of K+1 tokens.
        self.root_schema = config.get('root_schema') or ('velocity3_legacy' if self.use_root_token else None)
        self.num_body_parts = K
        self.num_tokens = K + (1 if self.use_root_token else 0)
        if not self.use_root_token and self.root_schema is not None:
            raise ValueError(f"root_schema={self.root_schema!r} requires use_root_token=True")
        if self.use_root_token:
            _root_out = 6
            if self.root_schema == 'fixed_xy_height_v1':
                from .root_token import check_root_norm
                _rn = check_root_norm(config.get('root_norm'))
                self.register_buffer('root_feat_mean', torch.tensor(_rn['mean'], dtype=torch.float32))
                self.register_buffer('root_feat_std', torch.tensor(_rn['std'], dtype=torch.float32))
                _root_out = 3
            elif self.root_schema != 'velocity3_legacy':
                raise ValueError(f'unknown root_schema {self.root_schema!r}')
            self.root_token_enc = RootTokenEncoder(D, self.down_t, hidden=config.get('trans_head_hidden', 128))
            _up = config.get('root_head_upsample', 'convT')
            if _up != 'convT' and self.root_schema != 'fixed_xy_height_v1':
                raise ValueError('root_head_upsample is only wired for root_schema fixed_xy_height_v1')
            self.root_decode_head = RootDecodeHead(D, 2 ** self.down_t, hidden=config.get('trans_head_hidden', 128),
                                                   out_dim=_root_out, upsample=_up)
            # Optional root rest-height prior: the root head has no
            # rig information, so the absolute height must be coded in the quantised root token. ``root_rest_prior`` adds
            # w * (rest_h - mean_h) / std_h to the decoded NORMALISED height, rest_h = -min_j tpose[j, z] over real joints
            # (bind pose, a rig input), w one scalar initialised to 0 (a warm start is exactly the old model).
            self.root_rest_prior = bool(config.get('root_rest_prior')) and self.root_schema == 'fixed_xy_height_v1'
            # Optional root depth dropout: with this probability per training forward, the ROOT slot alone keeps only its
            # first d RVQ levels (d ~ U{1..R-1}) while the body keeps all, so the decoder also learns the root-truncated
            # condition (it never occurred in training: quantize dropout truncates all slots together). 0 = off.
            self.root_slot_drop_prob = float(config.get('root_slot_drop_prob', 0.0) or 0.0)
            if self.root_rest_prior:
                # Optional ``root_rest_init`` (default 0) and ``root_rest_trainable``
                # (default True). A FIXED prior at the train-fitted slope makes the root token code only the residual height.
                self.root_rest_w = nn.Parameter(torch.full((1,), float(config.get('root_rest_init', 0.0))),
                                                requires_grad=bool(config.get('root_rest_trainable', True)))

        # ── Optional global branch (1D RVQ on root+foot, h3d_263 only) ─
        # Separate codebook for global trajectory features. When enabled,
        # supersedes root_extra_head for the 8-dim global channels. Only
        # instantiated when feature_mode='h3d_263' AND use_global_branch=True.
        self.use_global_branch = (self.feature_mode == 'h3d_263'
                                   and config.get('use_global_branch', False))
        if self.use_global_branch:
            self.global_branch_mode = config.get('global_branch_mode', 'isolated')
            # How much to scale the global VQ commitment loss before folding into total.
            # For full_263 mode, set to ~0.1-0.2 to avoid overwhelming main VQ gradient.
            self.global_vq_scale = config.get('global_vq_scale', 1.0)
            # For joint_ctx / cross_attn: need to know joint_ctx_dim = D (latent_dim)
            self.global_branch = GlobalBranch(
                d_in=8,
                d_latent=config.get('global_latent_dim', 128),
                down_t=self.down_t,
                codebook_size=config.get('global_codebook_size', 512),
                num_quantizers=config.get('global_num_quantizers', 2),
                quantize_dropout_prob=config.get('quantize_dropout_prob', 0.2),
                use_ema=config.get('use_ema', True),
                reset_interval=config.get('reset_interval', 500),
                reset_threshold=config.get('reset_threshold', 0.1),
                upsample_conv=config.get('use_upsample_conv', True),
                mode=self.global_branch_mode,
                joint_ctx_dim=D,   # D from joint_pool mean
                joint_ctx_project=config.get('global_joint_ctx_project', 64),
            )

        # ── Optional 1D branch (MoMask-style conv VQ-VAE on raw 263, h3d_263 only) ─
        # Parallel branch that tokenizes the full 263-D HumanML3D feature vector
        # via 1D convolutions, then fuses with the 2D Part-VQ output. Captures
        # root trajectory channels that the per-joint Part-VQ struggles with.
        self.use_1d_branch = (self.feature_mode == 'h3d_263'
                              and config.get('use_1d_branch', False))
        # Mogents-aligned fusion: drop root_extra_head on 2D branch; 2D branch only
        # outputs per-joint jmotion (22*12=264). fusion_linear accepts concat of
        # 1D 263 + 2D 264 = 527 input and maps to 263. Matches mogents's linear_out.
        # Kept as a flag so OXL (use_1d_branch=False anyway) is not affected.
        self.use_mogents_aligned_fusion = bool(
            self.use_1d_branch and config.get('use_mogents_aligned_fusion', False))
        if self.use_1d_branch:
            self.branch_1d = Branch1D(
                input_dim=263,
                code_dim=config.get('branch_1d_code_dim', 512),
                nb_code=config.get('branch_1d_code_size', config.get('codebook_size', 512)),
                num_quantizers=config.get('branch_1d_num_quantizers', 6),
                down_t=config.get('branch_1d_down_t', 2),
                stride_t=config.get('branch_1d_stride_t', 2),
                width=512, depth=3, dilation_growth_rate=3,
                quantize_dropout_prob=config.get('quantize_dropout_prob', 0.2),
                use_ema=config.get('use_ema', True),
                normalize_input=config.get('rvq_normalize_input', True),
                data_driven_init=config.get('rvq_data_driven_init', False),
                euclidean_assign=config.get('rvq_euclidean_assign', False),
                reset_interval=config.get('reset_interval', 500),
                reset_threshold=config.get('reset_threshold', 0.1),
                use_mogents_vq=config.get('branch_1d_use_mogents_vq', False),
                mogents_vq_mu=config.get('branch_1d_mogents_vq_mu', 0.99),
                mogents_vq_sample_temp=config.get('branch_1d_mogents_vq_sample_temp', 0.5),
            )
            if self.use_mogents_aligned_fusion:
                # mogents-style: concat(1D 263, 2D per-joint 22*12=264) → 263
                self.fusion_linear = nn.Linear(263 + 22 * 12, 263)
            else:
                self.fusion_linear = nn.Linear(263 * 2, 263)
            self.branch_1d_vq_scale = config.get('branch_1d_vq_scale', 1.0)

        # ── SplitRootRVQ: the root slot gets its OWN RVQ codebooks ──
        # 'shared' (default, every older checkpoint): one RVQ quantizes all K+1 slots. 'independent': body slots keep
        # self.vq, the root slot uses a second RVQ of the same depth/size. Built LAST, so a shared/legacy model is
        # constructed with exactly the old parameters and RNG sequence.
        self.root_codebook = str(config.get('root_codebook', 'shared'))
        if self.root_codebook not in ('shared', 'independent'):
            raise ValueError(f'unknown root_codebook {self.root_codebook!r}')
        if self.root_codebook == 'independent':
            if not (self.use_root_token and self.root_schema == 'fixed_xy_height_v1' and self.use_rvq
                    and isinstance(self.vq, ResidualVectorQuantizer) and not self.continuous):
                raise ValueError('root_codebook=independent needs use_root_token + root_schema fixed_xy_height_v1 + '
                                 'the plain ResidualVectorQuantizer (use_mogents_vq off, not continuous)')
            from .root_token import SplitRootRVQ
            _root_vq = ResidualVectorQuantizer(
                codebook_size=CB, codebook_dim=D, num_quantizers=R,
                quantize_dropout_prob=config.get('quantize_dropout_prob', 0.5),
                normalize_input=config.get('rvq_normalize_input', True),
                data_driven_init=config.get('rvq_data_driven_init', False),
                euclidean_assign=config.get('rvq_euclidean_assign', False),
                use_ema=config.get('use_ema', True), reset_interval=config.get('reset_interval', 100),
                reset_threshold=config.get('reset_threshold', 1.0), sample_temp=config.get('vq_sample_temp', 0.0))
            self.vq = SplitRootRVQ(self.vq, _root_vq, K)

    # ────────────────────────────────────────────────────────────
    # Internal helpers
    # ────────────────────────────────────────────────────────────

    def _encode_skeleton(self, tpose, name_embs=None):
        """Encode skeleton topology into per-joint embeddings (B, J, D)."""
        tpose_emb = self.tpose_mlp(tpose)                # (B, J, D)
        if name_embs is not None:
            tpose_emb = tpose_emb + self.name_proj(name_embs)
        return tpose_emb, None  # no cls_out

    def _root_token_input(self, T, root_vel=None, root_feat=None, root_valid=None):
        """(B,T,3) input of root_token_enc for the configured root schema, or None = no root token.
        velocity3_legacy: root_vel[:, :T] when given (unchanged legacy behaviour, incl. the silent K-token path).
        fixed_xy_height_v1: normalised [dx,dy,h], zero at invalid entries; REQUIRED (raises if missing)."""
        if not self.use_root_token:
            return None
        if self.root_schema == 'fixed_xy_height_v1':
            if root_feat is None or root_valid is None:
                raise ValueError('fixed_xy_height_v1: root_feat (B,T,3) and root_valid (B,T,3) are required; '
                                 'no silent body-only fallback')
            from .root_token import normalise
            return normalise(root_feat[:, :T], root_valid[:, :T], self.root_feat_mean, self.root_feat_std)
        return None if root_vel is None else root_vel[:, :T]

    def _root_head(self, tok, tpose, joint_mask):
        """root_decode_head(tok); with the opt-in root_rest_prior plus the rig rest-height prior on the height
        channel. Without the flag this is exactly root_decode_head(tok)."""
        out = self.root_decode_head(tok)
        if getattr(self, 'root_rest_prior', False):
            z = tpose[..., 2].float()
            if joint_mask is not None:
                z = z.masked_fill(joint_mask, float('inf'))
            pn = (-z.min(-1).values - self.root_feat_mean[2]) / self.root_feat_std[2]                  # (B,)
            h = out[..., 2] + self.root_rest_w.to(out.dtype) * pn.to(out.dtype)[:, None]
            out = torch.cat([out[..., :2], h.unsqueeze(-1)], dim=-1)
        return out

    def root_output(self, root_head_out):
        """Root-head output -> dict. fixed_xy_height_v1: 'feat' = de-normalised [dx,dy,h] (decode the path with
        model.root_token_v1.decode_root_path); legacy: 'trans_pred' = [pos3,vel3] as trained."""
        if root_head_out is None:
            return None
        if self.root_schema == 'fixed_xy_height_v1':
            from .root_token import denormalise
            return dict(schema=self.root_schema, feat_norm=root_head_out,
                        feat=denormalise(root_head_out, self.root_feat_mean, self.root_feat_std))
        return dict(schema=self.root_schema, trans_pred=root_head_out)

    def _init_part_queries_from_clip(self, skeleton_json_path, D, K):
        """Initialize part_queries from mean CLIP embeddings of each body part."""
        import json
        try:
            clip_module = _unsupported('clip part-query initialisation')
            skel = json.load(open(skeleton_json_path))
            part_groups = skel['part_groups']
            joint_names = skel['joint_names']

            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            clip_model, _ = clip_module.load('ViT-B/32', device=device)
            clip_model.eval()

            part_embs = []
            for pi, (pname, indices) in enumerate(part_groups.items()):
                names = [joint_names[i] for i in indices]
                # Clean names for CLIP
                clean = [n.replace('Left', 'Left ').replace('Right', 'Right ')
                         .replace('UpperArm', 'Upper Arm').replace('ForeArm', 'Fore Arm')
                         .replace('UpperLeg', 'Upper Leg')
                         for n in names]
                tokens = clip_module.tokenize(clean).to(device)
                with torch.no_grad():
                    embs = clip_model.encode_text(tokens).float()
                    embs = embs / embs.norm(dim=-1, keepdim=True)
                part_embs.append(embs.mean(0).cpu())  # (512,)

            # Pad to K parts (use random for "other" if K > n_parts)
            while len(part_embs) < K:
                part_embs.append(torch.randn(512) * 0.02)

            part_embs = torch.stack(part_embs[:K])  # (K, 512)

            # Project to D dimensions using a simple linear projection
            # (can't use name_proj as it may not exist)
            proj = nn.Linear(512, D, bias=False)
            with torch.no_grad():
                init_queries = proj(part_embs)  # (K, D)
            self.part_pool.part_queries.data.copy_(init_queries * 0.02)
            print(f'[PartVQVAE] Initialized part_queries from CLIP ({skeleton_json_path})')

            del clip_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f'[PartVQVAE] CLIP part init failed: {e}, using random init')

    @staticmethod
    def build_part_semantic_bias(part_labels, K, device):
        """
        Build a (B, K, J) bias matrix from part_labels (B, J) int8.
        part_labels[b, j] ∈ {0..K-1} means joint j should attend to part k.
        part_labels[b, j] = -1 or K means unknown → bias = 0.
        """
        B, J = part_labels.shape
        bias = torch.zeros(B, K, J, device=device)
        for k in range(K):
            mask = (part_labels == k)  # (B, J)
            bias[:, k, :] += mask.float()
        return bias  # (B, K, J): 1.0 where joint j → part k, 0 elsewhere

    def _add_conditions(self, x, tpose_emb, tpose_pe=None):
        """Add tpose_emb + optional tpose_pe to x via broadcast over T."""
        x = x + tpose_emb.unsqueeze(1)
        if tpose_pe is not None:
            x = x + tpose_pe.unsqueeze(1)  # (B, 1, J, D) broadcast over T
        return x

    def _temporal_pe(self, T, B, device):
        t = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        return create_sin_embedding(t, self.latent_dim).unsqueeze(2)  # (B,T,1,D)

    # ────────────────────────────────────────────────────────────
    # Per-state spatial featurizer (for NRDF-SAMoR distance field)
    # ────────────────────────────────────────────────────────────

    def encode_pose(self,
                    rot_6d,         # (B, J, 6)  per-joint 6D rotation of current state
                    fk_pos,         # (B, J, 3)  per-joint FK position (root-relative)
                    tpose,          # (B, J, 3)  constant T-pose joint positions
                    graph_dist,     # (B, J, J)  int
                    edge_type,      # (B, J, J)  int
                    same_chain,     # (B, J, J)  int ∈ {0,1}
                    joint_mask=None,    # (B, J) bool, True = padded
                    name_embs=None,     # (B, J, 512) CLIP, None for unknown
                    part_labels=None,   # (B, J) int8 ∈ {0..K-1} or -1, for L_attn
                    ):
        """
        Spatial-only per-state featurizer for NRDF/NRMF-style distance-field tasks.

        Drops the temporal path of ChainAwareGraphTransformerBlock (no T axis).
        Reuses trained: motion_proj, _encode_skeleton, encoder_blocks.spatial_attn,
        encoder_blocks.{norm1, ff, norm3}, part_pool, and (optionally) part_name_proj,
        part_bias_strength, tpose_pe.
        Does NOT use: temporal_attn / norm2, temporal_encoder, VQ, decoder, output heads.

        Velocity is zero-padded (static frame). For the default 'unified' feature_mode
        (motion_dim_in=12 = rot6d + rel_pos + vel), motion_feat = [rot_6d, fk_pos, 0].

        Returns
        -------
        parts          : (B, K, D)  K = num_parts part tokens (post part_pool, pre-VQ)
        attn_sup_loss  : scalar Tensor (0.0 if not requested / no part_labels)
        """
        B, J, _ = rot_6d.shape
        device = rot_6d.device
        K = self.num_parts

        # ── 1. Build per-joint motion features matching motion_proj input dim ──
        if self.motion_dim_in == 12 and self.feature_mode == 'h3d_263':
            motion_feat = torch.cat(
                [fk_pos, rot_6d, torch.zeros_like(fk_pos)], dim=-1)
        elif self.motion_dim_in == 12:
            # unified: [rot6d(6), rel_pos(3), vel(3)]
            motion_feat = torch.cat(
                [rot_6d, fk_pos, torch.zeros_like(fk_pos)], dim=-1)
        elif self.motion_dim_in == 6 and self.only_rotation:
            motion_feat = rot_6d
        elif self.motion_dim_in == 6 and self.position_only:
            # [rel_pos(3), vel(3)]
            motion_feat = torch.cat([fk_pos, torch.zeros_like(fk_pos)], dim=-1)
        else:
            raise ValueError(
                f"encode_pose: unsupported motion_dim_in={self.motion_dim_in} "
                f"(only_rotation={self.only_rotation}, "
                f"position_only={self.position_only}, "
                f"feature_mode={self.feature_mode})")

        x = self.motion_proj(motion_feat)                       # (B, J, D)

        # ── 2. Skeleton condition + optional tpose Fourier PE ──
        tpose_emb, _ = self._encode_skeleton(tpose, name_embs)  # (B, J, D)
        tpose_pe = self.tpose_pe(tpose) if self.use_tpose_pe else None
        x = x + tpose_emb

        if joint_mask is not None:
            x = x.masked_fill(joint_mask.unsqueeze(-1), 0.0)

        # ── 3. Part attention bias (optional; mirrors full forward 1364-1380) ──
        name_bias = None
        if self.use_part_name_bias and name_embs is not None:
            name_feat = self.part_name_proj(name_embs)            # (B, J, D)
            pq = self.part_pool.part_queries                      # (K, D)
            name_bias = torch.einsum('bjd,kd->bkj', name_feat, pq) * 0.1
        if self.use_part_semantic_bias and part_labels is not None:
            sem_bias = self.build_part_semantic_bias(part_labels, K, device)
            sem_bias = sem_bias * self.part_bias_strength[None, :, None]
            name_bias = sem_bias if name_bias is None else name_bias + sem_bias

        # ── 4. Encoder blocks — spatial-only (drop temporal_attn + norm2) ──
        for blk in self.encoder_blocks:
            if tpose_pe is not None:
                x = x + tpose_pe
            sp_out = blk.spatial_attn(x, graph_dist, edge_type,
                                      same_chain, joint_mask)
            x = blk.norm1(x + blk.dropout(sp_out))
            # NOTE: temporal_attn + norm2 omitted for single-frame use; norm2/temporal_attn
            # weights from a warm-start ckpt are simply unused here.
            x = blk.norm3(x + blk.ff(x))
            if joint_mask is not None:
                x = x.masked_fill(joint_mask.unsqueeze(-1), 0.0)

        # ── 5. Part pooling J → K (PartPoolingAttention runs at BT=B for T=1) ──
        parts = self.part_pool(x, joint_mask, name_bias=name_bias)  # (B, K, D)

        # ── 6. Attention supervision loss (CE on joint→part assignment) ──
        attn_sup_loss = torch.tensor(0.0, device=device)
        if self.compute_attn_sup and part_labels is not None:
            attn_w = self.part_pool._last_attn          # (B, K, J)
            if attn_w is not None:
                target = torch.zeros(B, K, J, device=device)
                for k_idx in range(K):
                    target[:, k_idx, :] = (part_labels == k_idx).float()
                target = target / (target.sum(dim=-1, keepdim=True) + 1e-8)
                known = (part_labels >= 0) & (part_labels < K)
                if known.any():
                    log_attn = torch.log(attn_w + 1e-8)
                    ce = -(target * log_attn).sum(dim=-1)   # (B, K)
                    attn_sup_loss = ce.mean()

        return parts, attn_sup_loss

    # ────────────────────────────────────────────────────────────
    # Forward
    # ────────────────────────────────────────────────────────────

    def forward(self, motion, tpose, graph_dist, edge_type,
                same_chain, joint_mask,
                name_embs=None, name_known=None,
                seq_len=None, part_labels=None,
                surface=None, root_extra=None, feat_263=None,
                root_vel=None, force_l0_only=False, seg_parent=None, plan=None, hand_plan=None,
                foot_cond=None, root_feat=None, root_valid=None):
        """
        root_vel    : (B, T, 3) legacy root token input (root_schema velocity3_legacy)
        root_feat   : (B, T, 3) [dx,dy,height] + root_valid (B,T,3) bool (root_schema fixed_xy_height_v1);
                      trans_pred is then the NORMALISED root-head output (B,T,3) -> self.root_output()
        motion      : (B, T, J, motion_dim)
        tpose       : (B, J, 3)
        graph_dist  : (B, J, J)
        edge_type   : (B, J, J)
        same_chain  : (B, J, J)  int ∈ {0,1}
        joint_mask  : (B, J)     True = padding
        surface     : (B, N, 6)  point cloud xyz+normals   [optional]
        name_embs   : (B, J, 512) CLIP joint name embeddings [optional]
        name_known  : (B, J)     bool  [optional]
        seq_len     : (B,) int   optional — real frame count per clip
        part_labels : (B, J) int8  optional — semantic part index per joint (0-7, -1=unknown)
        root_extra  : (B, T, 8) optional — h3d_263 global channels (only used when use_global_branch=True)

        Returns:
            pred_rot        (B, T, J, 6)
            pred_pos        (B, T, J, 3)  or None
            vq_loss         scalar
            indices         (B, T/4, K, R)
            latent_smooth   scalar
            entropy_loss    scalar
        """
        B, T, J, _ = motion.shape
        device = motion.device
        K = self.num_parts

        # ── Static skeleton encoding ─────────────────────────────
        tpose_emb, cls_out = self._encode_skeleton(tpose, name_embs)

        # ── Tpose Fourier PE (optional) ──────────────────────────
        tpose_pe = self.tpose_pe(tpose) if self.use_tpose_pe else None

        # ── Part attention bias (optional) ─────────────────────────
        name_bias = None
        # Method 1: CLIP name similarity bias
        if self.use_part_name_bias and name_embs is not None:
            name_feat = self.part_name_proj(name_embs)  # (B, J, D)
            pq = self.part_pool.part_queries              # (K, D)
            name_bias = torch.einsum('bjd,kd->bkj', name_feat, pq) * 0.1  # (B, K, J)

        # Method 2: Semantic part label bias (structured, from canonical names)
        if self.use_part_semantic_bias and part_labels is not None:
            sem_bias = self.build_part_semantic_bias(
                part_labels, K, device)  # (B, K, J): 1 where match, 0 elsewhere
            # Scale by learnable per-part strength
            sem_bias = sem_bias * self.part_bias_strength[None, :, None]  # (B, K, J)
            if name_bias is not None:
                name_bias = name_bias + sem_bias
            else:
                name_bias = sem_bias

        # ── Motion projection + temporal downsample ──────────────
        x = self.motion_proj(motion)                    # (B,T,J,D)
        x = self.temporal_encoder(x)                    # (B,T/4,J,D)
        T_down = x.shape[1]

        # ── Inject conditions ────────────────────────────────────
        x = self._add_conditions(x, tpose_emb, tpose_pe)
        x = x + self._temporal_pe(T_down, B, device)

        if joint_mask is not None:
            x = x.masked_fill(joint_mask.unsqueeze(1).unsqueeze(-1), 0.0)

        # ── Encoder Graph Transformer blocks ─────────────────────
        for blk in self.encoder_blocks:
            # Re-inject tpose PE at each layer (persistent spatial awareness)
            if tpose_pe is not None:
                x = x + tpose_pe.unsqueeze(1)
            x = blk(x, graph_dist, edge_type, same_chain, joint_mask)
        # x: (B, T_down, J, D)
        x_post_enc = x   # saved for global_branch cross_attn mode

        # ── Part Pooling: J → K ──────────────────────────────────
        x_flat = rearrange(x, 'b t j d -> (b t) j d')
        jm_flat = joint_mask.unsqueeze(1).expand(-1, T_down, -1).reshape(
            B * T_down, J) if joint_mask is not None else None

        # Expand name_bias to (B*T_down, K, J) if available
        nb_flat = None
        if name_bias is not None:
            nb_flat = name_bias.unsqueeze(1).expand(-1, T_down, -1, -1).reshape(
                B * T_down, K, J)

        parts = self.part_pool(x_flat, jm_flat, name_bias=nb_flat)  # (B*T_down, K, D)
        diversity_loss = self.part_pool._last_diversity_loss

        # ── Attention supervision loss (optional) ────────────────
        attn_sup_loss = torch.tensor(0.0, device=device)
        if self.compute_attn_sup and part_labels is not None:
            attn_w = self.part_pool._last_attn           # (B*T_down, K, J)
            if attn_w is not None:
                # Build target distribution: part k → joints with label k
                target = torch.zeros(B, K, J, device=device)
                for k_idx in range(K):
                    target[:, k_idx, :] = (part_labels == k_idx).float()
                target = target / (target.sum(dim=-1, keepdim=True) + 1e-8)

                # Only supervise if any known labels exist
                known = (part_labels >= 0) & (part_labels < K)  # (B, J)
                if known.any():
                    target_flat = target.unsqueeze(1).expand(
                        -1, T_down, -1, -1).reshape(B * T_down, K, J)
                    log_attn = torch.log(attn_w + 1e-8)
                    ce = -(target_flat * log_attn).sum(dim=-1)   # (BT, K)
                    attn_sup_loss = ce.mean()

        # ── Unbranched-segment attention consistency (label-free) ─
        # Joints between two branch points (parent has exactly 1 child) belong to the
        # same functional group: pull p(part|joint) toward p(part|segment-parent).
        # Complements attn_sup on joints WITHOUT name labels (OXL exotic skeletons).
        self._last_seg_cons = torch.tensor(0.0, device=device)
        if seg_parent is not None:
            attn_w2 = self.part_pool._last_attn                  # (B*T_down, K, J)
            if attn_w2 is not None:
                p_dist = attn_w2 / (attn_w2.sum(dim=1, keepdim=True) + 1e-8)
                p_dist = rearrange(p_dist, '(b t) k j -> b t j k', b=B, t=T_down)
                sp = seg_parent.clamp(min=0)                     # (B, J)
                pp = torch.gather(p_dist, 2,
                                  sp[:, None, :, None].expand(-1, T_down, -1, K))
                vm = (seg_parent >= 0).float()[:, None, :]       # (B,1,J)
                kl = (p_dist.clamp_min(1e-8).log()
                      - pp.clamp_min(1e-8).log()).mul(p_dist).sum(-1)   # (B,T,J)
                self._last_seg_cons = (kl * vm).sum() / (vm.sum() * T_down + 1e-6)

        parts = rearrange(parts, '(b t) k d -> b t k d', b=B, t=T_down)

        # ── Append independent ROOT TOKEN (K -> K+1) ──────────────
        _root_in = self._root_token_input(T, root_vel, root_feat, root_valid)
        if _root_in is not None:
            root_tok = self.root_token_enc(_root_in, tpose_emb, joint_mask)          # (B,T_down,D)
            parts = torch.cat([parts, root_tok.unsqueeze(2)], dim=2)                 # (B,T_down,K+1,D)

        parts = self.pre_vq_norm(parts)

        # ── Build VQ padding mask from seq_len ────────────────────
        # Sized from the ACTUAL token count (K, or K+1 with the root token): sizing it from K made every
        # discrete root-token forward with seq_len fail (root_interface/discrete_root_probe.json).
        if seq_len is not None:
            t_idx = torch.arange(T_down, device=device).unsqueeze(0)   # (1, T_down)
            frame_valid = (t_idx * (2 ** self.down_t)) < seq_len.to(device).unsqueeze(1)  # (B, T_down)
            vq_pad = ~frame_valid.unsqueeze(2).expand(-1, -1, parts.shape[2])   # (B, T_down, K[+1]) True=pad
        else:
            vq_pad = None

        # ── VQ (or continuous bypass for the EE-transfer AE variant) ──
        if self.continuous:
            z_q = parts                                            # no quantization
            vq_loss = torch.zeros((), device=parts.device)
            entropy_loss = torch.zeros((), device=parts.device)
            indices = torch.zeros(parts.shape[0], parts.shape[1], parts.shape[2], 1,
                                  dtype=torch.long, device=parts.device)
        elif self.use_rvq:
            _force_idx = 0 if force_l0_only else -1
            _vqkw = {}
            if (self.training and getattr(self, 'root_slot_drop_prob', 0.0) > 0 and parts.shape[2] == self.num_parts + 1
                    and not force_l0_only):
                import random as _rnd
                if _rnd.random() < self.root_slot_drop_prob:
                    if getattr(self, 'use_mogents_vq', False) or not hasattr(self.vq, 'quantizers'):
                        raise ValueError('root_slot_drop_prob is wired for ResidualVectorQuantizer only')
                    _d = _rnd.randrange(1, self.num_quantizers)
                    _sk = torch.ones(self.num_quantizers, parts.shape[2], device=parts.device)
                    _sk[_d:, self.num_parts] = 0.0
                    _vqkw = dict(slot_keep=_sk)
            z_q, vq_loss, indices, entropy_loss = self.vq(parts, vq_pad, force_dropout_index=_force_idx, **_vqkw)
        else:
            z_q, vq_loss, indices_flat, entropy_loss = self.vq(parts, vq_pad)
            indices = indices_flat.unsqueeze(-1)   # (B, T_down, K) → (B, T_down, K, 1)

        # ── Temporal latent smoothness loss ──────────────────────
        latent_smooth = (z_q[:, 1:] - z_q[:, :-1]).pow(2).mean()

        # ── MoGenTS-style early part-merge (H3D only; OXL keeps this off) ──
        # Applies Linear(K*D -> K*D) per-timestep to mix K part tokens at the
        # latent level BEFORE the decoder sees them. This lets L0 (per-part L0
        # tokens) jointly encode a globally-coordinated pose snapshot, instead
        # of requiring attention pooling in the decoder to reassemble parts.
        # Residual connection: z_q + part_merge(z_q) so init preserves VQ
        # features (random linear starts near-zero contribution); the merge
        # layer learns the cross-part delta rather than replacing the whole
        # representation. Prevents early-training destabilization.
        if self.use_mogents_fusion:
            Bz, Tz, Kz, Dz = z_q.shape
            merged = self.part_merge(z_q.reshape(Bz, Tz, Kz * Dz)).reshape(Bz, Tz, Kz, Dz)
            z_q = z_q + merged

        # ── Post-VQ Part Transformer ─────────────────────────────
        zq_flat = rearrange(z_q, 'b t k d -> (b t) k d')
        zq_flat = self.post_vq_transformer(zq_flat)

        # ── Root output: split the independent root token (K+1) -> trans_pred; keep body K for expand ─
        if self.use_root_token and z_q.shape[2] == K + 1:
            zq_bt = rearrange(zq_flat, '(b t) k d -> b t k d', b=B, t=T_down)
            trans_pred = self._root_head(zq_bt[:, :, K], tpose, joint_mask)          # root token (B,T_down,D) -> (B,T,6)
            zq_flat = rearrange(zq_bt[:, :, :K], 'b t k d -> (b t) k d')  # body K tokens for expansion
        elif self.use_trans_head:
            parts_post_vq = rearrange(zq_flat, '(b t) k d -> b t k d',
                                      b=B, t=T_down)
            trans_pred = self.trans_head(parts_post_vq)   # (B, T, 6)
        else:
            trans_pred = None

        # ── Part → Joint expansion: K → J ────────────────────────
        jid = tpose_emb.unsqueeze(1).expand(-1, T_down, -1, -1)
        jid = rearrange(jid, 'b t j d -> (b t) j d')

        # Expand cls_out to (B*T_down, 512) for PartToJointExpansion
        cls_bt = cls_out.unsqueeze(1).expand(-1, T_down, -1).reshape(
            B * T_down, -1) if cls_out is not None else None

        # THE PLAN ENTERS HERE, on the part tokens, immediately before the expansion -- the same
        # hook `decoder_ee_cont.py:41,149` uses and the same zero-init shape as `part_merge`.
        if self.use_plan_cond:
            downsample_plan = _unsupported('model.plan_cond')
            _pd = None
            if plan is not None:
                _pd = plan if plan.shape[1] == T_down else downsample_plan(plan, max(T // T_down, 1))
            zq_flat = self.plan_cond(zq_flat, _pd, B=B, Td=T_down)
        if self.use_foot_cond:
            # SAME HOOK, same downsampling rule as the plan: the WINDOW CENTRE, never an average. An
            # averaged one-hot mode names no mode and an averaged pair of 6Ds across a heel-to-full
            # transition is neither of them; the centre frame is a real condition state, which is the
            # only thing a decoder can be asked to realize.
            _dsf = _unsupported('model.plan_cond')
            _fd = None
            if foot_cond is not None:
                _fd = (foot_cond if foot_cond.shape[1] == T_down
                       else _dsf(foot_cond, max(T // T_down, 1)))
            zq_flat = self.foot_cond(zq_flat, _fd, B=B, Td=T_down)
        if self.use_hand_cond:
            _dsp, HAND_C_PLAIN = _unsupported('model.plan_cond')
            _hd = None
            if hand_plan is not None:
                _hd = (hand_plan if hand_plan.shape[1] == T_down
                       else _dsp(hand_plan, max(T // T_down, 1)))
                if getattr(self, 'hand_body_frame', False) and _hd.shape[-1] == HAND_C_PLAIN:
                    with_body_frame = _unsupported('model.plan_cond')
                    _hd = with_body_frame(_hd)
            zq_flat = self.hand_cond(zq_flat, _hd, B=B, Td=T_down)

        joint_feats = self.part_expand(zq_flat, jid, cls_bt)  # (B*T_down, J, D)
        x_dec = rearrange(joint_feats, '(b t) j d -> b t j d', b=B, t=T_down)

        # ── Re-inject conditions + temporal PE ───────────────────
        x_dec = self._add_conditions(x_dec, tpose_emb, tpose_pe)
        x_dec = x_dec + self._temporal_pe(T_down, B, device)

        if joint_mask is not None:
            x_dec = x_dec.masked_fill(joint_mask.unsqueeze(1).unsqueeze(-1), 0.0)

        # ── Decoder Graph Transformer blocks ─────────────────────
        for blk in self.decoder_blocks:
            if tpose_pe is not None:
                x_dec = x_dec + tpose_pe.unsqueeze(1)
            x_dec = blk(x_dec, graph_dist, edge_type, same_chain, joint_mask)

        # ── Temporal upsample ────────────────────────────────────
        x_dec = self.temporal_decoder(x_dec)               # (B, T, J, D)

        # ── Output heads ─────────────────────────────────────────
        if self.feature_mode == 'h3d_263':
            # Per-joint 12-D feature
            pred_feat = self.feat_head(x_dec)                    # (B, T, J, 12)
            # Root-extra: from GlobalBranch (if enabled) or root_extra_head fallback
            if self.use_global_branch:
                assert root_extra is not None, \
                    'root_extra input required when use_global_branch=True'
                # Build mode-specific context inputs
                _jc = None    # joint_ctx (pre-encoder pooled, for mode A)
                _jcp = None   # joint_ctx_post (post-encoder joint latents, for mode C)
                _f263 = None  # raw 263 feat (for mode B)
                mode = self.global_branch_mode
                if mode == 'joint_ctx':
                    # Pool motion_proj(motion) over joints = (B, T, D)
                    joint_feat_pre = self.motion_proj(motion)   # (B, T, J, D)
                    _jc = joint_feat_pre.mean(dim=2)             # (B, T, D)
                elif mode == 'full_263':
                    assert feat_263 is not None, \
                        'feat_263 input required when global_branch_mode=full_263'
                    _f263 = feat_263
                elif mode == 'cross_attn':
                    # Use x_dec post-decoder joint features (B, T, J, D)
                    # Pool over J → (B, T, D) and broadcast to T_down
                    # Actually cross-attn expects joint_ctx at T_down resolution.
                    # Easiest: re-use post-encoder x (B, T_down, J, D) which is already
                    # computed above as the per-joint encoder output.
                    # We already have x (post-encoder pre-pooling) here as 'x_flat' (reshaped).
                    # Re-grab from the local 'x' variable earlier — it's (B, T_down, J, D).
                    _jcp = x_post_enc   # set below right after encoder

                pred_root_extra, g_vq_loss, _, g_ent_loss = self.global_branch(
                    root_extra, seq_len=seq_len,
                    joint_ctx=_jc, joint_ctx_post=_jcp, feat_263=_f263)
                # Store global vq_loss separately so train loop can weight independently
                self._last_global_vq_loss = g_vq_loss.detach() if torch.is_tensor(g_vq_loss) else g_vq_loss
                # Apply configurable scale to global_vq before folding (default 1.0 = old behavior)
                g_scale = getattr(self, 'global_vq_scale', 1.0)
                vq_loss = vq_loss + g_scale * g_vq_loss
                entropy_loss = entropy_loss + g_ent_loss
            elif self.root_extra_head is not None:
                pred_root_extra = self.root_extra_head(x_dec[:, :, 0])
            else:
                # mogents-aligned: 2D branch doesn't produce root_extra;
                # 1D branch + fusion handle global channels exclusively.
                pred_root_extra = None
            # ── Optional 1D branch fusion ────────────────────────
            fused_263, x_out_1d, x_out_2d = None, None, None
            if self.use_1d_branch and feat_263 is not None:
                x_out_1d, vq_loss_1d, indices_1d = self.branch_1d(feat_263)  # (B, T_out, 263)
                if self.use_mogents_aligned_fusion:
                    # mogents-style: concat 1D 263 + 2D jmotion (22*12=264)
                    # jmotion is the flat per-joint feature; no compose_263 / no root_extra
                    B_, T_out, J_, C_ = pred_feat.shape
                    jmotion = pred_feat.reshape(B_, T_out, J_ * C_)  # (B, T, 22*12=264)
                    T_min = min(jmotion.shape[1], x_out_1d.shape[1])
                    x_out_1d = x_out_1d[:, :T_min]
                    jmotion  = jmotion[:, :T_min]
                    fused_263 = self.fusion_linear(
                        torch.cat([x_out_1d, jmotion], dim=-1))
                    # x_out_2d slot: leave as jmotion (264) for eval / downstream inspection.
                    # Training loss on branch_2d is handled in train loop — when
                    # use_mogents_aligned_fusion is on, training should skip the
                    # 263-target L1 on x_out_2d (since jmotion has no root/foot).
                    x_out_2d = jmotion
                else:
                    compose_263_torch = _unsupported('HumanML3D-263 branch')
                    x_out_2d = compose_263_torch(pred_feat, pred_root_extra)  # (B, T, 263)
                    T_min = min(x_out_2d.shape[1], x_out_1d.shape[1])
                    x_out_1d = x_out_1d[:, :T_min]
                    x_out_2d = x_out_2d[:, :T_min]
                    fused_263 = self.fusion_linear(
                        torch.cat([x_out_1d, x_out_2d], dim=-1))
                vq_loss = vq_loss + self.branch_1d_vq_scale * vq_loss_1d

            # Return tuple: slots 0-8 unchanged, 9=fused_263, 10=x_out_1d, 11=x_out_2d
            return pred_root_extra, pred_feat, trans_pred, vq_loss, indices, latent_smooth, entropy_loss, diversity_loss, attn_sup_loss, fused_263, x_out_1d, x_out_2d

        pred_rot = None if self.position_only else self.rot_head(x_dec)
        pred_pos = None if self.only_rotation else self.pos_head(x_dec)
        contact_logits = (self.contact_head(x_dec).squeeze(-1)
                          if self.use_contact_head else None)              # (B,T,J)

        # slots 10/11 (unused in unified mode) carry contact_logits + seg_cons so they are
        # part of forward's RETURNED outputs — DDP find_unused_parameters traverses only
        # returned tensors; stashing them on self marks contact_head "unused" -> "ready twice" crash.
        return pred_rot, pred_pos, trans_pred, vq_loss, indices, latent_smooth, entropy_loss, diversity_loss, attn_sup_loss, None, contact_logits, self._last_seg_cons

    # ────────────────────────────────────────────────────────────
    # Encode / Decode (inference)
    # ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode(self, motion, tpose, graph_dist, edge_type,
               same_chain, joint_mask,
               surface=None, name_embs=None, name_known=None,
               root_vel=None, root_feat=None, root_valid=None, seq_len=None, return_valid=False):
        """Returns indices (B, T/4, K, R); with the root token (B, T/4, K+1, R), root in slot K.
        fixed_xy_height_v1 needs root_feat/root_valid (same as forward). return_valid=True also returns the
        (B, T/4, K[+1]) real-token mask from seq_len (all True if seq_len is None): padded token frames are
        still assigned codes, so consumers (MaskT/ResT losses, caches) must carry this mask."""
        B, T, J, _ = motion.shape
        device = motion.device
        T_down = T // (2 ** self.down_t)
        K = self.num_parts

        tpose_emb, _ = self._encode_skeleton(tpose, name_embs)

        tpose_pe = self.tpose_pe(tpose) if self.use_tpose_pe else None

        x = self.motion_proj(motion)
        x = self.temporal_encoder(x)

        x = self._add_conditions(x, tpose_emb, tpose_pe)
        x = x + self._temporal_pe(T_down, B, device)

        if joint_mask is not None:
            x = x.masked_fill(joint_mask.unsqueeze(1).unsqueeze(-1), 0.0)

        for blk in self.encoder_blocks:
            if tpose_pe is not None:
                x = x + tpose_pe.unsqueeze(1)
            x = blk(x, graph_dist, edge_type, same_chain, joint_mask)

        x_flat = rearrange(x, 'b t j d -> (b t) j d')
        jm_flat = joint_mask.unsqueeze(1).expand(-1, T_down, -1).reshape(
            B * T_down, J) if joint_mask is not None else None

        parts = self.part_pool(x_flat, jm_flat)
        parts = rearrange(parts, '(b t) k d -> b t k d', b=B, t=T_down)
        _root_in = self._root_token_input(T, root_vel, root_feat, root_valid)
        if _root_in is not None:                                                     # same op order as forward
            parts = torch.cat([parts, self.root_token_enc(_root_in, tpose_emb, joint_mask).unsqueeze(2)], dim=2)
        parts = self.pre_vq_norm(parts)

        if self.use_rvq:
            indices = self.vq.encode(parts)   # (B, T_down, K[+1], R)
        else:
            _, _, indices_flat, _ = self.vq(parts)
            indices = indices_flat.unsqueeze(-1)  # (B, T_down, K[+1], 1)
        if return_valid:
            from .root_token import token_valid_mask
            return indices, token_valid_mask(seq_len, T_down, self.down_t, indices.shape[2], B=B, device=device).to(device)
        return indices

    @torch.no_grad()
    def encode_parts(self, motion, tpose, graph_dist, edge_type, same_chain, joint_mask,
                     surface=None, name_embs=None, name_known=None, root_vel=None,
                     root_feat=None, root_valid=None):
        """Continuous variant: returns the continuous part tokens (B, T_down, K, D) — no VQ.
        If use_root_token+root_vel (legacy) or root_feat/root_valid (fixed_xy_height_v1): appends the
        independent root token -> (B,T_down,K+1,D)."""
        B, T, J, _ = motion.shape; device = motion.device
        T_down = T // (2 ** self.down_t)
        tpose_emb, _ = self._encode_skeleton(tpose, name_embs)
        tpose_pe = self.tpose_pe(tpose) if self.use_tpose_pe else None
        x = self.motion_proj(motion); x = self.temporal_encoder(x)
        x = self._add_conditions(x, tpose_emb, tpose_pe); x = x + self._temporal_pe(T_down, B, device)
        if joint_mask is not None:
            x = x.masked_fill(joint_mask.unsqueeze(1).unsqueeze(-1), 0.0)
        for blk in self.encoder_blocks:
            if tpose_pe is not None: x = x + tpose_pe.unsqueeze(1)
            x = blk(x, graph_dist, edge_type, same_chain, joint_mask)
        x_flat = rearrange(x, 'b t j d -> (b t) j d')
        jm_flat = joint_mask.unsqueeze(1).expand(-1, T_down, -1).reshape(B * T_down, J) if joint_mask is not None else None
        parts = self.part_pool(x_flat, jm_flat)
        parts = rearrange(parts, '(b t) k d -> b t k d', b=B, t=T_down)
        _root_in = self._root_token_input(T, root_vel, root_feat, root_valid)
        if _root_in is not None:
            root_tok = self.root_token_enc(_root_in, tpose_emb, joint_mask)          # (B,T_down,D)
            parts = torch.cat([parts, root_tok.unsqueeze(2)], dim=2)                 # (B,T_down,K+1,D)
        return self.pre_vq_norm(parts)

    def decode_parts(self, z_q, tpose, graph_dist, edge_type, same_chain, joint_mask,
                     surface=None, name_embs=None, name_known=None, return_trans=False, return_features=False):
        """Continuous variant: decode directly from continuous part tokens z_q (B,T_down,K[+1],D).
        Returns (pred_rot, pred_pos); if return_trans: (pred_rot, pred_pos, trans_pred). When z_q has K+1
        tokens (root token) the root is split off -> trans_pred via root_decode_head; body K -> joints."""
        B, T_down = z_q.shape[0], z_q.shape[1]; device = z_q.device
        tpose_emb, cls_out = self._encode_skeleton(tpose, name_embs)
        tpose_pe = self.tpose_pe(tpose) if self.use_tpose_pe else None
        # ROOT HANDLING -- kept BIT-FOR-BIT IN STEP WITH `forward` (see 1671-1684). It was not, and the
        # divergence was in two places at once:
        #   1. `forward` runs post_vq_transformer over ALL K+1 tokens, so the BODY tokens attend to the
        #      root token and only then is it split off. This version split it off FIRST, so at
        #      inference the body never saw the root at all -- the one mechanism in this architecture
        #      that couples the legs to the root was severed exactly where it matters.
        #   2. `forward` reads `root_decode_head` from the POST-transformer token; this read the PRE-
        #      transformer one.
        # A model trained through `forward` was therefore being run as a different model. Fixed here;
        # `SPLIT_ROOT_EARLY=1` restores the old behaviour for reproducing pre-fix numbers.
        trans_pred = None
        _late = os.environ.get('SPLIT_ROOT_EARLY', '0') != '1'
        _root_tok = None
        if self.use_root_token and z_q.shape[2] == self.num_parts + 1:
            if _late:
                _root_tok = True                     # keep it in z_q through the transformer
            else:
                trans_pred = self._root_head(z_q[:, :, self.num_parts], tpose, joint_mask)
                z_q = z_q[:, :, :self.num_parts]
        if self.use_mogents_fusion:
            Bz, Tz, Kz, Dz = z_q.shape
            z_q = z_q + self.part_merge(z_q.reshape(Bz, Tz, Kz * Dz)).reshape(Bz, Tz, Kz, Dz)
        zq_flat = rearrange(z_q, 'b t k d -> (b t) k d')
        zq_flat = self.post_vq_transformer(zq_flat)
        if _root_tok:
            zq_bt = rearrange(zq_flat, '(b t) k d -> b t k d', b=B, t=T_down)
            trans_pred = self._root_head(zq_bt[:, :, self.num_parts], tpose, joint_mask)
            zq_flat = rearrange(zq_bt[:, :, :self.num_parts], 'b t k d -> (b t) k d')
        elif self.use_trans_head:
            # `forward` has this branch (1680-1683) and `decode_parts` did not, so `return_trans=True`
            # silently returned None on every use_trans_head model -- S1_full_v4 included, which is why
            # its trans_head has never been measured despite being trained on all 55k clips.
            trans_pred = self.trans_head(rearrange(zq_flat, '(b t) k d -> b t k d', b=B, t=T_down))
        jid = tpose_emb.unsqueeze(1).expand(-1, T_down, -1, -1)
        jid = rearrange(jid, 'b t j d -> (b t) j d')
        cls_bt = cls_out.unsqueeze(1).expand(-1, T_down, -1).reshape(B * T_down, -1) if cls_out is not None else None
        # THE PLAN, OR THE NULL PLAN. Three copies of the decoder tail exist and two silent bugs have
        # already come from them diverging (the root-token split above). This one has no plan to pass
        # -- `decode_parts` serves the cross-rig pair loss, where the source's foot plan does not
        # belong to the target anyway -- so it takes the explicit NULL state rather than skipping the
        # module, which would make this tail a different network from `forward`'s.
        if getattr(self, 'use_plan_cond', False):
            zq_flat = self.plan_cond(zq_flat, None, B=zq_flat.shape[0] // T_down, Td=T_down)
        if getattr(self, 'use_foot_cond', False):
            # EXPLICIT NULL, not a skip. Two silent bugs have already come from these three tails
            # diverging, and a module that is present but not called leaves DDP with an unused
            # parameter. The null is swing / zero target / identity orientation / weight 0.
            zq_flat = self.foot_cond(zq_flat, None, B=zq_flat.shape[0] // T_down, Td=T_down)
        if getattr(self, 'use_hand_cond', False):
            zq_flat = self.hand_cond(zq_flat, None, B=zq_flat.shape[0] // T_down, Td=T_down)
        joint_feats = self.part_expand(zq_flat, jid, cls_bt)
        x_dec = rearrange(joint_feats, '(b t) j d -> b t j d', b=B, t=T_down)
        x_dec = self._add_conditions(x_dec, tpose_emb, tpose_pe)
        x_dec = x_dec + self._temporal_pe(T_down, B, device)
        if joint_mask is not None:
            x_dec = x_dec.masked_fill(joint_mask.unsqueeze(1).unsqueeze(-1), 0.0)
        for blk in self.decoder_blocks:
            if tpose_pe is not None: x_dec = x_dec + tpose_pe.unsqueeze(1)
            x_dec = blk(x_dec, graph_dist, edge_type, same_chain, joint_mask)
        x_dec = self.temporal_decoder(x_dec)
        pred_rot = None if self.position_only else self.rot_head(x_dec)
        pred_pos = None if self.only_rotation else self.pos_head(x_dec)
        if return_features:
            # ROTATION PROGRAM (ROTATION_PROGRAM.md, Checkpoint 2): the per-joint decoder features the two
            # heads read from, (B,T,J,D), so a rotation head F(z, S_tgt, P_hat) can be trained on a
            # FROZEN model without re-running the decoder blocks.
            return pred_rot, pred_pos, trans_pred, x_dec
        if return_trans:
            return pred_rot, pred_pos, trans_pred
        return pred_rot, pred_pos
    def decode(self, indices, tpose, graph_dist, edge_type,
               same_chain, joint_mask,
               surface=None, name_embs=None, name_known=None, return_root=False):
        """
        indices: (B, T_down, K, R) or, with the root token, (B, T_down, K+1, R) (root in slot K).
                 R may be truncated (missing levels are -1 = dropped).
        Returns (pred_rot, pred_pos); return_root=True adds self.root_output(...) (None without a root slot).
        All K+1 tokens go through the post-VQ transformer together (as in forward); the root is split off
        afterwards and never enters the part->joint expansion.
        """
        if indices.dim() == 3:
            indices = indices.unsqueeze(-1)   # (B, T_down, K) → (B, T_down, K, 1)
        B, T_down, K, R = indices.shape
        device = indices.device

        # Decode indices to continuous features
        if self.use_rvq:
            # Pad R to full num_quantizers with -1 (caller may provide only L0 for MaskT eval).
            R_full = int(getattr(self.vq, 'num_quantizers', R))
            if R < R_full:
                pad = torch.full((B, T_down, K, R_full - R), -1,
                                  dtype=indices.dtype, device=device)
                indices = torch.cat([indices, pad], dim=-1)
                R = R_full
            # Preserve -1 (null/dropped) indices — decode_indices handles them
            mask_null = (indices == -1)
            indices_safe = torch.where(mask_null, torch.zeros_like(indices),
                                        indices.clamp(0, self.vq.codebook_size - 1))
            indices_safe = indices_safe.masked_fill(mask_null, -1)
            z_q = self.vq.decode_indices(indices_safe)
        else:
            idx = torch.clamp(indices[..., 0], 0, self.vq.codebook_size - 1)
            emb = F.normalize(self.vq.embedding, dim=1) if self.vq.normalize else self.vq.embedding
            z_q = F.embedding(idx, emb)                     # (B, T_down, K, D)

        tpose_emb, cls_out = self._encode_skeleton(tpose, name_embs)

        tpose_pe = self.tpose_pe(tpose) if self.use_tpose_pe else None

        # ── MoGenTS-style early part-merge (mirror of forward()) ──
        if self.use_mogents_fusion:
            Bz, Tz, Kz, Dz = z_q.shape
            merged = self.part_merge(z_q.reshape(Bz, Tz, Kz * Dz)).reshape(Bz, Tz, Kz, Dz)
            z_q = z_q + merged

        # Post-VQ transformer
        zq_flat = rearrange(z_q, 'b t k d -> (b t) k d')
        zq_flat = self.post_vq_transformer(zq_flat)

        # Root slot: split AFTER the joint post-VQ transformer (mirror of forward); body K -> expansion
        _root_head = None
        if self.use_root_token and K == self.num_parts + 1:
            zq_bt = rearrange(zq_flat, '(b t) k d -> b t k d', b=B, t=T_down)
            _root_head = self._root_head(zq_bt[:, :, self.num_parts], tpose, joint_mask)
            zq_flat = rearrange(zq_bt[:, :, :self.num_parts], 'b t k d -> (b t) k d')
        elif K != self.num_parts:
            raise ValueError(f'decode: {K} token slots; this model takes {self.num_parts}'
                             + (f' or {self.num_parts + 1} (root)' if self.use_root_token else ''))

        # Part → joint expansion
        jid = tpose_emb.unsqueeze(1).expand(-1, T_down, -1, -1)
        jid = rearrange(jid, 'b t j d -> (b t) j d')
        cls_bt = cls_out.unsqueeze(1).expand(-1, T_down, -1).reshape(
            B * T_down, -1) if cls_out is not None else None
        # THE PLAN, OR THE NULL PLAN. Three copies of the decoder tail exist and two silent bugs have
        # already come from them diverging (the root-token split above). This one has no plan to pass
        # -- `decode_parts` serves the cross-rig pair loss, where the source's foot plan does not
        # belong to the target anyway -- so it takes the explicit NULL state rather than skipping the
        # module, which would make this tail a different network from `forward`'s.
        if getattr(self, 'use_plan_cond', False):
            zq_flat = self.plan_cond(zq_flat, None, B=zq_flat.shape[0] // T_down, Td=T_down)
        if getattr(self, 'use_foot_cond', False):
            # EXPLICIT NULL, not a skip. Two silent bugs have already come from these three tails
            # diverging, and a module that is present but not called leaves DDP with an unused
            # parameter. The null is swing / zero target / identity orientation / weight 0.
            zq_flat = self.foot_cond(zq_flat, None, B=zq_flat.shape[0] // T_down, Td=T_down)
        if getattr(self, 'use_hand_cond', False):
            zq_flat = self.hand_cond(zq_flat, None, B=zq_flat.shape[0] // T_down, Td=T_down)
        joint_feats = self.part_expand(zq_flat, jid, cls_bt)
        x_dec = rearrange(joint_feats, '(b t) j d -> b t j d', b=B, t=T_down)

        x_dec = self._add_conditions(x_dec, tpose_emb, tpose_pe)
        x_dec = x_dec + self._temporal_pe(T_down, B, device)

        if joint_mask is not None:
            x_dec = x_dec.masked_fill(joint_mask.unsqueeze(1).unsqueeze(-1), 0.0)

        for blk in self.decoder_blocks:
            if tpose_pe is not None:
                x_dec = x_dec + tpose_pe.unsqueeze(1)
            x_dec = blk(x_dec, graph_dist, edge_type, same_chain, joint_mask)

        x_dec = self.temporal_decoder(x_dec)

        if self.feature_mode == 'h3d_263':
            pred_feat = self.feat_head(x_dec)                       # (B, T, J, 12)
            if self.root_extra_head is not None:
                pred_root_extra = self.root_extra_head(x_dec[:, :, 0])  # (B, T, 8)
            else:
                pred_root_extra = None
            return pred_root_extra, pred_feat

        pred_rot = None if self.position_only else self.rot_head(x_dec)
        pred_pos = None if self.only_rotation else self.pos_head(x_dec)
        if return_root:
            return pred_rot, pred_pos, self.root_output(_root_head)
        return pred_rot, pred_pos

    # ────────────────────────────────────────────────────────────
    # 1D branch helpers (Path A: separate 1D MaskT/ResT pipeline)
    # ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode_1d(self, feat_263):
        """Encode raw 263-d motion via Branch1D. Returns indices (B, T_down, 1, R) or None."""
        if not self.use_1d_branch:
            return None
        # Branch1D.forward returns (x_out, vq_loss, indices)
        _, _, idx_1d = self.branch_1d(feat_263)
        return idx_1d

    @torch.no_grad()
    def decode_1d(self, indices_1d):
        """indices_1d: (B, T_down, 1, R).  Returns x_out_1d (B, T, 263).

        -1 entries are preserved (decode_indices zeros them out — critical for
        K_active < R evaluation). Positive values clamped to [0, CB-1]."""
        assert self.use_1d_branch
        q = self.branch_1d.quantizer
        indices_1d = torch.clamp(indices_1d, min=-1, max=q.codebook_size - 1)
        z_q = q.decode_indices(indices_1d)                           # (B, T_down, 1, code_dim)
        z_q = z_q.squeeze(2).permute(0, 2, 1)                        # (B, code_dim, T_down)
        return self.branch_1d.decoder(z_q)                           # (B, T, 263)

    @torch.no_grad()
    def fused_decode(self, indices_2d, indices_1d, tpose, graph_dist, edge_type,
                     same_chain, joint_mask, name_embs=None, name_known=None):
        """Decode BOTH branches and fuse via fusion_linear.
        indices_2d: (B, T_down, K, R_2d) — part VQ tokens
        indices_1d: (B, T_down, 1, R_1d) — body VQ tokens
        Returns fused_263 (B, T, 263)."""
        compose_263_torch = _unsupported('HumanML3D-263 branch')
        # 2D path
        pred_root_extra, pred_feat = self.decode(
            indices_2d, tpose, graph_dist, edge_type, same_chain, joint_mask,
            name_embs=name_embs, name_known=name_known)

        # Build 2D-branch 263-dim output depending on fusion mode.
        if getattr(self, 'use_mogents_aligned_fusion', False):
            # Mogents-aligned: 2D branch outputs jmotion (per-joint 22*12=264) only.
            # Root+foot come exclusively from 1D → fusion_linear.
            B_, T_, J_, C_ = pred_feat.shape
            x_out_2d = pred_feat.reshape(B_, T_, J_ * C_)            # (B, T, 264)
        else:
            x_out_2d = compose_263_torch(pred_feat, pred_root_extra)  # (B, T, 263)

        # 1D path
        if indices_1d is None or not self.use_1d_branch:
            # No 1D: can only return 2D 263 if it was composed. In mogAlign
            # mode this branch is degenerate (jmotion is 264, not 263).
            return x_out_2d
        x_out_1d = self.decode_1d(indices_1d)                        # (B, T, 263)
        T_min = min(x_out_2d.shape[1], x_out_1d.shape[1])
        fused = self.fusion_linear(
            torch.cat([x_out_1d[:, :T_min], x_out_2d[:, :T_min]], dim=-1))
        return fused

    def get_part_attention(self, motion, tpose, graph_dist, edge_type,
                           same_chain, joint_mask,
                           name_embs=None, name_known=None,
                           part_labels=None):
        """
        For visualization: returns per-part attention weights over joints.
        Mirrors the training forward path exactly (tpose_pe, name_bias, etc.)
        Returns: attn_weights (B, T/4, K, J)  — softmax attention from
                 PartPoolingAttention cross-attention (averaged over heads).
        """
        B, T, J, _ = motion.shape
        device = motion.device
        T_down = T // (2 ** self.down_t)
        K = self.num_parts

        # ── Same as forward: skeleton encoding ──
        tpose_emb, _ = self._encode_skeleton(tpose, name_embs)
        tpose_pe = self.tpose_pe(tpose) if self.use_tpose_pe else None

        # ── Same as forward: name_bias ──
        name_bias = None
        if self.use_part_name_bias and name_embs is not None:
            name_feat = self.part_name_proj(name_embs)
            pq = self.part_pool.part_queries
            name_bias = torch.einsum('bjd,kd->bkj', name_feat, pq) * 0.1
        if self.use_part_semantic_bias and part_labels is not None:
            sem_bias = self.build_part_semantic_bias(part_labels, K, device)
            sem_bias = sem_bias * self.part_bias_strength[None, :, None]
            name_bias = (name_bias + sem_bias) if name_bias is not None else sem_bias

        # ── Same as forward: motion encoding with per-layer tpose_pe ──
        x = self.motion_proj(motion)
        x = self.temporal_encoder(x)
        x = self._add_conditions(x, tpose_emb, tpose_pe)
        x = x + self._temporal_pe(T_down, B, device)
        if joint_mask is not None:
            x = x.masked_fill(joint_mask.unsqueeze(1).unsqueeze(-1), 0.0)
        for blk in self.encoder_blocks:
            if tpose_pe is not None:
                x = x + tpose_pe.unsqueeze(1)
            x = blk(x, graph_dist, edge_type, same_chain, joint_mask)

        # ── Same as forward: part pooling (but capture attention) ──
        x_flat = rearrange(x, 'b t j d -> (b t) j d')
        jm_flat = joint_mask.unsqueeze(1).expand(-1, T_down, -1).reshape(
            B * T_down, J) if joint_mask is not None else None
        nb_flat = None
        if name_bias is not None:
            nb_flat = name_bias.unsqueeze(1).expand(-1, T_down, -1, -1).reshape(
                B * T_down, K, J)

        # Run part_pool to populate _last_attn, then read it
        old_flag = self.part_pool.compute_attn_sup
        self.part_pool.compute_attn_sup = True
        _ = self.part_pool(x_flat, jm_flat, name_bias=nb_flat)
        attn = self.part_pool._last_attn  # (BT, K, J)
        self.part_pool.compute_attn_sup = old_flag

        attn = rearrange(attn, '(b t) k j -> b t k j', b=B, t=T_down)
        return attn


def _unsupported(what):
    """Optional research branch that is not part of this release (blocked earlier by samor.loader config guards)."""
    raise ImportError(f"{what} is not included in the SAMoR release package")
