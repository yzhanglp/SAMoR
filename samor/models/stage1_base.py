import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange


# ==========================================
# 1. Helper Modules (PosEmb, VQ)
# ==========================================

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

def create_sin_embedding(timesteps, dim):
    half_dim = dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
    emb = timesteps[:, :, None] * emb[None, :]
    return torch.cat((emb.sin(), emb.cos()), dim=-1)

# [KEEP L2 NORM + EMA + Codebook Reset]
class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size, codebook_dim, commitment_cost=0.25, use_ema=True, decay=0.99, epsilon=1e-5,
                 reset_interval=100, reset_threshold=1.0, normalize=True, data_driven_init=False,
                 euclidean_assign=False, sample_temp=0.0):
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.commitment_cost = commitment_cost
        self.use_ema = use_ema
        self.reset_interval = reset_interval
        self.reset_threshold = reset_threshold
        self.normalize = normalize
        self.data_driven_init = data_driven_init
        # Gumbel sampling temperature for stochastic code selection during training.
        # 0 = pure argmin (deterministic); >0 = gumbel sample with that temperature.
        # Mogents/MoMask uses 0.5 — encourages neighboring codes to cluster.
        self.sample_temp = sample_temp
        # Euclidean assignment (magnitude-aware). When False and normalize=False,
        # we still use cosine for assignment (legacy behavior — breaks RVQ hierarchy).
        # Set True to match MoMask/MoGenTS which use pure Euclidean L2 distance.
        self.euclidean_assign = euclidean_assign
        # `_data_init_done` flips True after first `_maybe_data_driven_init()` call.
        self.register_buffer('_data_init_done', torch.tensor(0, dtype=torch.long),
                             persistent=False)

        if data_driven_init:
            embed = torch.zeros(codebook_size, codebook_dim)  # MoMask-style: filled on first forward
        else:
            embed = F.normalize(torch.randn(codebook_size, codebook_dim), dim=1)

        if self.use_ema:
            self.register_buffer('embedding', embed)
            self.register_buffer('cluster_size', torch.ones(codebook_size))
            self.register_buffer('ema_embed', embed.clone())
            self.decay = decay
            self.epsilon = epsilon
        else:
            self.embedding = nn.Parameter(embed)

        # Codebook reset tracking (not saved in state_dict)
        self.register_buffer('_code_usage', torch.zeros(codebook_size), persistent=False)
        self.register_buffer('_step_count', torch.tensor(0, dtype=torch.long), persistent=False)

    def _reset_dead_codes(self, z_flattened, valid_flat=None):
        """Reset codebook entries with low usage by replacing them with encoder outputs."""
        dead_mask = self._code_usage < self.reset_threshold
        n_dead = dead_mask.sum().item()
        if n_dead == 0:
            return 0

        if valid_flat is not None:
            valid_indices = valid_flat.nonzero(as_tuple=True)[0]
            if len(valid_indices) == 0:
                return 0
            rand_idx = valid_indices[torch.randint(0, len(valid_indices), (n_dead,), device=z_flattened.device)]
        else:
            rand_idx = torch.randint(0, z_flattened.shape[0], (n_dead,), device=z_flattened.device)

        new_vectors = z_flattened[rand_idx].detach().clone()
        new_vectors = new_vectors + torch.randn_like(new_vectors) * 0.01
        if self.normalize:
            new_vectors = F.normalize(new_vectors, dim=1)
        # Cast to embedding dtype (handles bf16 autocast case: z is bf16 but buffer is fp32)
        new_vectors = new_vectors.to(self.embedding.dtype)

        if self.use_ema:
            self.embedding.data[dead_mask] = new_vectors
            self.ema_embed.data[dead_mask] = new_vectors
            self.cluster_size.data[dead_mask] = 1.0   # not epsilon — avoids EMA stickiness
        else:
            self.embedding.data[dead_mask] = new_vectors

        self._code_usage[dead_mask] = self.reset_threshold

        return n_dead

    @torch.no_grad()
    def _maybe_data_driven_init(self, z_flattened, valid_flat=None):
        """MoMask-style _tile init: repeat & perturb real encoder samples to fill codebook."""
        if (not self.data_driven_init) or self._data_init_done.item() > 0 or (not self.training):
            return
        # Pick valid samples; fallback to all if none valid
        if valid_flat is not None:
            idx = valid_flat.nonzero(as_tuple=True)[0]
            pool = z_flattened[idx] if len(idx) > 0 else z_flattened
        else:
            pool = z_flattened
        pool = pool.detach()
        Nx, D = pool.shape
        if Nx == 0:
            return
        # Tile: repeat + small Gaussian noise (std = 0.01/sqrt(D))
        n_repeats = (self.codebook_size + Nx - 1) // max(Nx, 1)
        tiled = pool.repeat(n_repeats, 1)
        tiled = tiled + torch.randn_like(tiled) * (0.01 / (D ** 0.5))
        new_embed = tiled[:self.codebook_size].to(self.embedding.dtype)
        if self.use_ema:
            self.embedding.data.copy_(new_embed)
            self.ema_embed.data.copy_(new_embed)
            self.cluster_size.data.fill_(1.0)
        else:
            self.embedding.data.copy_(new_embed)
        self._data_init_done.fill_(1)

    def forward(self, z, padding_mask=None):
        # z: (B, T, J, D)
        # padding_mask: (B, J) or (B, T, K) bool, True = padded/invalid
        input_shape = z.shape

        z_flattened = z.reshape(-1, self.codebook_dim)

        # MoMask-style data-driven codebook init (first training forward only).
        # Compute valid_flat lazily when data_driven_init is on and not yet initialized.
        if self.data_driven_init and self._data_init_done.item() == 0 and self.training:
            _valid = None
            if padding_mask is not None and len(input_shape) == 4:
                B, T, J, D = input_shape
                if padding_mask.dim() == 2:
                    _valid = (~padding_mask).unsqueeze(1).expand(B, T, J).reshape(-1).float()
                else:
                    _valid = (~padding_mask).reshape(-1).float()
            self._maybe_data_driven_init(z_flattened, _valid)

        if self.normalize:
            z_flattened = F.normalize(z_flattened, dim=1)
            embedding = F.normalize(self.embedding, dim=1)
            # Cosine distance — both input and codebook are unit-norm
            d = 2 - 2 * torch.matmul(z_flattened, embedding.t())
        elif self.euclidean_assign:
            # MoMask/MoGenTS-style: plain Euclidean L2.  ||x||² − 2 x·k + ||k||²
            # Preserves residual-magnitude hierarchy across RVQ levels: L0 captures
            # coarse (large-norm) structure, later layers quantize smaller residuals.
            embedding = self.embedding
            d = (z_flattened.pow(2).sum(-1, keepdim=True)
                 - 2 * torch.matmul(z_flattened, embedding.t())
                 + embedding.pow(2).sum(-1))
        else:
            # Legacy: cosine for ASSIGNMENT, raw codebook for OUTPUT.
            # Prevents dead codes via norm-invariance, but flattens RVQ hierarchy.
            z_for_assign = F.normalize(z_flattened, dim=1)
            emb_for_assign = F.normalize(self.embedding, dim=1)
            d = 2 - 2 * torch.matmul(z_for_assign, emb_for_assign.t())
            embedding = self.embedding   # raw output

        if padding_mask is not None and len(input_shape) == 4:
            B, T, J, D = input_shape
            if padding_mask.dim() == 2:
                valid_flat = (~padding_mask).unsqueeze(1).expand(B, T, J).reshape(-1).float()
            else:
                valid_flat = (~padding_mask).reshape(-1).float()
        else:
            valid_flat = None

        # Code selection: gumbel sampling during training (if sample_temp>0), else argmin
        if self.training and self.sample_temp > 0.0:
            # logits = -d/temp + gumbel noise; pick argmax → stochastic neighbor commitment
            # Mogents-style: encourages adjacent codes to cluster (each gets some EMA mass)
            logits = -d / max(self.sample_temp, 1e-6)
            uniform = torch.rand_like(logits).clamp(min=1e-10)
            gumbel = -torch.log(-torch.log(uniform))
            min_encoding_indices = (logits + gumbel).argmax(dim=1)
        else:
            min_encoding_indices = torch.argmin(d, dim=1)
        min_encodings = torch.zeros(min_encoding_indices.shape[0], self.codebook_size, device=z.device)
        min_encodings.scatter_(1, min_encoding_indices.unsqueeze(1), 1)

        z_q = torch.matmul(min_encodings, embedding).view(input_shape)

        if self.training:
            if valid_flat is not None:
                valid_bins = (min_encodings * valid_flat.unsqueeze(1)).sum(0)
            else:
                valid_bins = min_encodings.sum(0)
            self._code_usage.mul_(0.99).add_(valid_bins, alpha=0.01)
            self._step_count += 1

            if self.reset_interval > 0 and self._step_count % self.reset_interval == 0:
                n_reset = self._reset_dead_codes(z_flattened, valid_flat)
                if n_reset > 0:
                    print(f"[VQ Reset] Step {self._step_count.item()}: reset {n_reset}/{self.codebook_size} dead codes")

        if self.training and self.use_ema:
            if valid_flat is not None:
                masked_encodings = min_encodings * valid_flat.unsqueeze(1)
            else:
                masked_encodings = min_encodings

            bins = masked_encodings.sum(0)
            self.cluster_size.data.mul_(self.decay).add_(bins, alpha=1 - self.decay)

            embed_sum = torch.matmul(masked_encodings.t(), z_flattened)
            self.ema_embed.data.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

            n = self.cluster_size.sum()
            cluster_size = (self.cluster_size + self.epsilon) / (n + self.codebook_size * self.epsilon) * n
            self.embedding.data.copy_(self.ema_embed / cluster_size.unsqueeze(1))

        # Commitment loss + straight-through estimator
        z_for_loss = F.normalize(z, dim=-1) if self.normalize else z

        if self.use_ema:
            per_token_loss = (z_q.detach() - z_for_loss) ** 2
            if valid_flat is not None:
                valid_mask_full = valid_flat.view(input_shape[:-1]).unsqueeze(-1)
                loss = self.commitment_cost * (per_token_loss * valid_mask_full).sum() / (valid_mask_full.sum() * input_shape[-1] + 1e-6)
            else:
                loss = self.commitment_cost * per_token_loss.mean()
        else:
            diff_sg = (z_q.detach() - z_for_loss) ** 2
            diff_commit = (z_q - z_for_loss.detach()) ** 2
            if valid_flat is not None:
                valid_mask_full = valid_flat.view(input_shape[:-1]).unsqueeze(-1)
                denom = valid_mask_full.sum() * input_shape[-1] + 1e-6
                loss = (diff_sg * valid_mask_full).sum() / denom + \
                       self.commitment_cost * (diff_commit * valid_mask_full).sum() / denom
            else:
                loss = diff_sg.mean() + self.commitment_cost * diff_commit.mean()

        z_q = z_for_loss + (z_q - z_for_loss).detach()

        # ── Entropy loss: penalise codebook collapse ──────────────
        # Use soft assignment (differentiable) so gradients reach the encoder.
        soft_probs = F.softmax(-d / 1.0, dim=1)           # (N, codebook_size)
        if valid_flat is not None:
            avg_probs = (soft_probs * valid_flat.unsqueeze(1)).sum(0) / (valid_flat.sum() + 1e-8)
        else:
            avg_probs = soft_probs.mean(0)
        max_entropy = math.log(self.codebook_size)
        entropy = -(avg_probs * torch.log(avg_probs + 1e-10)).sum()
        entropy_loss = (max_entropy - entropy) / max_entropy   # 0=uniform, 1=collapsed

        return z_q, loss, min_encoding_indices.view(input_shape[:-1]), entropy_loss


class ResidualVectorQuantizer(nn.Module):
    """Residual VQ (RVQ). By default normalizes input at entry (cosine-style).
    Set `normalize_input=False` for Euclidean RVQ (MoGenTS-style), which lets
    L0 alone capture magnitude — critical when downstream S2 uses only L0.
    """
    """Residual VQ: stacks multiple VectorQuantizer layers, each quantizing the residual.

    Normalizes once at entry. Each sub-quantizer uses L2 distance (normalize=False)
    so that residual magnitudes are preserved across levels.
    """
    def __init__(self, codebook_size, codebook_dim, num_quantizers=4,
                 quantize_dropout_prob=0.5, quantize_dropout_cutoff_index=0,
                 normalize_input=True, data_driven_init=False, euclidean_assign=False,
                 **vq_kwargs):
        super().__init__()
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.quantize_dropout_prob = quantize_dropout_prob
        self.quantize_dropout_cutoff_index = quantize_dropout_cutoff_index
        self.normalize_input = normalize_input

        # Sub-quantizers do NOT normalize — RVQ normalizes once at entry
        vq_kwargs.pop('normalize', None)
        self.quantizers = nn.ModuleList([
            VectorQuantizer(codebook_size, codebook_dim, normalize=False,
                            data_driven_init=data_driven_init,
                            euclidean_assign=euclidean_assign, **vq_kwargs)
            for _ in range(num_quantizers)
        ])

    def forward(self, z, padding_mask=None, force_dropout_index=-1, slot_keep=None):
        # slot_keep (optional root depth dropout): (num_quantizers, J) 0/1; level q of slot j is still quantized (residual
        # chain and indices unchanged) but only added to the output when slot_keep[q, j] = 1. None = the original forward.
        import random
        B, T, J, D = z.shape
        z_input = F.normalize(z, dim=-1) if self.normalize_input else z
        residual = z_input.clone()
        z_q_sum = torch.zeros_like(z_input)
        all_indices = []
        total_loss = 0.0
        total_entropy_loss = 0.0

        # --- MoGenTS-style quantize dropout ---
        should_dropout = self.training and random.random() < self.quantize_dropout_prob
        start_drop_index = self.num_quantizers  # default: keep all

        if should_dropout:
            # Randomly pick cutoff: layers 0..start_drop_index are kept,
            # layers > start_drop_index are dropped.
            start_drop_index = random.randrange(
                self.quantize_dropout_cutoff_index, self.num_quantizers
            )

        if force_dropout_index >= 0:
            should_dropout = True
            start_drop_index = force_dropout_index

        null_indices = None
        n_active = 0
        for q in range(self.num_quantizers):
            if should_dropout and q > start_drop_index:
                # Dropped level: fill with -1 (null), skip forward
                if null_indices is None:
                    null_indices = torch.full_like(all_indices[0], -1)
                all_indices.append(null_indices)
            else:
                z_q_level, loss_level, indices_level, ent_level = self.quantizers[q](residual, padding_mask)
                residual = residual - z_q_level.detach()
                z_q_sum = z_q_sum + (z_q_level if slot_keep is None else z_q_level * slot_keep[q].view(1, 1, -1, 1).to(z_q_level.dtype))
                total_loss = total_loss + loss_level
                total_entropy_loss = total_entropy_loss + ent_level
                all_indices.append(indices_level)
                n_active += 1

        avg_loss = total_loss / max(n_active, 1)
        avg_entropy = total_entropy_loss / max(n_active, 1)
        indices = torch.stack(all_indices, dim=-1)

        return z_q_sum, avg_loss, indices, avg_entropy

    def encode(self, z, padding_mask=None):
        z_input = F.normalize(z, dim=-1) if self.normalize_input else z
        residual = z_input.clone()
        all_indices = []

        for q in range(self.num_quantizers):
            z_q_level, _, indices_level, _ = self.quantizers[q](residual, padding_mask)
            residual = residual - z_q_level.detach()
            all_indices.append(indices_level)

        return torch.stack(all_indices, dim=-1)

    def decode_indices(self, indices):
        """Decode indices back to quantized vectors. Handles -1 (dropped layers)."""
        z_q_sum = None
        for q in range(self.num_quantizers):
            idx_q = indices[..., q]
            # Mask out dropped layers (indicated by -1)
            mask = (idx_q == -1)
            safe_idx = idx_q.clamp(min=0)
            z_q_level = F.embedding(safe_idx, self.quantizers[q].embedding)
            if mask.any():
                z_q_level = z_q_level.masked_fill(mask.unsqueeze(-1), 0.0)
            z_q_sum = z_q_level if z_q_sum is None else z_q_sum + z_q_level
        return z_q_sum


# ==========================================
# 2. Downsampling / Upsampling
# ==========================================

class TemporalEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, down_t=2):
        super().__init__()
        self.down_t = down_t
        if down_t > 0:
            self.layers = nn.ModuleList()
            for i in range(down_t):
                in_d = input_dim if i == 0 else hidden_dim
                self.layers.append(nn.Sequential(
                    nn.Conv1d(in_d, hidden_dim, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                ))
        else:
            self.layers = nn.Identity()

    def forward(self, x):
        if self.down_t == 0:
            return x

        B, T, J, D = x.shape
        x = rearrange(x, 'b t j d -> (b j) d t')
        for layer in self.layers:
            x = layer(x)
        x = rearrange(x, '(b j) d t -> b t j d', b=B, j=J)
        return x

class LinearUp2(nn.Module):
    """`nn.Upsample(scale_factor=2, mode='linear', align_corners=False)`, computed as a conv.

    BIT-IDENTICAL to the module it replaces (verified max |diff| = 0 in fp32), and a pure performance
    fix: no parameter, no architecture change, existing checkpoints stay valid.

    `upsample_linear1d`'s CUDA kernel parallelises over the OUTPUT TIME axis. This decoder calls it on
    `(B*J, D, T_down)` = (2304, 512, 16), so 32 output positions have to carry 1.18M channel-rows and
    the kernel runs almost serially: 316 ms for a tensor whose memory-bandwidth floor is 0.4 ms.
    Profiled over a real training step it was 81% of ALL CUDA time (forward + backward), which is the
    whole of the 7x slowdown that was mistaken for GPU contention.

    `align_corners=False` maps dst -> src = (dst + 0.5)/2 - 0.5, so every interior output is a
    0.75/0.25 mix of two neighbours -- exactly a stride-2 depthwise transposed convolution with the
    fixed kernel [0.25, 0.75, 0.75, 0.25]. Only the two end samples differ, where the reference
    clamps to the edge value, so they are written back afterwards.
    """
    def forward(self, x):
        C = x.shape[1]
        w = x.new_tensor([0.25, 0.75, 0.75, 0.25]).view(1, 1, 4).expand(C, 1, 4)
        y = F.conv_transpose1d(x, w, stride=2, padding=1, groups=C)
        y = torch.cat([x[..., :1], y[..., 1:-1], x[..., -1:]], dim=-1)   # the clamped edges
        return y


class TemporalDecoder(nn.Module):
    """
    Temporal upsampling decoder.

    upsample_conv=True  (default, recommended):
        Upsample(scale_factor=2, linear) + Conv1d(k=3, p=1)
        Avoids the checkerboard / code-boundary jitter that ConvTranspose1d
        produces when neighboring VQ codes map to distant embeddings.

    upsample_conv=False (legacy):
        ConvTranspose1d(k=4, s=2, p=1) — original behaviour.
        Faster to train but may produce per-4-frame jitter artefacts.

    Controlled by config key 'use_upsample_conv' (bool, default True).
    """
    def __init__(self, input_dim, output_dim, down_t=2, upsample_conv=True):
        super().__init__()
        self.down_t = down_t
        if down_t > 0:
            self.layers = nn.ModuleList()
            for i in range(down_t):
                out_d = output_dim if i == (down_t - 1) else input_dim
                is_last = (i == down_t - 1)
                if upsample_conv:
                    ops = [
                        LinearUp2(),          # == nn.Upsample(2, 'linear', align_corners=False), 445x faster
                        nn.Conv1d(input_dim, out_d, kernel_size=3, stride=1, padding=1),
                    ]
                else:
                    ops = [
                        nn.ConvTranspose1d(input_dim, out_d, kernel_size=4, stride=2, padding=1),
                    ]
                if not is_last:
                    ops.append(nn.ReLU())
                self.layers.append(nn.Sequential(*ops))
        else:
            self.layers = nn.Identity()

    def forward(self, x):
        if self.down_t == 0:
            return x

        B, T, J, D = x.shape
        x = rearrange(x, 'b t j d -> (b j) d t')
        for layer in self.layers:
            x = layer(x)
        x = rearrange(x, '(b j) d t -> b t j d', b=B, j=J)
        return x

# ==========================================
# 3. Graph Components (Standard)
# ==========================================
