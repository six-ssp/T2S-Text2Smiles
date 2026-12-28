"""Stage 3A (Direct MLP Baseline) and Stage 3B (Conditional Rectified Flow Prior)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DirectMLPProjector(nn.Module):
    """Stage 3A deterministic baseline: directly projects aligned text vector -> z_mol.

    Serves as a fast end-to-end baseline and controlled ablation to expose Modality Gap
    and One-to-Many Mean Collapse compared against Stage 3B Rectified Flow.
    """

    def __init__(
        self,
        text_dim: int = 256,
        num_latents: int = 32,
        latent_dim: int = 24,
        hidden_dim: int = 512,
        num_blocks: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_latents = num_latents
        self.latent_dim = latent_dim
        self.in_proj = nn.Linear(text_dim, hidden_dim)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, num_latents * latent_dim)

    def forward(self, e_text: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(e_text)
        for blk in self.blocks:
            h = blk(h)
        out = self.out_proj(self.out_norm(h))
        return out.view(e_text.size(0), self.num_latents, self.latent_dim)

    def compute_loss(self, e_text: torch.Tensor, z_target: torch.Tensor, cos_weight: float = 0.1) -> Dict[str, torch.Tensor]:
        pred = self.forward(e_text)
        mse = F.mse_loss(pred, z_target)
        cos = 1.0 - F.cosine_similarity(pred.flatten(1), z_target.flatten(1), dim=-1).mean()
        loss = mse + cos_weight * cos
        return {"loss": loss, "mse_loss": mse.detach(), "cos_loss": cos.detach()}


def _sinusoidal_timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Embed continuous time `t in [0, 1]` of shape `(B,)` into `(B, dim)`."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1))
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0) * 1000.0
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class _Attention(nn.Module):
    """Multi-head SDPA with independent per-head Q/K layer normalization."""

    def __init__(self, width, heads, qk_norm, cross=False):
        super().__init__()
        if width % heads:
            raise ValueError("Head dimension must be integral")
        self.heads = heads
        self.proj = nn.Linear(width, width if cross else 3 * width)
        self.out = nn.Linear(width, width)
        self.q_norm, self.k_norm = [
            nn.LayerNorm(width // heads) if qk_norm else nn.Identity() for _ in range(2)
        ]

    def _heads(self, a):
        return a.reshape(*a.shape[:2], self.heads, -1).transpose(1, 2)

    def prepare_kv(self, k, v):
        return self.k_norm(self._heads(k)).to(v.dtype), self._heads(v)

    def forward(self, x, kv=None, visible=None):
        if kv is None:
            q, k, v = self.proj(x).chunk(3, -1)
            k, v = self.prepare_kv(k, v)
        else:
            q = self.proj(x)
            k, v = kv
        # Autocast LayerNorm may promote to float; keep SDPA inputs homogeneous.
        y = F.scaled_dot_product_attention(
            self.q_norm(self._heads(q)).to(v.dtype), k, v, attn_mask=visible)
        return self.out(y.transpose(1, 2).reshape_as(x))


class _TorchMlp(nn.Module):
    """State-dict compatible CPU fallback for timm.layers.Mlp."""

    def __init__(self, width, hidden, drop):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(F.gelu(self.fc1(x)))))


class _FlowDiTBlock(nn.Module):
    """DiT/SiT adaLN-Zero pattern, with a third gated text attention branch.

    Architectural references: facebookresearch/DiT and willisma/SiT models.py.
    Reimplemented for chemical slots, shared text KV and per-head QK norm.
    """

    def __init__(self, width, heads, hidden, dropout, qk_norm):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = [
            nn.LayerNorm(width, elementwise_affine=False) for _ in range(3)
        ]
        self.self_attn = _Attention(width, heads, qk_norm)
        self.cross_attn = _Attention(width, heads, qk_norm, cross=True)
        try:
            from timm.layers import Mlp
        except ImportError:
            self.ffn = _TorchMlp(width, hidden, dropout)
        else:
            self.ffn = Mlp(width, hidden, drop=dropout)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(width // 2, 7 * width))
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(self, x, cond, kv, visible):
        a, b, g, h, c, d, f = self.ada_ln(cond).chunk(7, -1)
        x = x + g[:, None] * self.self_attn(_modulate(self.norm1(x), a, b))
        x = x + h[:, None] * self.cross_attn(self.norm2(x), kv, visible)
        return x + f[:, None] * self.ffn(_modulate(self.norm3(x), c, d))


class ConditionalRectifiedFlow(nn.Module):
    """Stage 3B: Straight-path Rectified Flow (Flow Matching) in compact K x d chemical latent space.

    Uses both:
    - `global_cond`: Stage-2 aligned text vector `e_text` (injected via AdaLN-Zero with timestep)
    - `text_seq`: SciBERT token-level sequence features (injected via Cross-Attention)
    and supports Classifier-Free Guidance (CFG) with safe learned null embeddings (no all-masked NaNs).
    """

    def __init__(
        self,
        num_latents: int = 32,
        latent_dim: int = 24,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 8,
        d_ff: int = 2048,
        text_seq_dim: int = 768,
        global_cond_dim: int = 256,
        dropout: float = 0.1,
        cfg_drop_prob: float = 0.10,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.num_latents = num_latents
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.text_seq_dim = text_seq_dim
        self.global_cond_dim = global_cond_dim
        self.cfg_drop_prob = cfg_drop_prob

        self.in_proj = nn.Linear(latent_dim, d_model)
        self.slot_pos = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.02)

        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.global_cond_mlp = nn.Sequential(
            nn.Linear(global_cond_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Learned unconditional embeddings for Classifier-Free Guidance (prevents all-masked softmax NaN).
        self.null_global_cond = nn.Parameter(torch.zeros(1, global_cond_dim))
        self.null_text_seq = nn.Parameter(torch.zeros(1, 1, text_seq_dim))

        self.text_kv = nn.Linear(text_seq_dim, 2 * d_model)
        self.cond_reduce = nn.Linear(d_model, d_model // 2)
        self.blocks = nn.ModuleList(
            [_FlowDiTBlock(d_model, n_heads, d_ff, dropout, qk_norm) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        self.out_proj = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _context(self, global_cond, text_seq, text_pad_mask):
        visible = None if text_pad_mask is None else ~text_pad_mask[:, None, None, :]
        kv = self.text_kv(text_seq).chunk(2, -1)
        # Key normalization differs by layer but not by ODE step.
        layers = [block.cross_attn.prepare_kv(*kv) for block in self.blocks]
        return self.global_cond_mlp(global_cond), layers, visible

    def _velocity(self, z, t, context):
        global_emb, layers, visible = context
        cond = self.time_mlp(_sinusoidal_timestep_embedding(t, self.d_model)) + global_emb
        reduced = self.cond_reduce(cond)
        x = self.in_proj(z) + self.slot_pos
        for block, kv in zip(self.blocks, layers):
            x = block(x, reduced, kv, visible)
        shift, scale = self.final_ada(cond).chunk(2, -1)
        return self.out_proj(_modulate(self.final_norm(x), shift, scale))

    def forward(self, z_t, t, global_cond, text_seq, text_pad_mask=None):
        return self._velocity(z_t, t, self._context(global_cond, text_seq, text_pad_mask))

    def compute_loss(self, z_1, global_cond, text_seq, text_pad_mask=None,
                     logit_normal_t=True, chem_proj=None, align_aux_weight=0.05):
        z_1 = z_1.float()
        z_0 = torch.randn_like(z_1)
        n, device = len(z_1), z_1.device
        t = torch.randn(n, device=device).sigmoid() if logit_normal_t else torch.rand(n, device=device)
        z_t = torch.lerp(z_0, z_1, t[:, None, None])
        drop = torch.rand(n, device=device) < (self.cfg_drop_prob if self.training else 0.)
        g = torch.where(drop[:, None], self.null_global_cond, global_cond)
        seq = torch.where(drop[:, None, None], self.null_text_seq.to(text_seq.dtype), text_seq)
        mask = text_pad_mask
        if mask is not None:
            mask = torch.where(drop[:, None], torch.arange(seq.size(1), device=device) > 0, mask)
        v = self(z_t, t, g, seq, mask).float()
        fm = F.mse_loss(v, z_1 - z_0)
        aux = fm.new_zeros(())
        if chem_proj is not None and align_aux_weight:
            # Freeze parameters, not the path from the semantic objective to v.
            with torch.amp.autocast(device.type, enabled=False):
                endpoint = z_t + (1 - t[:, None, None]) * v
                projected = chem_proj(endpoint.flatten(1))
                dist = 1 - F.cosine_similarity(projected, global_cond.float())
                aux = align_aux_weight * (t.square() * (~drop) * dist).mean()
        return dict(loss=fm + aux, flow_loss=fm.detach(), align_aux_loss=aux)

    @torch.no_grad()
    def sample(self, global_cond, text_seq, text_pad_mask=None, num_steps=40,
               cfg_scale=2., solver="heun", noise=None):
        """FP32 integration, caching static conditioning for both CFG branches."""
        if num_steps < 1 or solver not in ("heun", "diffusers_euler", "euler"):
            raise ValueError("Invalid steps or ODE solver")
        n, device = len(global_cond), global_cond.device
        z = (torch.randn(n, self.num_latents, self.latent_dim, device=device)
             if noise is None else noise.to(device=device, dtype=torch.float32))
        g, seq, mask = global_cond, text_seq, text_pad_mask
        if cfg_scale != 1:
            if mask is None:
                mask = torch.zeros(seq.shape[:2], dtype=torch.bool, device=device)
            null = torch.ones_like(mask)
            null[:, 0] = False
            mask = torch.cat((null, mask))
            g = torch.cat((self.null_global_cond.expand_as(g), g))
            seq = torch.cat((self.null_text_seq.to(seq.dtype).expand_as(seq), seq))
        ctx = self._context(g, seq, mask)

        def velocity(x, t):
            inputs = torch.cat((x, x)) if cfg_scale != 1 else x
            v = self._velocity(inputs, t.expand(len(inputs)), ctx).float()
            if cfg_scale == 1:
                return v
            uncond, cond = v.chunk(2)
            return torch.lerp(uncond, cond, cfg_scale)

        if solver == "diffusers_euler":
            from diffusers import FlowMatchEulerDiscreteScheduler
            scheduler = FlowMatchEulerDiscreteScheduler(shift=1.0)
            scheduler.set_timesteps(num_steps, device=device)
            # HF integrates descending noise fraction sigma=1-t; dz/dsigma=-v.
            for i, step in enumerate(scheduler.timesteps):
                v = velocity(z, 1 - scheduler.sigmas[i].to(device))
                z = scheduler.step(-v, step, z, return_dict=False)[0]
        else:
            ts = torch.linspace(0, 1, num_steps + 1, device=device)
            dt = 1 / num_steps
            for i in range(num_steps):
                v = velocity(z, ts[i])
                proposal = z + dt * v
                if solver == "heun":
                    z = z + .5 * dt * (v + velocity(proposal, ts[i+1]))
                else:
                    z = proposal
        return z


@torch.no_grad()
def select_best_by_alignment(
    candidate_z: torch.Tensor,
    e_text: torch.Tensor,
    chem_proj: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rerank `N` generated latent candidates per prompt using Stage-2 alignment similarity.

    Args:
        candidate_z: Generated latents of shape `(B, N, K, d)`.
        e_text: L2-normalized aligned text embeddings of shape `(B, align_dim)`.
        chem_proj: Stage-2 chemical projector mapping `(M, K*d) -> L2-norm (M, align_dim)`.

    Returns:
        `(best_z [B, K, d], best_indices [B], all_scores [B, N])`
    """
    bsz, num_cand, num_lat, lat_dim = candidate_z.shape
    flat = candidate_z.reshape(bsz * num_cand, num_lat * lat_dim)
    e_mol = F.normalize(chem_proj(flat).float(), dim=-1).view(bsz, num_cand, -1)
    e_t = F.normalize(e_text.float(), dim=-1).unsqueeze(1)
    scores = (e_mol * e_t).sum(dim=-1)  # (B, N)
    best_idx = scores.argmax(dim=-1)
    gather_idx = best_idx.view(bsz, 1, 1, 1).expand(bsz, 1, num_lat, lat_dim)
    best_z = candidate_z.gather(dim=1, index=gather_idx).squeeze(1)
    return best_z, best_idx, scores
