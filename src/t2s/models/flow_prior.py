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
        num_latents: int = 8,
        latent_dim: int = 32,
        hidden_dim: int = 512,
        num_blocks: int = 3,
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


class _FlowDiTBlock(nn.Module):
    """AdaLN-Zero + Self-Attention + Cross-Attention block operating over K latent slots."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, text_seq_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_kv = nn.Linear(text_seq_dim, d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        # AdaLN-Zero produces (shift1, scale1, gate1, shift3, scale3, gate3).
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        text_seq: torch.Tensor,
        text_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shift1, scale1, gate1, shift3, scale3, gate3 = self.ada_ln(cond_vec).chunk(6, dim=-1)

        h1 = _modulate(self.norm1(x), shift1, scale1)
        sa_out, _ = self.self_attn(h1, h1, h1, need_weights=False)
        x = x + gate1.unsqueeze(1) * sa_out

        kv = self.cross_kv(text_seq)
        ca_out, _ = self.cross_attn(
            query=self.norm2(x),
            key=kv,
            value=kv,
            key_padding_mask=text_pad_mask,
            need_weights=False,
        )
        x = x + ca_out

        h3 = _modulate(self.norm3(x), shift3, scale3)
        x = x + gate3.unsqueeze(1) * self.ffn(h3)
        return x


class ConditionalRectifiedFlow(nn.Module):
    """Stage 3B: Straight-path Rectified Flow (Flow Matching) in compact K x d chemical latent space.

    Uses both:
    - `global_cond`: Stage-2 aligned text vector `e_text` (injected via AdaLN-Zero with timestep)
    - `text_seq`: SciBERT token-level sequence features (injected via Cross-Attention)
    and supports Classifier-Free Guidance (CFG) with safe learned null embeddings (no all-masked NaNs).
    """

    def __init__(
        self,
        num_latents: int = 8,
        latent_dim: int = 32,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 1536,
        text_seq_dim: int = 768,
        global_cond_dim: int = 256,
        dropout: float = 0.1,
        cfg_drop_prob: float = 0.10,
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

        self.blocks = nn.ModuleList(
            [_FlowDiTBlock(d_model, n_heads, d_ff, text_seq_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        self.out_proj = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        global_cond: torch.Tensor,
        text_seq: torch.Tensor,
        text_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict velocity field `v_theta(z_t, t, cond)` with shape `(B, K, latent_dim)`."""
        t_emb = self.time_mlp(_sinusoidal_timestep_embedding(t, self.d_model).to(z_t.dtype))
        c_emb = self.global_cond_mlp(global_cond)
        cond_vec = t_emb + c_emb

        x = self.in_proj(z_t) + self.slot_pos
        for blk in self.blocks:
            x = blk(x, cond_vec=cond_vec, text_seq=text_seq, text_pad_mask=text_pad_mask)

        shift, scale = self.final_ada(cond_vec).chunk(2, dim=-1)
        x = _modulate(self.final_norm(x), shift, scale)
        return self.out_proj(x)

    def _apply_cfg_dropout(
        self,
        global_cond: torch.Tensor,
        text_seq: torch.Tensor,
        text_pad_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if not self.training or self.cfg_drop_prob <= 0.0:
            return global_cond, text_seq, text_pad_mask

        bsz = global_cond.size(0)
        drop_mask = torch.rand(bsz, device=global_cond.device) < self.cfg_drop_prob
        if not drop_mask.any():
            return global_cond, text_seq, text_pad_mask

        null_g = self.null_global_cond.expand(bsz, -1).to(global_cond.dtype)
        global_cond = torch.where(drop_mask.unsqueeze(1), null_g, global_cond)

        seq_len = text_seq.size(1)
        null_s = self.null_text_seq.expand(bsz, seq_len, -1).to(text_seq.dtype)
        text_seq = torch.where(drop_mask[:, None, None], null_s, text_seq)

        if text_pad_mask is not None:
            # Keep position 0 unmasked for dropped samples so cross-attention is always finite.
            uncond_mask = torch.ones_like(text_pad_mask, dtype=torch.bool)
            uncond_mask[:, 0] = False
            text_pad_mask = torch.where(drop_mask.unsqueeze(1), uncond_mask, text_pad_mask)

        return global_cond, text_seq, text_pad_mask

    def compute_loss(
        self,
        z_1: torch.Tensor,
        global_cond: torch.Tensor,
        text_seq: torch.Tensor,
        text_pad_mask: Optional[torch.Tensor] = None,
        logit_normal_t: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Rectified Flow velocity-matching loss along `z_t = (1 - t) z_0 + t z_1`."""
        bsz = z_1.size(0)
        z_0 = torch.randn_like(z_1)
        if logit_normal_t:
            t = torch.sigmoid(torch.randn(bsz, device=z_1.device, dtype=z_1.dtype))
        else:
            t = torch.rand(bsz, device=z_1.device, dtype=z_1.dtype)

        t_view = t.view(bsz, 1, 1)
        z_t = (1.0 - t_view) * z_0 + t_view * z_1
        v_target = z_1 - z_0

        g_in, seq_in, mask_in = self._apply_cfg_dropout(global_cond, text_seq, text_pad_mask)
        v_pred = self.forward(z_t, t, global_cond=g_in, text_seq=seq_in, text_pad_mask=mask_in)
        loss = F.mse_loss(v_pred.float(), v_target.float())
        return {"loss": loss}

    @torch.no_grad()
    def sample(
        self,
        global_cond: torch.Tensor,
        text_seq: torch.Tensor,
        text_pad_mask: Optional[torch.Tensor] = None,
        num_steps: int = 40,
        cfg_scale: float = 2.2,
        solver: str = "heun",
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Integrate the learned ODE from `t=0` (Gaussian noise) to `t=1` (chemical latent)."""
        bsz = global_cond.size(0)
        device = global_cond.device
        dtype = global_cond.dtype

        z = (
            noise.to(device=device, dtype=dtype)
            if noise is not None
            else torch.randn(bsz, self.num_latents, self.latent_dim, device=device, dtype=dtype)
        )
        ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)

        use_cfg = abs(cfg_scale - 1.0) > 1e-6
        if use_cfg:
            null_g = self.null_global_cond.expand(bsz, -1).to(dtype)
            null_s = self.null_text_seq.expand(bsz, 1, -1).to(dtype)
            null_mask = torch.zeros(bsz, 1, device=device, dtype=torch.bool)

        def velocity(z_cur: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
            t_vec = t_scalar.expand(bsz)
            v_cond = self.forward(z_cur, t_vec, global_cond=global_cond, text_seq=text_seq, text_pad_mask=text_pad_mask)
            if not use_cfg:
                return v_cond
            v_uncond = self.forward(z_cur, t_vec, global_cond=null_g, text_seq=null_s, text_pad_mask=null_mask)
            return v_uncond + cfg_scale * (v_cond - v_uncond)

        solver_l = solver.lower().strip()
        for i in range(num_steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v0 = velocity(z, t0)
            if solver_l == "heun" and i < num_steps - 1:
                z_euler = z + dt * v0
                v1 = velocity(z_euler, t1)
                z = z + 0.5 * dt * (v0 + v1)
            else:
                z = z + dt * v0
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
