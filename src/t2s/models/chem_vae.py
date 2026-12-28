"""Stage 1: Perceiver-Bottleneck Chemical VAE (builds compact K x d chemical latent space)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceiverChemVAE(nn.Module):
    """Transformer VAE with learned latent query bottleneck (K slots x latent_dim).

    Compared to LDMol's 127x64 position-locked latent (8,128 dims), a K=8 x d=32
    bottleneck (256 dims total) preserves fine-grained chemical topology via decoder
    cross-attention while remaining permutation-invariant and compact enough for
    fast Stage-2 alignment and single-T4 Stage-3 Flow Matching.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_id: int = 0,
        max_len: int = 128,
        d_model: int = 384,
        n_heads: int = 6,
        n_enc_layers: int = 6,
        n_dec_layers: int = 6,
        d_ff: int = 1536,
        dropout: float = 0.1,
        num_latents: int = 8,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.max_len = max_len
        self.d_model = d_model
        self.num_latents = num_latents
        self.latent_dim = latent_dim

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d_model)

        # Learned Perceiver-style latent queries cross-attending to encoded molecule tokens.
        self.latent_queries = nn.Parameter(torch.randn(1, num_latents, d_model) * (1.0 / math.sqrt(d_model)))
        self.latent_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.latent_norm1 = nn.LayerNorm(d_model)
        self.latent_ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.latent_norm2 = nn.LayerNorm(d_model)

        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)

        # Up-project latent tokens back to decoder memory width.
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.latent_pos_emb = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.02)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_dec_layers)
        self.dec_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    @property
    def flat_latent_dim(self) -> int:
        return self.num_latents * self.latent_dim

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        return self.emb_drop(self.token_emb(input_ids) + self.pos_emb(pos))

    def encode(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode token IDs `(B, L)` into posterior `(mu, logvar)` of shape `(B, K, latent_dim)`."""
        pad_mask = input_ids.eq(self.pad_id)
        x = self._embed_tokens(input_ids)
        h = self.enc_norm(self.encoder(x, src_key_padding_mask=pad_mask))

        q = self.latent_queries.expand(input_ids.size(0), -1, -1)
        attn_out, _ = self.latent_attn(
            query=self.latent_norm1(q),
            key=h,
            value=h,
            key_padding_mask=pad_mask,
            need_weights=False,
        )
        q = q + attn_out
        q = q + self.latent_ffn(self.latent_norm2(q))

        mu = self.to_mu(q)
        logvar = self.to_logvar(q).clamp(-10.0, 10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode_logits(self, z: torch.Tensor, dec_input_ids: torch.Tensor) -> torch.Tensor:
        """Teacher-forced causal decoding from latent `z (B, K, latent_dim)`."""
        seq_len = dec_input_ids.size(1)
        memory = self.from_latent(z) + self.latent_pos_emb
        tgt = self._embed_tokens(dec_input_ids)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=dec_input_ids.device, dtype=torch.bool), diagonal=1)
        tgt_pad_mask = dec_input_ids.eq(self.pad_id)
        out = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
        )
        return self.lm_head(self.dec_norm(out))

    def forward(
        self,
        input_ids: torch.Tensor,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        mu, logvar = self.encode(input_ids)
        z = self.reparameterize(mu, logvar, deterministic=deterministic)
        dec_in = input_ids[:, :-1]
        logits = self.decode_logits(z, dec_in)
        return {"logits": logits, "mu": mu, "logvar": logvar, "z": z}

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        aug_input_ids: Optional[torch.Tensor] = None,
        kl_beta: float = 5e-4,
        inv_weight: float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        """Compute CE reconstruction + KL regularization + optional SMILES-enumeration invariance."""
        out = self.forward(input_ids, deterministic=False)
        logits = out["logits"]
        targets = input_ids[:, 1:]

        recon_loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1),
            ignore_index=self.pad_id,
        )
        # Compute KL in FP32 for numerical stability under T4 FP16 AMP.
        mu_f = out["mu"].float()
        logvar_f = out["logvar"].float()
        kl_loss = -0.5 * torch.mean(1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp())

        inv_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        if aug_input_ids is not None and inv_weight > 0.0:
            mu_aug, _ = self.encode(aug_input_ids)
            inv_loss = F.mse_loss(mu_f, mu_aug.float())

        total_loss = recon_loss + kl_beta * kl_loss + inv_weight * inv_loss
        return {
            "loss": total_loss,
            "recon_loss": recon_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "inv_loss": inv_loss.detach(),
        }

    @torch.no_grad()
    def decode_greedy(
        self,
        z: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressively decode latent tensor `z (B, K, latent_dim)` into token IDs."""
        steps = min(max_len or self.max_len, self.max_len)
        bsz = z.size(0)
        device = z.device
        generated = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for _ in range(steps - 1):
            logits = self.decode_logits(z, generated)
            next_tok = logits[:, -1, :].argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_id), next_tok)
            generated = torch.cat([generated, next_tok.unsqueeze(1)], dim=1)
            finished = finished | next_tok.eq(eos_id)
            if finished.all():
                break
        return generated
