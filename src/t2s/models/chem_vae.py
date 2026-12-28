"""Stage 1: Perceiver-Bottleneck Chemical VAE (builds compact K x d chemical latent space)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceiverBlock(nn.Module):
    """Pre-normalized latent cross-attention, slot self-attention and FFN."""

    def __init__(self, width, heads, hidden, dropout):
        super().__init__()
        self.cross_norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.self_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden),
                                nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, slots, memory, pad_mask):
        slots = slots + self.drop(self.cross(self.cross_norm(slots), memory, memory,
                                             key_padding_mask=pad_mask, need_weights=False)[0])
        x = self.self_norm(slots)
        slots = slots + self.drop(self.attn(x, x, x, need_weights=False)[0])
        return slots + self.drop(self.ff(slots))


class PerceiverChemVAE(nn.Module):
    """Transformer VAE with 32 x 24 latent coordinates by default."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int = 0,
        max_len: int = 256,
        d_model: int = 384,
        n_heads: int = 6,
        n_enc_layers: int = 6,
        n_dec_layers: int = 6,
        d_ff: int = 1536,
        dropout: float = 0.05,
        num_latents: int = 32,
        latent_dim: int = 24,
        num_bottleneck_layers: int = 2,
        kl_free_bits: float = 0.,
        logvar_min: float = -12.,
        logvar_max: float = 0.,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.max_len = max_len
        self.d_model = d_model
        self.num_latents = num_latents
        self.latent_dim = latent_dim
        self.kl_free_bits = kl_free_bits
        if not logvar_min < logvar_max:
            raise ValueError("Invalid log variance bounds")
        self.logvar_min, self.logvar_max = logvar_min, logvar_max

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
        self.latent_queries = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.25)
        self.blocks = nn.ModuleList(
            PerceiverBlock(d_model, n_heads, d_ff, dropout) for _ in range(num_bottleneck_layers)
        )
        self.latent_norm = nn.LayerNorm(d_model)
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
        for block in self.blocks:
            q = block(q, h, pad_mask)
        q = self.latent_norm(q)
        mu = self.to_mu(q)
        logvar = self.to_logvar(q).clamp(self.logvar_min, self.logvar_max)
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

    @staticmethod
    def kl_per_dim(mu, logvar):
        lv = logvar.float()
        return 0.5 * (mu.float().square() + lv.exp() - 1 - lv)

    def compute_loss(
        self,
        input_ids: Optional[torch.Tensor] = None,
        aug_input_ids: Optional[torch.Tensor] = None,
        kl_beta: float = 1e-5,
        inv_weight: float = 0.05,
        *,
        enc_input_ids: Optional[torch.Tensor] = None,
        dec_target_ids: Optional[torch.Tensor] = None,
        pair_mask: Optional[torch.Tensor] = None,
        pair_indices: Optional[torch.Tensor] = None,
        kl_free_bits: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Cosine distance to the opposite view, optionally on compact ChEBI-only pairs."""
        enc = enc_input_ids if enc_input_ids is not None else input_ids
        if enc is None:
            raise ValueError("Expected enc_input_ids or input_ids")
        target = dec_target_ids if dec_target_ids is not None else enc
        mu, logvar = self.encode(enc)
        logits = self.decode_logits(self.reparameterize(mu, logvar), target[:, :-1])
        recon = F.cross_entropy(logits.flatten(0, 1), target[:, 1:].reshape(-1),
                                ignore_index=self.pad_id)
        kl = self.kl_per_dim(mu, logvar)
        floor = self.kl_free_bits if kl_free_bits is None else kl_free_bits
        kl_loss = kl.clamp_min(floor).mean()
        inv = kl.new_zeros(())
        if aug_input_ids is not None and inv_weight > 0:
            other, _ = self.encode(aug_input_ids)
            paired = mu if pair_indices is None else mu.index_select(0, pair_indices)
            errors = 1 - F.cosine_similarity(paired.float().flatten(1), other.float().flatten(1), dim=-1)
            if pair_mask is None:
                inv = errors.mean()
            else:
                inv = (errors * pair_mask).sum() / pair_mask.sum().clamp_min(1)
        return {
            "loss": recon + kl_beta * kl_loss + inv_weight * inv,
            "recon_loss": recon.detach(), "kl_loss": kl_loss.detach(),
            "kl_raw": kl.detach().mean(), "inv_loss": inv.detach(),
        }

    @staticmethod
    def _increment(layer, x, memory, cache, visible, memory_visible=None):
        """One pre-LN decoder step. Cache self K/V and static cross K/V at inference."""
        def attend(attn, inputs, context, name, mask=None):
            width = inputs.size(-1)
            heads = attn.num_heads

            def split(t):
                return t.view(t.size(0), t.size(1), heads, width // heads).transpose(1, 2)

            w, b = attn.in_proj_weight, attn.in_proj_bias
            if context is None:
                q, k, v = F.linear(inputs, w, b).chunk(3, -1)
                if name in cache:
                    old_k, old_v = cache[name]
                    k, v = torch.cat((old_k, k), 1), torch.cat((old_v, v), 1)
                cache[name] = k, v
            else:
                q = F.linear(inputs, w[:width], b[:width])
                if name not in cache:
                    cache[name] = F.linear(context, w[width:], b[width:]).chunk(2, -1)
                k, v = cache[name]
            y = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
            return attn.out_proj(y.transpose(1, 2).reshape_as(inputs))

        x = x + attend(layer.self_attn, layer.norm1(x), None, "self", visible)
        x = x + attend(layer.multihead_attn, layer.norm2(x), memory, "cross", memory_visible)
        return x + layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))

    @torch.no_grad()
    def decode_greedy(
        self,
        z: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Greedy decoding. Only use incremental KV caching with dropout off."""
        steps = min(max_len or self.max_len, self.max_len)
        generated = torch.full((len(z), 1), bos_id, dtype=torch.long, device=z.device)
        finished = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        if not self.training:
            memory = self.from_latent(z) + self.latent_pos_emb
            caches = [{} for _ in self.decoder.layers]
        for i in range(steps - 1):
            if self.training:
                logits = self.decode_logits(z, generated)
            else:
                x = self.token_emb(generated[:, -1:]) + self.pos_emb.weight[i]
                visible = generated[:, None, None, :].ne(self.pad_id)
                for layer, cache in zip(self.decoder.layers, caches):
                    x = self._increment(layer, x, memory, cache, visible)
                logits = self.lm_head(self.dec_norm(x))
            token = logits[:, -1].argmax(-1).masked_fill(finished, self.pad_id)
            generated = torch.cat((generated, token[:, None]), 1)
            finished |= token.eq(eos_id)
            if finished.all():
                break
        return generated
