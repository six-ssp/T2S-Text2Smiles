"""M8-2: a jointly trained text-to-molecule bridge and a mode-conditioned decoder.

The frozen Stage-1 encoder is deliberately not a child of the generator. Its
only input is the canonical spelling, even when the decoder sees a random one.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .hybrid_decoder import ChemicalLatentHybridDecoder


class EOSCalibration(nn.Linear):
    """Opt-in yes/no readout; historical generators gain no state-dict entries."""

    def __init__(self, width):
        super().__init__(width, 2)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, hidden):
        yes, no = super().forward(hidden).float().unbind(-1)
        return yes - no


class TextToMolBridge(nn.Module):
    """Predict standardized posterior means by attending to live text tokens."""

    def __init__(self, num_latents=48, latent_dim=32, d_model=512, n_heads=8):
        super().__init__()
        self.mol_queries = nn.Parameter(torch.randn(1, num_latents, d_model) * .02)
        # Independent initialization. Each pre-LN block does slot self-attention,
        # masked text cross-attention and a position-wise feed-forward update.
        self.blocks = nn.ModuleList(
            nn.TransformerDecoderLayer(d_model, n_heads, 4*d_model, dropout=.1,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2)
        )
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, latent_dim))

    def forward(self, txt, pad):
        slots = self.mol_queries.expand(len(txt), -1, -1)
        for block in self.blocks:
            slots = block(slots, txt, memory_key_padding_mask=pad)
        return self.out(slots)


@torch.no_grad()
def _positions(old, length):
    """Keep every shared row bit-for-bit; match the last 16 rows' RMS scale."""
    if length < 2:
        raise ValueError("Need at least BOS and EOS")
    base = old.weight.detach()
    n, width = base.shape
    if length <= n:  # tiny CPU models need not use all Stage-1 positions
        weight = base[:length].clone()
    else:
        tail = base[-16:].float()
        step = torch.arange(1, length-n+1, device=base.device).float()[:, None]
        axis = torch.arange(width, device=base.device).float() / width
        wave = torch.sin(2*math.pi*axis + step*torch.exp(-math.log(10000.)*axis))
        wave = F.layer_norm(wave, (width,), eps=1e-8)
        extra = tail.mean() + tail.std(unbiased=False)*wave
        weight = torch.cat([base, extra.to(base.dtype)])
    return nn.Embedding.from_pretrained(weight, freeze=False)


class DualSpaceChemGenerator(ChemicalLatentHybridDecoder):
    """Reuse the Stage-1 decoder copy and the M7 KV cache, never an MLP prior."""

    def __init__(self, vae, text, text_dim, z_mean, z_std, chem_drop_prob=.10,
                 max_mol_len=384):
        # The caller supplies a *separate* text tower, not the frozen reward model.
        super().__init__(vae, text.requires_grad_(True), text_dim, z_mean, z_std, chem_drop_prob)
        self.pos_emb = _positions(self.pos_emb, max_mol_len)
        self.max_len = max_mol_len
        self.mode_emb = nn.Embedding(2, vae.d_model)
        nn.init.normal_(self.mode_emb.weight, std=.02)
        self.bridge = TextToMolBridge(vae.num_latents, vae.latent_dim, vae.d_model,
                                      self.decoder.layers[0].self_attn.num_heads)
        if (not torch.isfinite(self.z_mean).all() or not torch.isfinite(self.z_std).all()
                or (self.z_std <= 0).any()):
            raise ValueError("Expected finite Stage-1 statistics with positive scale")

    @torch.no_grad()
    def canonical_targets(self, vae, canonical_ids):
        """Use inside the run's autocast context. Never encode truncated molecules."""
        if vae.training:
            raise ValueError("The Stage-1 anchor must be in eval mode")
        valid = canonical_ids[:, vae.max_len:].eq(vae.pad_id).all(dim=1)
        valid &= canonical_ids[:, 0].ne(vae.pad_id)
        selected = canonical_ids[valid, :vae.max_len]
        z = self.z_mean.new_zeros(len(canonical_ids), vae.num_latents, vae.latent_dim)
        if len(selected):
            mu, _ = vae.encode(selected)
            z[valid] = (mu.float() - self.z_mean) / self.z_std
        return z, valid

    @staticmethod
    def anchor_loss(z_pred, z_target, z_valid_mask):
        if z_target.shape != z_pred.shape or z_valid_mask.shape != (len(z_pred),):
            raise ValueError("Expected aligned latent tensors and one mask entry per prompt")
        if z_valid_mask.dtype != torch.bool:
            raise ValueError("Expected a boolean canonical eligibility mask")
        pred = z_pred[z_valid_mask].float()
        if not len(pred):
            # Long-only minibatches still train via CE. Never take an empty mean.
            return pred.sum(), pred.new_zeros(())
        target = z_target[z_valid_mask].float()
        l1 = F.smooth_l1_loss(pred, target, beta=.5)
        cosine = F.cosine_similarity(pred.mean(1), target.mean(1), dim=-1).mean()
        return l1 + .5*(1-cosine), cosine

    def memory(self, ids, attention_mask, mode_id=0, drop_bridge=False, *, return_latents=False,
               skip_bridge=False):
        """Order: one spelling-mode token, K chemical slots, unpooled text."""
        _, seq = self.text(ids, attention_mask)
        txt = self.text_proj(seq) + self.text_type_emb
        txt_pad = ~attention_mask.bool()
        modes = torch.as_tensor(mode_id, dtype=torch.long, device=ids.device).expand(len(ids))
        mode = self.mode_emb(modes).unsqueeze(1)
        if skip_bridge and return_latents:
            raise ValueError("Skipped bridge cannot return a prediction")
        z_pred = None if skip_bridge else self.bridge(txt, txt_pad)
        if drop_bridge or skip_bridge:
            chem = self.null_chem_mem.expand(len(ids), -1, -1)
        else:
            mu_pred = z_pred.float()*self.z_std + self.z_mean
            chem = self.from_latent(mu_pred.to(txt.dtype)) + self.latent_pos_emb + self.chem_type_emb
            if self.training and self.chem_drop_prob:
                drop = torch.rand(len(ids), 1, 1, device=ids.device) < self.chem_drop_prob
                chem = torch.where(drop, self.null_chem_mem, chem)
        mem = torch.cat([mode, chem, txt], dim=1)
        pad = F.pad(txt_pad, (1+chem.size(1), 0), value=False)
        return (mem, pad, z_pred) if return_latents else (mem, pad)

    def forward(self, ids, attention_mask, prefix, mode_id=0, drop_bridge=False, *, skip_bridge=False):
        mem, pad = self.memory(ids, attention_mask, mode_id, drop_bridge, skip_bridge=skip_bridge)
        return self._prefix_logits(mem, pad, prefix)

    def compute_loss(self, ids, attention_mask, target, z_target, z_valid_mask, mode_id=0,
                     label_smoothing=.03, lambda_anchor=.20):
        mem, pad, z_pred = self.memory(ids, attention_mask, mode_id, return_latents=True)
        logits = self._prefix_logits(mem, pad, target[:, :-1])
        ce = F.cross_entropy(logits.float().flatten(0, 1), target[:, 1:].reshape(-1),
                             ignore_index=self.pad_id, label_smoothing=label_smoothing)
        anchor, cosine = self.anchor_loss(z_pred, z_target, z_valid_mask)
        return dict(loss=ce + lambda_anchor*anchor, loss_ce=ce,
                    loss_anchor=anchor, bridge_cos=cosine)

    def sequence_logprobs(self, ids, attention_mask, seq, mode_id=0):
        """Score [B,G,T] or grouped [B*G,T] spellings with one encoder graph per prompt.

        Returns flat per-token log probabilities and a non-pad mask [B*G,T-1]
        including EOS, plus z_pred [B,K,D] for the policy's anchor loss.
        Use eval() without no_grad() for deterministic policy gradients.
        """
        if not len(ids) or seq.ndim not in (2, 3) or seq.size(-1) < 2:
            raise ValueError("Expected non-empty prompts and sequences with T >= 2")
        if seq.ndim == 3:
            if len(seq) != len(ids):
                raise ValueError("Expected one sequence group per prompt")
            seq = seq.flatten(0, 1)
        groups, rem = divmod(len(seq), len(ids))
        if not groups or rem:
            raise ValueError("Sequence count must be a positive multiple of prompt count")
        mem, pad, z_pred = self.memory(ids, attention_mask, mode_id, return_latents=True)
        if groups > 1:
            mem = mem.repeat_interleave(groups, 0)
            pad = pad.repeat_interleave(groups, 0)
        logits = self._prefix_logits(mem, pad, seq[:, :-1])
        labels = seq[:, 1:]
        selected = logits.float().log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        return selected, labels.ne(self.pad_id), z_pred

    @torch.no_grad()
    def decode_beam(self, ids, attention_mask, bos_id, eos_id, beam_size=5,
                    length_penalty=.6, max_len=None, *, mode_id=0, drop_bridge=False,
                    return_trace=False, skip_bridge=False):
        if self.training:
            raise RuntimeError("Call eval() before cached inference")
        if max_len is not None and max_len < 2:
            raise ValueError("Need at least BOS and EOS")
        mem, pad = self.memory(ids, attention_mask, mode_id, drop_bridge, skip_bridge=skip_bridge)
        return self._beam_from_memory(ids, mem, pad, bos_id, eos_id, beam_size,
                                      length_penalty, max_len, return_trace)

    def decode_greedy(self, ids, attention_mask, bos_id, eos_id, max_len=None, *,
                      mode_id=0, drop_bridge=False, skip_bridge=False):
        return self.decode_beam(ids, attention_mask, bos_id, eos_id, beam_size=1,
                                max_len=max_len, mode_id=mode_id, drop_bridge=drop_bridge,
                                skip_bridge=skip_bridge)[0][:, 0]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    from .chem_vae import PerceiverChemVAE

    class TinyText(nn.Embedding):
        def forward(self, ids, mask):
            seq = super().forward(ids)
            return seq.mean(1), seq

    torch.set_num_threads(2)
    teacher = PerceiverChemVAE(20, max_len=8, d_model=16, n_heads=2, d_ff=32,
                               num_latents=4, latent_dim=4, n_enc_layers=1, n_dec_layers=1)
    teacher.eval().requires_grad_(False)
    net = DualSpaceChemGenerator(teacher, TinyText(20, 16), 16, 0., 1., max_mol_len=12)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    canonical = torch.tensor([[1, 4, 5, 2]])
    latent, valid = net.canonical_targets(teacher, canonical)
    for mode_id in (0, 1):
        opt.zero_grad(set_to_none=True)
        target = torch.tensor([[1, 5, 4, 2]]) if mode_id else canonical
        result = net.compute_loss(canonical, canonical.ne(0), target, latent, valid, mode_id)
        assert torch.isfinite(result["loss"])
        result["loss"].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
