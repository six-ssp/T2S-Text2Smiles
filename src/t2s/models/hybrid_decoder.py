"""Stage 4: trainable chemical decoder with text and predicted latent memories."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .chem_vae import PerceiverChemVAE


class ChemicalLatentHybridDecoder(nn.Module):
    """Copy Stage 1 decoder weights, taking ownership of a separate Stage 2 text tower."""

    def __init__(self, vae, text, text_dim, z_mean, z_std, chem_drop_prob=.15):
        super().__init__()
        if not 0 <= chem_drop_prob <= 1:
            raise ValueError("Invalid prior dropout")
        self.chem_drop_prob = chem_drop_prob
        self.pad_id, self.max_len = vae.pad_id, vae.max_len
        for key in ("token_emb", "pos_emb", "emb_drop", "from_latent", "latent_pos_emb",
                    "decoder", "dec_norm", "lm_head"):
            setattr(self, key, deepcopy(getattr(vae, key)).requires_grad_(True))
        self.text = text
        if hasattr(text, "backbone"):
            text.backbone.pooler.requires_grad_(False)  # only token states feed the decoder
        d = vae.d_model
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d),
                                       nn.GELU(), nn.Dropout(.1), nn.Linear(d, d))
        self.register_buffer("z_mean", torch.as_tensor(z_mean).float().clone())
        self.register_buffer("z_std", torch.as_tensor(z_std).float().clone())
        self.chem_type_emb = nn.Parameter(torch.zeros(1, 1, d))
        self.text_type_emb = nn.Parameter(torch.randn(1, 1, d)*.02)
        self.null_chem_mem = nn.Parameter(torch.randn_like(self.latent_pos_emb)*.02)

    def memory(self, ids, attention_mask, z_chem):
        _, seq = self.text(ids, attention_mask)
        txt = self.text_proj(seq) + self.text_type_emb
        null = self.null_chem_mem.expand(len(ids), -1, -1)
        if z_chem is None:
            chem = null
        else:
            mu = z_chem.float()*self.z_std + self.z_mean
            chem = self.from_latent(mu) + self.latent_pos_emb + self.chem_type_emb
            if self.training:
                drop = torch.rand(len(ids), 1, 1, device=ids.device) < self.chem_drop_prob
                chem = torch.where(drop, null, chem)
        pad = F.pad(~attention_mask.bool(), (chem.size(1), 0), value=False)
        return torch.cat([chem, txt], 1), pad

    def forward(self, ids, attention_mask, z_chem, prefix):
        mem, pad = self.memory(ids, attention_mask, z_chem)
        return self._prefix_logits(mem, pad, prefix)

    def _prefix_logits(self, mem, pad, prefix):
        return self.lm_head(self.prefix_hidden(mem, pad, prefix))

    def prefix_hidden(self, mem, pad, prefix):
        n = prefix.size(1)
        x = self.emb_drop(self.token_emb(prefix) + self.pos_emb.weight[:n])
        causal = torch.ones(n, n, device=prefix.device, dtype=torch.bool).triu(1)
        out = self.decoder(x, mem, tgt_mask=causal, tgt_key_padding_mask=prefix.eq(self.pad_id),
                           memory_key_padding_mask=pad)
        return self.dec_norm(out)

    def eos_hidden(self, mem, pad, seq, eos_id, *, hidden=None):
        """Read *after* EOS, not the state predicting EOS. No extra position."""
        if seq.ndim != 2 or not 2 <= seq.size(1) <= self.max_len:
            raise ValueError("Expected complete, untruncated molecules")
        idx = torch.arange(len(seq), device=seq.device)
        last = seq.ne(self.pad_id).sum(1) - 1
        valid = ((last >= 1) & seq[idx, last].eq(eos_id) & seq.eq(eos_id).sum(1).eq(1)
                 & ~((seq[:, :-1] == self.pad_id) & seq[:, 1:].ne(self.pad_id)).any(1))
        if not valid.all():
            raise ValueError("Expected one terminal EOS then right padding")
        if hidden is None:
            hidden = self.prefix_hidden(mem, pad, seq)
        return hidden[idx, last]

    def sequence_logprobs(self, ids, attention_mask, z_chem, seq):
        """Raw policy logp, non-pad mask and entropy, all [B*G, T-1].

        Pass one prompt per group and [B,G,T] rollouts to share the text graph.
        As in forward(), call eval() to disable stochastic dropout; this does
        not disable gradients. EOS is scored; the pads following it are not.
        """
        if seq.ndim not in (2, 3) or seq.size(-1) < 2 or not len(ids):
            raise ValueError("Expected non-empty prompts and [N,T] or [B,G,T] sequences with T >= 2")
        if seq.ndim == 3:
            if len(seq) != len(ids) or seq.size(1) < 1:
                raise ValueError("Expected one prompt per group")
            seq = seq.flatten(0, 1)
        groups, remainder = divmod(len(seq), len(ids))
        if not groups or remainder:
            raise ValueError("Sequence count must be a positive multiple of prompt count")
        mem, pad = self.memory(ids, attention_mask, z_chem)
        if groups > 1:
            mem = mem.repeat_interleave(groups, 0)
            pad = pad.repeat_interleave(groups, 0)
        logits = self._prefix_logits(mem, pad, seq[:, :-1])
        logp = logits.float().log_softmax(-1)
        next_ids = seq[:, 1:]
        selected = logp.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
        entropy = -(logp.exp() * logp).sum(-1)
        return selected, next_ids.ne(self.pad_id), entropy

    @torch.no_grad()
    def sample_group(self, ids, attention_mask, z_chem, bos_id, eos_id, group_size=8,
                     temperature=.85, top_p=.95, top_k=0, max_len=None, generator=None):
        """Sample independent [B,G,T] rollouts with shared prompts and cached KV."""
        if self.training:
            raise RuntimeError("Call eval() before cached inference")
        if (group_size < 1 or not math.isfinite(temperature) or temperature <= 0
                or not 0 < top_p <= 1 or top_k < 0 or (max_len is not None and max_len < 2)):
            raise ValueError("Invalid sampling parameters")
        if len({self.pad_id, bos_id, eos_id}) != 3:
            raise ValueError("BOS, EOS and PAD must be distinct")
        mem, pad = self.memory(ids, attention_mask, z_chem)
        mem = mem.repeat_interleave(group_size, 0)
        visible = (~pad).repeat_interleave(group_size, 0)[:, None, None, :]
        caches = [{} for _ in self.decoder.layers]
        n = len(ids) * group_size
        steps = min(max_len or self.max_len, self.max_len)
        seq = ids.new_full((n, steps), self.pad_id)
        seq[:, 0] = bos_id
        done = torch.zeros(n, device=ids.device, dtype=torch.bool)
        for i in range(1, steps):
            x = self.token_emb(seq[:, i-1:i]) + self.pos_emb.weight[i-1]
            for layer, cache in zip(self.decoder.layers, caches):
                x = PerceiverChemVAE._increment(layer, x, mem, cache, None, visible)
            logits = self.lm_head(self.dec_norm(x[:, 0])).float() / temperature
            logits[:, self.pad_id] = -torch.inf
            logits[:, bos_id] = -torch.inf
            order = None
            if top_k:
                logits, order = logits.topk(min(top_k, logits.size(-1)-2), dim=-1)
            elif top_p < 1:
                logits, order = logits.sort(dim=-1, descending=True)
            probs = logits.softmax(-1)
            if top_p < 1:
                # Include the token that reaches the nucleus threshold.
                probs[:, 1:].masked_fill_(probs.cumsum(-1)[:, :-1] >= top_p, 0.)
            choice = torch.multinomial(probs, 1, generator=generator)
            if order is not None:
                choice = order.gather(-1, choice)
            token = choice.squeeze(-1).masked_fill(done, self.pad_id)
            seq[:, i] = token
            done |= token.eq(eos_id)
            if done.all():
                return seq[:, :i+1].view(len(ids), group_size, i+1)
        return seq.view(len(ids), group_size, steps)

    def compute_loss(self, ids, attention_mask, z_chem, target, label_smoothing=.05):
        logits = self(ids, attention_mask, z_chem, target[:, :-1])
        return F.cross_entropy(logits.float().flatten(0, 1), target[:, 1:].reshape(-1),
                               ignore_index=self.pad_id, label_smoothing=label_smoothing)

    @torch.no_grad()
    def decode_beam(self, ids, attention_mask, z_chem, bos_id, eos_id, beam_size=5,
                    length_penalty=.6, max_len=None, *, return_trace=False):
        """Return sorted [batch, beam, tokens] and normalized log probabilities.

        Length includes EOS but not BOS or post-EOS padding. Finished beams keep
        their score. Cross keys are identical within a prompt; only self KV move.
        Optionally return raw logp, lengths, and parent slots [B,K,step].
        """
        if self.training:
            raise RuntimeError("Call eval() before cached inference")
        mem, pad = self.memory(ids, attention_mask, z_chem)
        return self._beam_from_memory(ids, mem, pad, bos_id, eos_id, beam_size,
                                      length_penalty, max_len, return_trace)

    def _beam_from_memory(self, ids, mem, pad, bos_id, eos_id, beam_size,
                          length_penalty, max_len, return_trace, *, trace_tokens=False):
        """Cached search shared by the fixed-prior and trainable-bridge generators."""
        b, k = len(ids), beam_size
        if k < 1 or k > self.lm_head.out_features-2:
            raise ValueError("Invalid beam width")
        mem = mem.repeat_interleave(k, 0)
        visible = (~pad).repeat_interleave(k, 0)[:, None, None, :]
        caches = [{} for _ in self.decoder.layers]
        seq = ids.new_full((b*k, 1), bos_id)
        logp = mem.new_full((b, k), -torch.inf, dtype=torch.float32)
        logp[:, 0] = 0.
        length = ids.new_zeros((b, k))
        done = length.bool()
        parents = []
        emissions = []
        offset = torch.arange(b, device=ids.device)[:, None]*k
        for i in range(min(max_len or self.max_len, self.max_len)-1):
            x = self.token_emb(seq[:, -1:]) + self.pos_emb.weight[i]
            for layer, cache in zip(self.decoder.layers, caches):
                x = PerceiverChemVAE._increment(layer, x, mem, cache, None, visible)
            lp = self.lm_head(self.dec_norm(x[:, 0])).float().log_softmax(-1).view(b, k, -1)
            lp[:, :, bos_id] = -torch.inf
            lp.masked_fill_(done[:, :, None], -torch.inf)
            lp[:, :, self.pad_id] = torch.where(done, 0., -torch.inf)
            raw = logp.unsqueeze(-1) + lp
            length = length + (~done).long()
            norm = raw / length.float().pow(length_penalty).unsqueeze(-1)
            _, choice = norm.flatten(1).topk(k, dim=1)
            parent, token = choice // lp.size(-1), choice % lp.size(-1)
            if return_trace:
                parents.append(parent)
                if trace_tokens:
                    emissions.append(token)
            logp = raw.flatten(1).gather(1, choice)
            length = length.gather(1, parent)
            done = done.gather(1, parent) | token.eq(eos_id)
            take = (offset + parent).flatten()
            seq = torch.cat([seq.index_select(0, take), token.reshape(-1, 1)], 1)
            if k > 1:
                for cache in caches:
                    cache["self"] = tuple(t.index_select(0, take) for t in cache["self"])
            if done.all():
                break
        result = seq.view(b, k, -1), logp/length.clamp_min(1).float().pow(length_penalty)
        if return_trace:
            trace = dict(raw_logp=logp, lengths=length, parents=torch.stack(parents, dim=-1))
            if trace_tokens:
                trace["emissions"] = torch.stack(emissions, dim=-1)
            return (*result, trace)
        return result

    def decode_greedy(self, ids, attention_mask, z_chem, bos_id, eos_id, max_len=None):
        return self.decode_beam(ids, attention_mask, z_chem, bos_id, eos_id,
                                beam_size=1, max_len=max_len)[0][:, 0]
