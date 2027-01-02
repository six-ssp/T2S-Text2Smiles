"""M10-B: two calls to one decoder. The prior never receives spelling inputs."""
import math

import torch
from torch import nn


def graph_log_mass(graphs, logp):
    """One row per distinct path, one column per plan; include EOS, no length penalty."""
    if logp.ndim != 2 or not logp.size(1) or len(graphs) != len(logp):
        raise ValueError("Missing cross-plan scores")
    if not logp.isfinite().all():
        raise FloatingPointError("Nonfinite path probability")
    mixture = logp.float().logsumexp(1) - math.log(logp.size(1))
    return {g: mixture[[i for i, s in enumerate(graphs) if s == g]].logsumexp(0)
            for g in dict.fromkeys(graphs) if g}


class SharedPlan(nn.Module):
    """Use the pretrained 32->640 adapter in both directions, in native XL units."""

    def __init__(self, net, point=False):
        super().__init__()
        self.slots, width = net.latent_pos_emb.shape[1:]
        dim = net.from_latent[0].in_features
        if point:
            # Direct slot-wise MLP with the same fixed positional queries as the flow.
            self.point = nn.Sequential(nn.Linear(width, dim), nn.GELU(), nn.Linear(dim, dim))
        else:
            # Match the point MLP's second affine exactly. Time modulation is
            # broadcast, not another transformer or a molecular prediction head.
            self.time = nn.Linear(dim, dim)
            self.out = nn.Linear(width, dim)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    @staticmethod
    def slots_in(net, z):
        raw = z.float() * net.z_std + net.z_mean
        return net.from_latent(raw) + net.latent_pos_emb + net.chem_type_emb

    def memory(self, net, context, z):
        mem, pad = context
        if z is None:
            return context
        if z.shape[:2] != (len(mem), self.slots):
            raise ValueError("Plan shape changed")
        return torch.cat((mem[:, :1], self.slots_in(net, z), mem[:, 1+self.slots:]), 1), pad

    def text(self, context):
        mem, pad = context
        return mem[:, 1+self.slots:], pad[:, 1+self.slots:]

    def predict_point(self, net, context):
        txt, mask = self.text(context)
        mean = txt.masked_fill(mask.unsqueeze(2), 0).sum(1) / (~mask).sum(1, keepdim=True)
        return self.point(mean[:, None] + net.latent_pos_emb).float()

    def velocity(self, net, context, zt, time):
        txt, mask = self.text(context)
        half = txt.size(-1) // 2
        freq = torch.arange(half, device=txt.device) / half
        phase = 1000 * time.reshape(-1, 1) * torch.exp(-math.log(10000) * freq)
        wave = torch.cat((phase.sin(), phase.cos()), 1)
        correction = self.time(wave[:, :self.time.in_features])
        wave = wave + torch.nn.functional.pad(correction, (0, wave.size(1)-correction.size(1)))
        x = self.slots_in(net, zt) + wave[:, None]
        hidden = net.decoder(x, txt, memory_key_padding_mask=mask)
        return self.out(net.dec_norm(hidden)).float()

    @torch.no_grad()
    def sample(self, net, context, noise, steps=4):
        z = noise.float()
        for i in range(steps):
            t = z.new_full((len(z),), i / steps)
            z = z + self.velocity(net, context, z, t) / steps
        if not z.isfinite().all():
            raise FloatingPointError("Nonfinite prior")
        return z


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from m10_pilots import smoke
    smoke()
