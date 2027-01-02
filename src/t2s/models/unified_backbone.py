"""One immutable encoder, explicitly scoped low-rank residuals and prompt-only fusion."""
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F

from .alignment import ChemTextAligner
from .verifier import CandidateVerifier
from t2s.utils.symbolic import V2, token_names

ROLES = ("align", "verifier_neuro", "verifier_smiles")
ATTENTION = ("attention.self.query", "attention.self.key", "attention.self.value",
             "attention.output.dense")
FEED_FORWARD = ("intermediate.dense", "output.dense")


class LowRank(nn.Module):
    def __init__(self, linear, rank, alpha, dropout):
        super().__init__()
        self.a = nn.Linear(linear.in_features, rank, bias=False)
        self.b = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.zeros_(self.b.weight)
        self.drop = nn.Dropout(dropout)
        self.scale = alpha / rank

    def forward(self, x):
        return self.b(self.a(self.drop(x))) * self.scale


class AdaptiveRankingGate(nn.Module):
    """No candidates or labels. Availability is applied *after* the MLP."""
    def __init__(self, dim, width=32, prior=(.25, 1., .10, .15)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Linear(width, 4))
        self.register_buffer("prior", torch.tensor(prior, dtype=torch.float))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, pooled, abstain=None):
        if pooled.ndim != 2:
            raise ValueError("Expected one pooled prompt vector per list")
        raw = self.net(F.normalize(pooled.float(), dim=-1))
        w = F.softplus(raw + self.prior.expm1().log()).clamp_min(1.e-6)
        w = w / w[:, 1:2]
        if abstain is not None:
            if abstain.shape != pooled.shape[:1] or abstain.dtype != torch.bool:
                raise ValueError("Expected a prompt-level boolean abstention mask")
            w = torch.cat((w[:, :3], w[:, 3:].masked_fill(abstain[:, None], 0.)), 1)
        return w


class VerificationHeads(nn.Module):
    symbolic_schema = V2

    def __init__(self, backbone, tokenizer, seed, dropout):
        super().__init__()
        dim = backbone.config.hidden_size
        self.chemical = nn.Embedding(len(token_names(V2)), dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
        # The existing initializer needs read access to the anchor vocabulary only.
        self.backbone = backbone
        CandidateVerifier.initialize_chemical(self, tokenizer, seed)
        del self.backbone


def count(module):
    return sum(p.numel() for p in module.parameters())


class UnifiedModel(nn.Module):
    """Own the generator text module by reference, never merge or rewrite its weights.

    Hooks return None on the generator path (no add, cast or dropout). Each call
    chooses a role in its own context. The frozen backbone always runs in eval
    mode; activation checkpointing would replay outside this scope, so reject it.
    """
    def __init__(self, text_encoder, tokenizer, projection, recipe):
        super().__init__()
        self.anchor = text_encoder.eval().requires_grad_(False)
        bert = self.anchor.backbone
        layers = bert.encoder.layer
        if getattr(bert, "is_gradient_checkpointing", False):
            raise ValueError("Disable backbone checkpointing before adapter installation")
        if hasattr(bert, "_t2s_router"):
            raise ValueError("Encoder already has an adapter router")
        self._active = ContextVar("adapter", default=None)
        self.roles = nn.ModuleDict()
        targets = {}
        for role in ROLES:
            torch.manual_seed(recipe["seed"])
            align = role == "align"
            cfg = recipe["align" if align else "verifier"]
            lora = nn.ModuleDict()
            for i in range(cfg["first_layer"], len(layers)):
                for name in ATTENTION if align else ATTENTION + FEED_FORWARD:
                    key = str(i) + "_" + name.replace(".", "_")
                    linear = layers[i].get_submodule(name)
                    targets[key] = linear
                    lora[key] = LowRank(linear, cfg["rank"], cfg["alpha"], cfg["dropout"])
            if not lora:
                raise ValueError("No adapter targets")
            heads = (ChemTextAligner(**{k: projection[k] for k in (
                "chem_in_dim", "text_in_dim", "align_dim", "proj_hidden_dim", "dropout", "init_temperature")})
                if align else VerificationHeads(bert, tokenizer, recipe["seed"], cfg["dropout"]))
            self.roles[role] = nn.ModuleDict(dict(lora=lora, heads=heads))
        gate = recipe["gate"]
        self.gate = AdaptiveRankingGate(bert.config.hidden_size, gate["width"], gate["prior"])
        for key, linear in targets.items():
            linear.register_forward_hook(self._route(key))
        bert._t2s_router = True
        self.eval()

    def _route(self, key):
        def residual(module, args, result):
            active = self._active.get()
            if active is not None and key in active:
                return result + active[key](args[0]).to(result.dtype)
        return residual

    def train(self, mode=True):
        super().train(mode)
        self.anchor.eval()
        return self

    def _call(self, adapter, fn, *args, **kwargs):
        active = self.roles[adapter]["lora"] if adapter is not None else None
        token = self._active.set(active)
        try:
            return fn(*args, **kwargs)
        finally:
            self._active.reset(token)

    def encode_text(self, input_ids, attention_mask, adapter=None):
        return self._call(adapter, self.anchor, input_ids, attention_mask)

    def verifier(self, adapter):
        if adapter not in ROLES[1:]:
            raise ValueError(adapter)
        return VerifierView(self, adapter)

    def accounting(self):
        base = count(self.anchor)
        roles = {k: {part: count(m) for part, m in role.items()} for k, role in self.roles.items()}
        # The independent verifier omits BertPooler; neither deployment needs
        # the SMILES-only control in addition to the neuro-symbolic arm.
        shared_heads = sum(roles[k]["heads"] for k in ROLES[:2])
        pool = getattr(self.anchor.backbone, "pooler", None)
        independent = 3*base - (count(pool) if pool is not None else 0) + shared_heads
        grid = base + sum(count(self.roles[k]) for k in ROLES[:2])
        return dict(base=base, triple=3*base, roles=roles, gate=count(self.gate),
                    independent=independent, grid=grid, gated=grid+count(self.gate),
                    all_with_control=count(self))


class VerifierView(nn.Module):
    """Use the exact joint embedding and scalar readout implementation."""
    symbolic_schema = V2

    def __init__(self, model, role):
        super().__init__()
        self.model, self.role = model, role
        heads = model.roles[role]["heads"]
        self.chemical, self.head = heads.chemical, heads.head
        self.backbone = model.anchor.backbone

    def forward(self, **pairs):
        return self.model._call(self.role, CandidateVerifier.forward, self, **pairs)
