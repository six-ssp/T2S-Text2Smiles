"""Stage 2: Chemical Space <-> SciBERT Text Space Contrastive Alignment."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualProjector(nn.Module):
    """Two-layer LayerNorm-GELU projection head mapping into the shared L2-normalized space."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.mid = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.in_proj(x))
        h = h + self.mid(h)
        return F.normalize(self.out_proj(h).float(), dim=-1)


class SciBERTTextBackbone(nn.Module):
    """Allow only scientific language pretraining; keep SciBERT as the legacy default."""

    def __init__(
        self,
        model_name: str = "allenai/scibert_scivocab_uncased",
        freeze_layers: int = 4,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        if model_name not in {"allenai/scibert_scivocab_uncased",
                              "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
                              "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"}:
            raise ValueError("Expected pretrained SciBERT or BiomedBERT")
        self.backbone = AutoModel.from_pretrained(model_name)
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self.hidden_size = int(self.backbone.config.hidden_size)
        self._apply_freeze(freeze_layers)

    def _apply_freeze(self, freeze_layers: int) -> None:
        if freeze_layers <= 0:
            return
        for p in self.backbone.embeddings.parameters():
            p.requires_grad = False
        layers = getattr(self.backbone.encoder, "layer", [])
        for idx, layer in enumerate(layers):
            if idx < freeze_layers:
                for p in layer.parameters():
                    p.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(pooled_vec [B, 768], seq_hidden [B, L, 768])`."""
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        seq_hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (seq_hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        pooled = pooled + out.pooler_output.float()
        return pooled, seq_hidden


class ChemTextAligner(nn.Module):
    """Symmetric InfoNCE (CLIP-style) aligner between chemical latent space and text space."""

    def __init__(
        self,
        chem_in_dim: int = 768,
        text_in_dim: int = 768,
        proj_hidden_dim: int = 512,
        align_dim: int = 256,
        dropout: float = 0.1,
        init_temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.chem_proj = ResidualProjector(chem_in_dim, proj_hidden_dim, align_dim, dropout=dropout)
        self.text_proj = ResidualProjector(text_in_dim, proj_hidden_dim, align_dim, dropout=dropout)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature), dtype=torch.float32))

    def encode_chem(self, z_mol: torch.Tensor) -> torch.Tensor:
        """Project chemical latent `(B, K, d)` or `(B, K*d)` -> L2-normalized `(B, align_dim)`."""
        if z_mol.dim() == 3:
            z_mol = z_mol.flatten(start_dim=1)
        return self.chem_proj(z_mol)

    def encode_text(self, text_pooled: torch.Tensor) -> torch.Tensor:
        """Project pooled text embedding `(B, text_in_dim)` -> L2-normalized `(B, align_dim)`."""
        return self.text_proj(text_pooled)

    def compute_loss(self, z_mol: torch.Tensor, text_pooled: torch.Tensor,
                     hard: torch.Tensor | None = None, *, margin: float = .10,
                     rank_weight: float = .25) -> Dict[str, torch.Tensor]:
        """Symmetric InfoNCE; optional (B,H,K,D) negatives are local to their prompt."""
        e_mol = self.encode_chem(z_mol)
        e_text = self.encode_text(text_pooled)
        if hard is not None:
            if (hard.ndim != z_mol.ndim + 1 or hard.shape[0] != len(z_mol)
                    or hard.shape[1] < 1 or hard.shape[2:] != z_mol.shape[1:]):
                raise ValueError("Expected hard negatives [B,H,*chemical_shape]")
            e_hard = self.encode_chem(hard.flatten(0, 1)).reshape(len(z_mol), hard.size(1), -1)
        scale = self.logit_scale.float().clamp(max=math.log(100.0)).exp()
        # Autocast would otherwise downcast even explicitly FP32 operands.
        with torch.amp.autocast(e_mol.device.type, enabled=False):
            sim = e_text.float() @ e_mol.float().t()
            logits = scale * sim
            labels = torch.arange(len(z_mol), device=e_mol.device)
            loss_t2m = F.cross_entropy(logits, labels)
            loss_m2t = F.cross_entropy(logits.t(), labels)
            loss = 0.5 * (loss_t2m + loss_m2t)
            diagnostics = {}
            if hard is not None:
                neg = (e_text.float()[:, None] * e_hard.float()).sum(-1)
                gap = sim.diagonal()[:, None] - neg
                rank = F.relu(margin - gap).mean()
                extended = F.cross_entropy(torch.cat((logits, scale * neg), dim=1), labels)
                loss = .5 * (loss + extended) + rank_weight * rank
                diagnostics = dict(loss_hard=extended.detach(), loss_rank=rank.detach(),
                                   mean_gap=gap.detach().mean())

        return {
            **diagnostics,
            "loss": loss,
            "loss_t2m": loss_t2m.detach(),
            "loss_m2t": loss_m2t.detach(),
            "logit_scale": scale.detach(),
            "e_mol": e_mol.detach(),
            "e_text": e_text.detach(),
        }


@torch.no_grad()
def compute_retrieval_metrics(e_text: torch.Tensor, e_mol: torch.Tensor) -> Dict[str, float]:
    """Compute Text->Mol and Mol->Text Recall@1/5/10 on paired L2-normalized embeddings."""
    e_t = F.normalize(e_text.float(), dim=-1)
    e_m = F.normalize(e_mol.float(), dim=-1)
    sim = e_t @ e_m.t()
    n = sim.size(0)
    targets = torch.arange(n, device=sim.device)

    metrics: Dict[str, float] = {}
    for prefix, mat in (("t2m", sim), ("m2t", sim.t())):
        ranked = mat.argsort(dim=1, descending=True)
        for k in (1, 5, 10):
            kk = min(k, n)
            hits = ranked[:, :kk].eq(targets.unsqueeze(1)).any(dim=1).float().mean().item()
            metrics[f"{prefix}_r@{k}"] = hits
    return metrics
