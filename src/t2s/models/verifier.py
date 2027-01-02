"""Joint text/candidate cross-encoder. The scoring API has no reference inputs."""
from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

SCIBERT = "allenai/scibert_scivocab_uncased"
BIOMEDBERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
ARMS = ("smiles_only", "neuro_symbolic")
ARMS_V2 = ("smiles_only_v2", "neuro_symbolic_v2")
MAX_PROMPT = 222
MAX_PAIR = 512


def _backbone(name):
    if name == SCIBERT:
        return os.environ.get("SCIBERT_PATH") or SCIBERT
    if name == BIOMEDBERT:
        return BIOMEDBERT
    raise ValueError("Unsupported verifier backbone")


def load_tokenizer(text_model_name=SCIBERT):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_backbone(text_model_name), local_files_only=text_model_name == BIOMEDBERT)
    if tok.pad_token_id != 0 or None in (tok.cls_token_id, tok.sep_token_id):
        raise ValueError("Unexpected verifier tokenizer")
    return tok


def prompt_limit(tokenizer):
    """Opt in per tokenizer; old checkpoints retain the original 224 positions."""
    limit = getattr(tokenizer, "t2s_text_length", MAX_PROMPT + 2)
    if limit not in (224, 384):
        raise ValueError("Unknown text position budget")
    return limit - 2


def encode_prompt(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=prompt_limit(tokenizer))


def collate_pairs(pairs, tokenizer, arm, device):
    """Route id -(i+1) to the added table and nonnegative ids to the text backbone.

    Each triple holds already encoded prompt, SMILES and descriptor. Even
    the control must pass the same joint length check as the symbol arm.
    """
    if arm not in ARMS + ARMS_V2 or not pairs:
        raise ValueError("Expected nonempty verifier batch and a known arm")
    sep = tokenizer.sep_token_id
    ids, lengths, boundaries = [], [], []
    for prompt, smiles, symbols in pairs:
        if not smiles or len(prompt) > prompt_limit(tokenizer) or len(prompt)+len(smiles)+len(symbols)+4 > MAX_PAIR:
            raise ValueError("Ineligible pair: abstain for the entire prompt")
        row = [tokenizer.cls_token_id, *prompt, sep]
        boundaries.append(len(row))
        row.extend(-1-i for i in smiles)
        row.append(sep)
        if arm in (ARMS[1], ARMS_V2[1]):
            row.extend(-1-i for i in symbols)
            row.append(sep)
        ids.append(row)
        lengths.append(len(row))
    width = 8 * ((max(lengths)+7)//8)
    for row in ids:
        row.extend([tokenizer.pad_token_id] * (width-len(row)))
    x = torch.tensor(ids, dtype=torch.long, device=device)
    pos = torch.arange(width, device=device)
    end, start = torch.tensor([lengths, boundaries], device=device)[:, :, None]
    mask = pos < end
    return dict(ids=x, attention_mask=mask.long(), token_type_ids=((pos >= start) & mask).long())


def token_hash(symbolic_schema="v1"):
    from t2s.utils.symbolic import token_names

    return hashlib.sha256(json.dumps(token_names(symbolic_schema)).encode()).hexdigest()


class CandidateVerifier(nn.Module):
    def __init__(self, backbone, freeze_layers, dropout, symbolic_schema="v1"):
        from t2s.utils.symbolic import token_names

        super().__init__()
        self.backbone = backbone
        self.symbolic_schema = symbolic_schema
        self.backbone.embeddings.requires_grad_(False)
        for layer in self.backbone.encoder.layer[:freeze_layers]:
            layer.requires_grad_(False)
        width = backbone.config.hidden_size
        self.chemical = nn.Embedding(len(token_names(symbolic_schema)), width)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, 1))

    @torch.no_grad()
    def initialize_chemical(self, tokenizer, seed):
        """Use readable names only for initialization, never tokenize a SMILES."""
        from t2s.utils.symbolic import token_names

        rng = torch.Generator().manual_seed(seed)
        words = self.backbone.embeddings.word_embeddings.weight
        for name, vec in zip(token_names(self.symbolic_schema), self.chemical.weight, strict=True):
            pieces = tokenizer.encode(name, add_special_tokens=False)
            if not pieces or tokenizer.unk_token_id in pieces:
                vec.normal_(std=.02, generator=rng)
            else:
                vec.normal_(std=.01, generator=rng).add_(words[pieces].mean(0))

    def forward(self, ids, attention_mask, token_type_ids):
        text = self.backbone.embeddings.word_embeddings(ids.clamp_min(0))
        chemical = self.chemical((-1-ids).clamp_min(0))
        # Only raw word vectors: BertEmbeddings adds positions and segments once.
        inputs = torch.where((ids < 0).unsqueeze(-1), chemical, text)
        out = self.backbone(inputs_embeds=inputs, token_type_ids=token_type_ids,
                            attention_mask=attention_mask, return_dict=True)
        with torch.amp.autocast(ids.device.type, enabled=False):
            return self.head(out.last_hidden_state[:, 0].float()).squeeze(-1)


def group_loss(logits, positive, margin=.50, pair_weight=.20):
    """Per-group losses and detached diagnostics for eight-way lists."""
    if logits.ndim != 2 or logits.size(1) != 8 or positive.shape != logits.shape[:1]:
        raise ValueError("Expected [groups, 8] and one positive index per group")
    with torch.amp.autocast(logits.device.type, enabled=False):
        v = logits.float()
        pos = v.gather(1, positive[:, None])
        neg = v.scatter(1, positive[:, None], -torch.inf)
        llist = v.logsumexp(-1) - pos.squeeze(1)
        pair = F.relu(margin - pos + neg).sum(1) / 7
        loss = llist + pair_weight * pair
        return dict(loss=loss, list_loss=llist.detach(), pair_loss=pair.detach(),
                    rank=1+(neg > pos).sum(1), gap=(pos.squeeze(1)-neg.amax(1)).detach())


class TinyTokenizer:
    """CPU-only fixture; no HuggingFace files or network needed."""
    pad_token_id, cls_token_id, sep_token_id, unk_token_id = 0, 1, 2, 3

    def encode(self, text, *, add_special_tokens, max_length=None, **kwargs):
        return [4+b for b in text.lower().encode()[:max_length]]


class _TinyBert(nn.Module):
    """Minimal inputs_embeds contract for offline tests, not a pretrained model."""
    def __init__(self, width, heads, layers):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width)
        self.embeddings = nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(260, width)
        self.embeddings.positions = nn.Embedding(MAX_PAIR, width)
        self.embeddings.segments = nn.Embedding(2, width)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, 2*width, batch_first=True) for _ in range(layers)
        ])

    def forward(self, inputs_embeds, attention_mask, token_type_ids, return_dict):
        pos = torch.arange(inputs_embeds.size(1), device=inputs_embeds.device)
        x = inputs_embeds + self.embeddings.positions(pos) + self.embeddings.segments(token_type_ids)
        for layer in self.encoder.layer:
            x = layer(x, src_key_padding_mask=~attention_mask.bool())
        return SimpleNamespace(last_hidden_state=x)


def build_verifier(c, tokenizer=None, *, saved_bert=None):
    """Fresh scientific pretraining or an empty architecture for strict checkpoint loading."""
    from t2s.utils.symbolic import V2

    name, schema = c["text_model_name"], c.get("symbolic_schema", "v1")
    arms = ARMS_V2 if schema == V2 else ARMS
    if name != (BIOMEDBERT if schema == V2 else SCIBERT) or c.get("arm", arms[0]) not in arms:
        raise ValueError("Verifier backbone, schema or arm mismatch")
    if "tiny" in c:
        backbone = _TinyBert(**c["tiny"])
    else:
        from transformers import BertConfig, BertModel

        if saved_bert is None:
            backbone = BertModel.from_pretrained(_backbone(name), add_pooling_layer=False,
                                                  local_files_only=name == BIOMEDBERT)
        else:
            backbone = BertModel(BertConfig.from_dict(saved_bert), add_pooling_layer=False)
        cfg = backbone.config
        if (cfg.hidden_size, cfg.num_hidden_layers, cfg.max_position_embeddings) != (768, 12, MAX_PAIR):
            raise ValueError("Unexpected verifier architecture")
    # Loading a fresh HF snapshot may consume RNG differently across processes.
    # The common head and dropout stream must not depend on loader internals.
    torch.manual_seed(c["seed"])
    model = CandidateVerifier(backbone, c["freeze_layers"], c["dropout"], schema)
    if tokenizer is not None:
        model.initialize_chemical(tokenizer, c["seed"])
    return model


def load_verifier(path, device, *, arm=None, expected_config=None, expected_source=None):
    """Restore an inference export without re-fetching pretrained weights."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    c = state["config"]
    if (c["arm"] not in ARMS + ARMS_V2 or (arm and c["arm"] != arm) or state["epoch"] != c["epochs"]
            or (expected_config is not None and c != expected_config)
            or (expected_source is not None and state["extra"]["source"] != expected_source)
            or state["extra"]["token_sha256"] != token_hash(c.get("symbolic_schema", "v1"))):
        raise ValueError("Mismatched verifier arm, epoch or token vocabulary")
    model = build_verifier(c, saved_bert=state["extra"]["bert"])
    model.load_state_dict(state["model"])
    return model.to(device).eval().requires_grad_(False)
