"""Offline fixture for the shared encoder and both joint layouts."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F

from t2s.models.alignment import SciBERTTextBackbone
from t2s.models.verifier import TinyTokenizer
import unified_train as train


class TinyBert(nn.Module):
    """Dependency-free shape fixture for machines without transformers."""
    def __init__(self, width):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width)
        self.embeddings, self.encoder = nn.Module(), nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(260, width)
        self.pooler = nn.Linear(width, width)
        self.encoder.layer = nn.ModuleList()
        for _ in range(2):
            layer = nn.Module()
            layer.attention, layer.intermediate, layer.output = nn.Module(), nn.Module(), nn.Module()
            layer.attention.self, layer.attention.output = nn.Module(), nn.Module()
            for key in ("query", "key", "value"):
                setattr(layer.attention.self, key, nn.Linear(width, width))
            layer.attention.output.dense = nn.Linear(width, width)
            layer.intermediate.dense = nn.Linear(width, 4*width)
            layer.output.dense = nn.Linear(4*width, width)
            self.encoder.layer.append(layer)

    def forward(self, attention_mask, input_ids=None, inputs_embeds=None, **kwargs):
        x = self.embeddings.word_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.encoder.layer:
            a = layer.attention.self
            y = F.scaled_dot_product_attention(a.query(x), a.key(x), a.value(x),
                                               attention_mask[:, None, :].bool())
            x = x + layer.attention.output.dense(y)
            x = x + layer.output.dense(F.gelu(layer.intermediate.dense(x)))
        return SimpleNamespace(last_hidden_state=x, pooler_output=self.pooler(x[:, 0]))


def tiny():
    cfg = train.recipe()
    cfg["verifier"].update(first_layer=1, batch_size=2)
    projection = train.vae.load_config(train.vae.ROOT/"configs/smoke_cpu.yaml")["alignment"]
    width = projection["text_in_dim"]
    torch.manual_seed(42)
    text = SciBERTTextBackbone.__new__(SciBERTTextBackbone)
    nn.Module.__init__(text)
    try:
        from transformers import BertModel, BertConfig
    except ImportError:
        text.backbone = TinyBert(width)
    else:
        text.backbone = BertModel(BertConfig(hidden_size=width, vocab_size=260, num_hidden_layers=2,
                                             intermediate_size=4*width, num_attention_heads=4))
    return text.eval(), TinyTokenizer(), projection, cfg


def train_tiny():
    text, tok, projection, cfg = tiny()
    model = train.unified.UnifiedModel(text, tok, projection, cfg)
    device = torch.device("cpu")
    d = SimpleNamespace(cfg=dict(data=dict(max_text_len=24)), device=device)
    view = train.AlignmentView(model, tok, d)
    rows = train.chebi_groups.v2._synthetic()
    tokens = [r["prompt_ids"] for r in rows]
    targets = train.align.Targets([dict(inchikey=str(i), text=str(i)) for i in range(8)], 4,
                                   torch.randn(8, 4, 16))
    targets.neighbors = torch.tensor([[[5, 6]]]*4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for role in train.ROLES:
        module = model.roles[role].train()
        opt, sched = train.optimizer(module, cfg, cfg["align" if role=="align" else "verifier"], 2)
        for i in range(2):
            def compute():
                if role == "align":
                    return train.alignment_step(view, list(range(4)), targets, tokens, 1, cfg["align"],
                                                scaler, torch.float)
                c = dict(cfg["verifier"], arm=train.ARMS_V2[int(role=="verifier_neuro")],
                         seed=42, pair_weight=.2)
                batch = train.lists.epoch_order(rows, 1, c)[4*i:4*i+4]
                return train.verification_step(model.verifier(role), rows, batch, tok, c, scaler,
                                               torch.float, device)
            train.update(module, opt, scaler, cfg, compute)
            sched.step()
        module.eval()
    return model


@torch.no_grad()
def synthetic_bank(model, offset):
    from m7_fusion import SYMBOLS, SMILES
    from t2s.models.verifier import collate_pairs
    rows = train.chebi_groups.v2._synthetic()[:4]
    ids = torch.arange(16).view(4,4)+offset
    mask = torch.ones_like(ids)
    prompt = model.encode_text(ids, mask)[0]
    heads = model.roles["align"]["heads"]
    text = heads.encode_text(model.encode_text(ids, mask, "align")[0])
    cos = text @ heads.encode_chem(torch.randn(8, 4, 16)).T
    pairs = [(ids[i].tolist(), chars, desc) for i,row in enumerate(rows)
             for chars,desc in zip(row["smiles_ids"], row["symbol_ids"], strict=True)]
    signals = {arm:model.verifier(role)(**collate_pairs(pairs, TinyTokenizer(), arm, "cpu")).view(4,8)
               for role,arm in zip(train.ROLES[1:], (SYMBOLS,SMILES), strict=True)}
    groups = [["CCO","CC","CCC","CCN","C/C=C/C","C[C@@H](F)Cl","COC","CC=O"] for _ in rows]
    ok = torch.ones_like(cos, dtype=torch.bool)
    return dict(prompt=prompt, signals=signals, cos=cos, logp=-torch.rand_like(cos), mbr=torch.rand_like(cos),
                groups=groups, valid=ok, scorable=ok, abstain=torch.zeros(4,dtype=torch.bool))


def smoke(root):
    import unified_eval as evaluation
    import unified_ranking as rank
    model = train_tiny()
    source = dict(anchor_sha256=train.tensor_hash(model.anchor))
    cfg = dict(train.recipe()["gate"], steps=2)
    cal, val = synthetic_bank(model, 1), synthetic_bank(model, 21)
    refs, val_refs = ["CCO","CC","CCC","CCN"], ["COC","CC=O","CC","CCN"]
    rules, grid = rank.grid_select(val, val_refs)
    gate, report = rank.gate_select(cal, refs, val, val_refs, cfg)
    key = evaluation.publish(root, root, source, dict(rules=rules, grid=grid, gate=report), gate)
    lock = evaluation.check(root, root, source, key)
    model.gate.load_state_dict(train.read_pt(root/"gate.pt")["model"])
    bank = synthetic_bank(model, 41)
    pred = rank.predict(bank, lock["rules"], model.gate)
    pred["independent"] = pred["raw16"]
    data = SimpleNamespace(train_smiles=set(), union=set())
    rows = [dict(text=str(i), smiles=s) for i,s in enumerate(["CCO","CCC","CCN","COC"])]
    result = evaluation.panel_metrics(data, rows, pred, list(range(4)), smoke=True)
    evaluation.sealed(root/"metrics.json", dict(weights_sha256=key, **result))
    return key, source, result


def run():
    torch.set_num_threads(2)
    with TemporaryDirectory(dir=train.vae.ROOT) as tmp:
        key, _, result = smoke(Path(tmp))
        print("Locked smoke test", key, result["count"])
