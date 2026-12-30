"""Offline M7-v4 tests: aligner policy, all-row batching, and compact prior lineage."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.fixture
def v4(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_align_v4
    torch.set_num_threads(2)
    return train_align_v4


def test_all_training_anchors_and_phase_schedules(v4):
    from train_align_v3 import epoch_batches
    from m7_common import config

    cfg = config()
    c, b = cfg["alignment"], cfg["mlp_baseline"]
    assert (c["chem_in_dim"], c["text_in_dim"], c["align_dim"], c["proj_hidden_dim"]) == (1536, 768, 384, 768)
    assert c["batch_size"] == 512 and c["freeze_text_layers"] == 0 and c["smiles_aug_prob"] == .5
    assert [p["epochs"] for p in c["phases"].values()] == [8, 25]
    assert (b["epochs"], b["hidden_dim"], b["num_blocks"], b["batch_size"]) == (80, 1024, 4, 512)
    n = 26015
    for extra in (0, 119744):
        rows = [[1]] * (n + extra)
        batches = epoch_batches(rows, n if extra else 0, 512, 43, keep_tail=True)
        assert all(2 <= len(batch) == len(set(batch)) <= 512 for batch in batches)
        counts = Counter(i for batch in batches for i in batch)
        assert all(counts[i] == 1 + bool(extra and i < n) for i in range(len(rows)))
    tail = epoch_batches([[1]] * 513, 0, 512, 44, keep_tail=True)
    assert sorted(map(len, tail)) == [2, 511]


@pytest.mark.parametrize("name", [
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
    "allenai/scibert_scivocab_uncased",
])
def test_pretrained_wrapper_offline_all_layers_trainable(v4, tmp_path, monkeypatch, name):
    """Exercise the real allowlist and wrapper with an in-memory HF-compatible stub."""
    class TinyBert(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=64)
            self.embeddings = nn.Embedding(16, 64)
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList(nn.Linear(64, 64) for _ in range(12))
            self.pooler = nn.Linear(64, 64)

        def forward(self, input_ids, attention_mask):
            x = self.embeddings(input_ids)
            for layer in self.encoder.layer:
                x = torch.tanh(layer(x))
            return SimpleNamespace(last_hidden_state=x, pooler_output=self.pooler(x[:, 0]))

    requested = []

    def load(model):
        requested.append(model)
        return TinyBert()

    fake = SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=load),
                           AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: SimpleNamespace(pad_token_id=0)))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    for var in ("HF_HOME", "TORCH_HOME"):
        monkeypatch.setenv(var, str(tmp_path))
    data = v4.M7Data(tmp_path, True)
    data.smoke = False
    data.cfg["alignment"]["text_model_name"] = name
    model = v4.Alignment(data)
    pooled, seq = model.text(*model.inputs([[1, 2], [4, 5, 6]], [0, 1]))
    loss = model.project.compute_loss(torch.randn(2, 4, 16), pooled)["loss"]
    loss.backward()
    assert seq.shape == (2, 8, 64) and torch.isfinite(loss)
    assert all(p.requires_grad and p.grad is not None for p in model.text.parameters())
    data.cfg["alignment"]["text_model_name"] = "not-allowed"
    with pytest.raises(ValueError, match="pretrained"):
        v4.Alignment(data)
    assert requested == [name]


def test_v4_replay_prior_and_firewall(v4, tmp_path):
    import m7_priors as prior

    data = v4.M7Data(tmp_path, True)
    blocked = data.train[0]["inchikey"]
    data.deny.add(blocked)
    with pytest.raises(ValueError, match="leaking"):
        v4.prepare(data)
    data.deny.remove(blocked)
    assert v4.run(data, stop_after_broad=True) == 1
    assert not data.stage2.exists()
    assert v4.run(data, auto=True) == v4.run(data, auto=True) == 2
    latest = v4.read_pt(data.stage2.with_name("latest.pt"))
    assert latest["extra"]["history"][-1]["loss_hard"] > 0 and latest["scheduler"]["last_epoch"] == 1
    assert latest["scaler"] == {} and latest["extra"]["leaders"]["hard"]["epoch"] == 2
    folder = data.root / v4.CACHE
    report = json.loads((data.root / "runs" / v4.RUN / "metrics.json").read_bytes())
    assert report["negatives"]["count"] == 4 and report["negatives"]["overlap"] == 0
    assert report["online_bit_exact_rows"] == 3 and report["val_len256"]["features_sha256"]
    compact = prior.PriorData(tmp_path, True)
    for name in v4.SPLITS:
        assert set(v4.read_pt(folder / f"{name}.pt")) == {"e_text"}
        rows, pooled = compact.pooled(name)
        assert pooled.dtype == torch.float16 and pooled.shape == (len(rows), 64)
    for name in ("test_len256", "test_rdkit", "pcdes"):
        with pytest.raises(ValueError, match="Reserved"):
            compact.pooled(name)
    for name in ("external", "retention"):
        with pytest.raises(ValueError, match="canonical"):
            compact.split(name)
    with pytest.raises(ValueError, match="canonical"):
        compact.split("train_no_leak", sequence=True)
    result = prior.run(compact)
    assert result == prior.run(compact, auto=True) and result["global_step"] == 2
    selected = v4.read_pt(compact.mlp_path)
    assert selected["extra"]["provenance"] == compact.provenance
    val = result["val_512"]
    assert selected["best_metric"] == pytest.approx(val["morgan_fts"] - val["val_mse_full"])
    with (folder / "external.pt").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="Changed compact"):
        compact.pooled("external")
