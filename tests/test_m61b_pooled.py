"""M6-1B: verify compact replay, exact row maps and partition/lineage guards on CPU."""
from pathlib import Path

import pytest
import torch


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m6_pooled
    return m6_pooled


def test_compact_roundtrip_and_integrity(pool, tmp_path):
    meta = pool.export(tmp_path, smoke=True)
    cfg = pool.vae.load_config(pool.vae.ROOT / "configs/smoke_cpu.yaml")
    data = pool.M6Data(tmp_path, cfg, smoke=True)
    folder = tmp_path / pool.CACHE
    assert {p.name for p in folder.iterdir()} == {
        "manifest.json", "train_no_leak.pt", "val_len256.pt", "pubchemstm.pt"}
    assert meta["splits"]["val_len256"]["online_bit_exact_rows"] == len(data.val)
    assert pool.export(tmp_path, smoke=True) == meta
    _, pooled = pool.load_pooled(tmp_path, data.rows, smoke=True)
    assert set(pooled) == set(data.rows)
    for k, x in pooled.items():
        assert x.dtype == torch.float16 and x.shape == (len(data.rows[k]), 64)
    c, p = (pool.read_pt(folder / f"{name}.pt") for name in ("train_no_leak", "pubchemstm"))
    assert set(c) == set(p) == {"e_text"}
    assert torch.equal(pooled["fold_d"], torch.stack((c["e_text"][0], p["e_text"][1])))
    assert torch.equal(pooled["retention"], p["e_text"][:1])
    assert torch.equal(pooled["pubchem_train_no_D"], p["e_text"][2:])
    assert torch.equal(pooled["train_no_D"], c["e_text"][1:])
    with pytest.raises(ValueError, match="only the five"):
        pool.load_pooled(tmp_path, dict(data.rows, test_len256=[]), smoke=True)
    with pytest.raises(ValueError, match="order"):
        pool.load_pooled(tmp_path, dict(data.rows, fold_d=data.rows["fold_d"][::-1]), smoke=True)
    (folder / "pubchemstm.pt").write_bytes(b"stale")
    with pytest.raises(ValueError, match="shard"):
        pool.export(tmp_path, smoke=True)


def test_legacy_recall_diagnostic_never_substitutes_cache(pool, tmp_path, monkeypatch):
    cfg = pool.vae.load_config(pool.vae.ROOT / "configs/smoke_cpu.yaml")
    data = pool.M6Data(tmp_path, cfg, smoke=True)
    model = pool.Alignment(data).eval()
    tokens = model.tokenize(data.val)
    z = torch.randn(len(tokens), 4, 16)
    actual = next(pool.features(model, data, tokens, z))
    old = dict(actual, e_text=actual["e_text"].flip(0))
    expected = pool.retrieval(old["e_text"], old["e_mol"])
    monkeypatch.setattr(pool, "legacy_features", lambda *a: [old])
    result = pool._validation(model, data, tokens, z, actual["e_text"], actual["e_mol"],
                              {pool.VAL: expected})
    assert result["full"] == pool.retrieval(actual["e_text"], actual["e_mol"])
    assert result["locked_replay"] == expected
    assert result["locked_replay_mode"] == "legacy_validation_only"
    with pytest.raises(ValueError, match="FP16 mismatch"):
        pool._validation(model, data, tokens, z, old["e_text"], old["e_mol"], None)


def test_replay_matches_only_exact_ranks(pool):
    metric = {"count": 3274, "t2m_r@1": 2118/3274, "mean_pos_cos": .8}
    assert pool._matches(dict(metric, mean_pos_cos=.80000001), metric)
    assert not pool._matches({**metric, "t2m_r@1": 2117/3274}, metric)
