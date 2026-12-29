"""Synthetic M5 compact-cache and deferred validation checks; no remote inputs."""
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def compact(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_mlp_baseline import CompactStage3
    return CompactStage3(tmp_path, True)


def test_compact_cache_contract(compact):
    from stage2_data import read_pt

    meta = json.loads((compact.cache / "manifest.json").read_text())
    assert meta["retrieval"]["val_len256"]["full"]["count"] == 3
    assert meta["retrieval"]["test_len256"]["retrieval_64"]["queries"] == 2
    for name, info in meta["splits"].items():
        batch = read_pt(compact.cache / f"{name}.pt")
        assert batch["e_text"].shape == (info["count"], 64)
        assert batch["e_text"].dtype == torch.float16
        if name == "pubchemstm":
            assert set(batch) == {"cids", "e_text"}
        else:
            assert set(batch) == {"cids", "e_text", "z_norm"}
            assert batch["z_norm"].dtype == torch.float16
    for name in ("test_len256", "pubchemstm"):
        with pytest.raises(ValueError, match="train/validation"):
            compact.split(name, locked=True)
    compact.rows["val_len256"].reverse()
    with pytest.raises(ValueError, match="CID order"):
        compact.split("val_len256")
    (compact.cache / "train_no_leak.pt").write_bytes(b"stale")
    with pytest.raises(ValueError, match="Changed compact"):
        compact.split("train_no_leak")


def test_locked_target_order(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cache_latents_v2 import locked_targets
    from stage2_data import atomic_save

    rows = [dict(cid=str(i), description=str(i), smiles="C") for i in range(2)]
    z = torch.randn(2, 4, 16).half()
    paths = ["train_no_leak/0.pt", "train_no_leak/1.pt"]
    for i, path in enumerate(paths):
        atomic_save(dict(z_norm=z[i:i+1], cids=[str(i)], descriptions=[str(i)], smiles=["C"]),
                    tmp_path / "latent_cache" / path)
    assert torch.equal(z, locked_targets(tmp_path, "train_no_leak", rows, paths))
    with pytest.raises(ValueError, match="row mismatch"):
        locked_targets(tmp_path, "train_no_leak", rows, paths[::-1])


def test_mlp_v2_decodes_only_after_training(compact, monkeypatch):
    from stage3 import read_pt, train, vae

    save = compact.root / "checkpoints/stage3a_mlp_v2"
    decode = compact.decode

    def checked_decode(z):
        latest = read_pt(save / "latest.pt")
        assert latest["global_step"] == 2
        assert {"optimizer", "scheduler", "scaler", "best_metric"} <= latest.keys()
        return decode(z)

    monkeypatch.setattr(compact, "decode", checked_decode)
    assert train(compact, "mlp_baseline") == train(compact, "mlp_baseline", auto=True) == 2
    assert not (save.parent / "stage3a_mlp").exists()
    best = read_pt(save / "best.pt")
    assert "optimizer" not in best and best["epoch"] == 1
    result = json.loads((compact.root / "runs/stage3a_mlp_v2/metrics.json").read_text())
    assert result["best_sha256"] == vae.digest(save / "best.pt")
    assert result["val_len256"]["latent_mse"] == pytest.approx(result["history"][0]["val_mse"])
    assert result["val_len256"]["morgan_fts"] == result["history"][0]["val_morgan_512"]
