"""Check both recovery paths without downloading data or requiring a GPU."""
import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_clean_sampling(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import prepare_unlabeled_smiles as prep

    prep.smoke_test()
    row = prep.convert("CCO")
    with pytest.raises(ValueError):
        prep.check_keys([row], {"test": {row["inchikey"]}})
    with pytest.raises(ValueError):
        prep.check_keys([row, row], {})


def test_phase_boundary_and_resume(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import train_chem_vae as train

    cfg = train.load_config(ROOT / "configs/smoke_cpu.yaml")
    cfg["chem_vae"].update(batch_size=8, phase_a=dict(
        epochs=2, batch_size=20, chebi_repeats=2, paired_fraction=0.25,
        slow_epoch_seconds=0., slow_epochs=1, slow_unlabeled=1))
    args = Namespace(resume=None, auto_resume=True, smoke_test=True)
    original = train.train_epoch
    save = tmp_path / "checkpoints/stage1_vae_v2"

    def interrupt(*params):
        if params[8] == 1:
            raise InterruptedError
        return original(*params)

    monkeypatch.setattr(train, "train_epoch", interrupt)
    with pytest.raises(InterruptedError):
        train.run(cfg, tmp_path, args)
    state = torch.load(save / "latest.pt", weights_only=True)
    assert state["extra"]["phase"] == "A"
    assert (save / "best_a.pt").is_file()
    monkeypatch.setattr(train, "train_epoch", original)
    assert train.run(cfg, tmp_path, args) == 2
    assert train.run(cfg, tmp_path, args) == 2
    report = json.loads((tmp_path / "runs/stage1_vae_v2/metrics.json").read_text())
    assert [r["phase"] for r in report["history"]] == ["A", "B"]
    assert report["best_sha256"] == train.digest(save / "best.pt")
    assert report["length_buckets"]["<=40"]["count"] == 3
    assert report["train_512"]["count"] == 8
