"""CPU-only matched prior provenance, deferred validation and single-bank controls."""
from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.mark.parametrize("name", ["train_mlp_baseline", "train_flow_prior", "eval_m6_1_val"])
def test_m6_cli(name):
    flags = ["--v3"] if name.startswith("train") else []
    subprocess.run([sys.executable, f"scripts/{name}.py", *flags, "--smoke-test"], check=True)


def test_conditional_cache_and_resume(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m6_priors as p
    torch.set_num_threads(2)
    data = p.PriorData(tmp_path, True)
    for split in ("test_len256", "pcdes", "retention", "fold_d", "pubchem_train_no_D"):
        with pytest.raises(ValueError):
            data.split(split, True)
    kind = "flow_prior"
    with monkeypatch.context() as patch:
        def stop(*args):
            raise InterruptedError
        patch.setattr(data, "decode", stop)
        with pytest.raises(InterruptedError):
            p.run(data, kind)
    latest = tmp_path / "checkpoints" / p.RUNS[kind] / "latest.pt"
    state = p.read_pt(latest)
    assert {"optimizer", "scheduler", "scaler", "ema", "model", "global_step"} <= state.keys()
    assert state["global_step"] == 2
    result = p.run(data, kind, auto=True)
    assert result["global_step"] == 2 and result["best_epoch"] == 1
    index = data.manifest["shards"]["train_no_D"][0]
    with (data.cache / index).open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="sequence shard"):
        data.split("train_no_D", True)


def test_weighted_fallback_and_stable_tie(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_m6_1_val import select
    z = torch.zeros(4, 3)
    b = dict(groups=[["", "C", "N"], ["O", "C", "F"], ["", "", ""], ["S", "O", "N"]],
             valid=torch.tensor([[0,1,1], [1,1,1], [0,0,0], [1,1,1]], dtype=torch.bool),
             scorable=torch.tensor([[0,0,0], [0,1,1], [0,0,0], [1,1,1]], dtype=torch.bool),
             logp=z, cos=z, mbr=z)
    assert select(b)[0] == ["", "O", "", "S"]
    assert select(b, .1)[0] == ["C", "C", "", "S"]
