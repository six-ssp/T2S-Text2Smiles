"""M7 CPU-only checks: source boundary, replay, crash recovery and validation banks."""
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def v4(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_hybrid_v4 as v
    torch.set_num_threads(2)
    return v


def test_live_text_and_predicted_slots_only(v4, tmp_path):
    data = v4.data_v4(tmp_path, True)
    h = v4.HybridV4(data)
    assert all(p.requires_grad for p in h.net.text.parameters())
    assert all(not p.requires_grad for p in h.mlp.parameters())
    assert h.net.chem_drop_prob == .15 and not h.mlp.training
    for name in ("test_len256", "test_rdkit", "pcdes", "fold_d"):
        with pytest.raises(ValueError, match="Reserved"):
            h.prepare(name, locked=True)
    corpus = v4.Curriculum(h)
    broad, _ = corpus.epoch("broad", 1)
    assert set(broad) == {"prior", "tokens", "targets"}
    n, external = len(data.train), len(data.rows["external"])
    assert len(broad["tokens"]) == n + external
    assert torch.equal(broad["prior"][:n], h.predict(corpus.chebi["text"]))
    assert h.inputs(broad, [0], drop=True)[2] is None
    rotation = []
    for epoch in range(1, external+2):
        ds, info = corpus.epoch("deep", epoch)
        assert len(ds["tokens"]) == n+1 and info["replay_count"] == info["replay_unique"] == 1
        rotation.append(info["replay_indices_sha256"])
    assert rotation[0] == rotation[-1] and len(set(rotation)) == external
    c = v4.vae.load_config(v4.vae.ROOT / "configs/m7_1.yaml")["hybrid_decoder"]
    assert c["batch_size"] == 128 and c["grad_accum"] == 1 and c["replay_rows"] == 4591
    assert c["cooldown_epoch"] == 35 and c["phases"]["deep"]["epochs"] == 40
    assert c["phases"]["broad"]["validate"] == [2, 5, 8, 10]
    assert c["phases"]["deep"]["retention"] == [10, 20, 30, 34, 40]


def test_commit_recovery_and_deep_reset(v4, tmp_path, monkeypatch):
    def fixture():
        data = v4.data_v4(tmp_path, True)
        c = data.cfg["hybrid_decoder"]
        c["cooldown_epoch"] = 2
        c["phases"]["deep"].update(epochs=2, validate=[1, 2], retention=[])
        return data

    save = tmp_path / "checkpoints" / v4.RUN
    replace = v4.os.replace

    def stop(src, dst):
        if dst == save / "broad_best.pt":
            raise InterruptedError
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(v4.os, "replace", stop)
        with pytest.raises(InterruptedError):
            v4.train(fixture())
    state = v4.read_pt(save / "latest.pt")
    assert {"model", "ema", "optimizer", "scaler", "scheduler", "epoch", "global_step",
            "best_metric", "config"} <= state.keys()
    assert state["global_step"] == 1 and (save / "broad_best.pending.pt").exists()
    changed = fixture()
    changed.source["tampered"] = True
    with pytest.raises(ValueError, match="resume"):
        v4.train(changed, auto=True)
    run_epoch = v4.train_epoch

    def check(h, ds, phase, epoch, optim, ema, progress, snapshot):
        assert phase == "deep" and not optim[2].is_enabled()
        if epoch == 1:
            assert not optim[0].state and optim[1].last_epoch == 0
            selected = v4.read_pt(save / "broad_best.pt")
            for name, tensor in selected["model"].items():
                assert torch.equal(h.net.state_dict()[name], tensor)
                assert torch.equal(ema.state_dict()[name], tensor)
        return run_epoch(h, ds, phase, epoch, optim, ema, progress, snapshot)

    monkeypatch.setattr(v4, "train_epoch", check)
    assert v4.train(fixture(), auto=True) == 3
    _, report = v4.load_best(fixture())
    assert report["training_complete"] and report["leaders"]["deep"]["retention"]
    assert [r["label_smoothing"] for r in report["history"]] == [.03, .03, 0.]
    assert all("val_nll_256" in r and "val_length_ratio_256" in r for r in report["history"])
    assert not list(save.glob("*.pending.pt"))
    assert v4.train(fixture(), auto=True) == 3


def test_val_only_banks_and_compatibility(v4, tmp_path):
    import eval_m7_1_val as ev

    data = lambda: v4.data_v4(tmp_path, True)
    assert v4.train(data()) == 2
    result = ev.evaluate(data())
    assert result["validation_only"] and result["complete"]
    folder = tmp_path / "runs" / ev.REPORT
    row = json.loads((folder / "metrics.json").read_bytes())["val_512"]
    assert row["count"] == 3 and row["split"] == "val_len256"
    assert all("inchi_exact" in row[k] for k in ("greedy", "prior_dropped"))
    banks = row["banks"]
    assert banks["prefix8"]["bank_sha256"] == banks["beam10"]["bank_sha256"]
    assert banks["prefix8"]["raw"] == banks["beam10"]["raw"]
    assert banks["beam10"]["bank_sha256"] != banks["beam16"]["bank_sha256"]
    for width, suffix in ((10, ""), (16, "16")):
        bank = v4.read_pt(folder / f"val_512_beams{suffix}.pt")
        assert not ({"refs", "targets", "gold"} & bank.keys())
        assert bank["identity"]["width"] == width and bank["identity"]["alpha"] == .6
        assert bank["parents"].shape[:2] == (3, width)
        metrics = banks[f"beam{width}"]
        assert metrics["oracle"]["exact_count"] >= metrics["scorable_oracle"]["exact_count"]
        assert metrics["weighted"] == metrics["sweep"]["0.1"]
        assert set(metrics["sweep"]) == {"0.0", "0.1", "0.25"}
        assert all("inchi_exact" in metrics[k] and "sparse_morgan" in metrics[k]
                   for k in ("raw", "weighted", "oracle", "scorable_oracle"))
    assert ev.ceilings([["CCO"], []], ["CCO", "CO"])["sparse_morgan"] == .5
    with (folder / "val_512_beams16.pt").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="Changed validation bank"):
        ev.evaluate(data())
