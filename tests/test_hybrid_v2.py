"""M5-2 training: actual CPU steps, interrupted commits and phase-local schedules."""
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def v2(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_hybrid_v2
    return train_hybrid_v2


def test_schedule_endpoints_and_time_guards(v2, tmp_path):
    h = v2.HybridV2(v2.DataV2(tmp_path, True))
    overlay = v2.vae.load_config(v2.vae.ROOT / "configs/m5_hybrid.yaml")
    assert overlay["grad_accum"] * overlay["batch_size"] == 128
    assert overlay["checkpoint_threshold_mib"] == 12288 and overlay["freeze_text_layers"] == 0
    assert overlay["label_smoothing"] == .03 and overlay["chem_drop_prob"] == .15
    broad, deep = (overlay["phases"][name] for name in ("broad", "deep"))
    assert v2.epoch_cap(broad, 1, 1500, 3) == 3
    assert v2.epoch_cap(broad, 1, 1500.1, 3) == 2
    assert v2.epoch_cap(deep, 3, 600, 45) == 35
    assert v2.epoch_cap(deep, 3, 450, 45) == 44
    assert v2.epoch_cap(deep, 10, 900, 40) == 40
    for phase in ("broad", "deep"):
        p = overlay["phases"][phase]
        opt, scheduler, _ = v2.optimization(h, phase, 40, dict(planned_epochs=p["epochs"]))
        assert len(opt.param_groups) == 2 and not opt.state
        for i, key in enumerate(("text", "dec")):
            lr = p["lr_" + key]
            scale = scheduler.lr_lambdas[i]
            assert opt.param_groups[i]["lr"] == pytest.approx(lr / (2*p["epochs"]))
            assert scale(2*p["epochs"] - 1) == 1
            assert lr * scale(40*p["epochs"] - 1) == pytest.approx(p["min_lr_" + key])


def test_pooled_priors_and_complete_buckets(v2, tmp_path):
    data = v2.DataV2(tmp_path, True)
    h = v2.HybridV2(data)
    assert not any(p.requires_grad for p in h.mlp.parameters())
    assert not h.mlp.training and h.net.chem_drop_prob == .15
    with pytest.raises(ValueError, match="Reserved"):
        h.prepare("test_len256")
    train = h.prepare("train_no_leak")
    assert train["prior"].dtype == torch.float16 and train["prior"].device.type == "cpu"
    assert torch.equal(train["prior"], h.predict(train["text"]))
    assert h.inputs(train, [0])[2].dtype == torch.float32
    assert h.inputs(train, [0], drop=True)[2] is None
    broad = v2.corpus(h, train, "broad")
    assert torch.equal(broad["prior"][-4:], train["prior"])
    assert set(broad) == {"tokens", "targets", "prior"}
    groups = v2.buckets(broad, 3, 42)
    assert sorted(i for g in groups for i in g) == list(range(8))
    assert v2.corpus(h, train, "deep") is train
    with pytest.raises(FloatingPointError):
        h.predict(torch.full_like(train["text"], float("nan")))


def test_phase_transition_and_atomic_resume(v2, tmp_path, monkeypatch):
    # Simulate disconnect after latest lands but before the new broad EMA is published.
    save = tmp_path / "checkpoints" / v2.RUN
    report = tmp_path / "runs" / v2.RUN / "metrics.json"
    replace = v2.os.replace

    def interrupted(src, dst):
        if dst == save / "broad_best.pt":
            raise InterruptedError
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(v2.os, "replace", interrupted)
        with pytest.raises(InterruptedError):
            v2.train(v2.DataV2(tmp_path, True))
    latest = v2.read_pt(save / "latest.pt")
    assert latest["extra"]["phase"] == "broad" and latest["epoch"] == 1
    assert {"model", "ema", "optimizer", "scheduler", "scaler", "best_metric", "config"} <= latest.keys()
    assert (save / "broad_best.pending.pt").exists()
    original = v2.train_epoch

    def check_reset(h, dataset, ema, optim, phase, epoch, checkpointed):
        assert phase == "deep" and epoch == 1 and not optim[0].state
        assert optim[1].last_epoch == 0
        for key, tensor in latest["ema"].items():
            assert torch.equal(tensor, h.net.state_dict()[key])
            assert torch.equal(tensor, ema.state_dict()[key])
        return original(h, dataset, ema, optim, phase, epoch, checkpointed)

    monkeypatch.setattr(v2, "train_epoch", check_reset)
    assert v2.train(v2.DataV2(tmp_path, True), auto=True) == 2
    result = json.loads(report.read_text())
    assert result["training_complete"] and result["best_epoch"] == 1
    assert result["best_sha256"] == v2.vae.digest(save / "best.pt")
    assert [(r["phase"], r["samples"]) for r in result["history"]] == [("broad", 8), ("deep", 4)]
    assert "optimizer" not in v2.read_pt(save / "best.pt")
    assert not list(save.glob("*.pending.pt")) and not list(save.glob("*.tmp"))
    before = report.read_bytes()
    assert v2.train(v2.DataV2(tmp_path, True), auto=True) == 2 and report.read_bytes() == before
    with pytest.raises(FileExistsError):
        v2.train(v2.DataV2(tmp_path, True))


def test_interrupted_deep_epoch_matches_uninterrupted(v2, tmp_path, monkeypatch):
    def tiny(path):
        data = v2.DataV2(path, True)
        data.cfg["hybrid_decoder"]["phases"]["deep"]["epochs"] = 2
        return data

    assert v2.train(tiny(tmp_path / "reference")) == 3
    original = v2.train_epoch

    def interrupt(*args):
        if args[4:6] == ("deep", 2):
            raise InterruptedError
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(v2, "train_epoch", interrupt)
        with pytest.raises(InterruptedError):
            v2.train(tiny(tmp_path))
    modified = tiny(tmp_path)
    modified.source = {"unexpected": True}
    with pytest.raises(ValueError, match="resume"):
        v2.train(modified, auto=True)
    assert v2.train(tiny(tmp_path), auto=True) == 3
    latest = Path("checkpoints") / v2.RUN / "latest.pt"
    expected = v2.read_pt(tmp_path / "reference" / latest)
    actual = v2.read_pt(tmp_path / latest)
    for part in ("model", "ema"):
        for key, value in expected[part].items():
            assert torch.equal(value, actual[part][key])
    assert expected["scheduler"] == actual["scheduler"]
    assert actual["global_step"] == 3 and actual["epoch"] == 2
