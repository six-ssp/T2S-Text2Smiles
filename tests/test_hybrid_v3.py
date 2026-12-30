"""M6-1 CPU integration, including disconnects on both sides of the bank commit."""
from pathlib import Path
import runpy
import sys

import pytest
import torch


@pytest.fixture
def v3(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_hybrid_v3 as v
    torch.set_num_threads(2)
    return v


def tiny(v, path, batch=4):
    data = v.DataV3(path, True)
    c = data.cfg["hybrid_decoder"]
    c.update(batch_size=batch, cooldown_epoch=2)
    for p in c["phases"].values():
        p.update(epochs=2, validate=[1, 2], retention=[1])
    return data


def test_schedule_and_full_replay_cycle(v3):
    c = v3.vae.load_config(v3.vae.ROOT / "configs/m6_1.yaml")["hybrid_decoder"]
    assert c["fold_admission_epoch"] == 4 and c["cooldown_epoch"] == 26
    assert c["phases"]["broad"]["validate"] == [1, 3, 4, 6, 8]
    assert c["phases"]["deep"]["retention"] == [10, 20, 25, 30]
    n = 119744
    assert v3.planned_updates(c, "broad", 118720+23967, n+26015, 26015) == 9040
    assert v3.planned_updates(c, "deep", 118720+23967, n+26015, 26015) == 7200
    draws = [v3.replay_indices(n, i) for i in range(1, 31)]
    assert all(len(group) == len(set(group)) == c["replay_rows"] == 4591 for group in draws)
    stream = [x for group in draws for x in group]
    assert len(stream) == 137730 and set(stream[:n]) == set(range(n))
    assert stream[n:] == stream[:len(stream)-n]
    with pytest.raises(ValueError):
        v3.replay_indices(5, 1, 6)


def test_locked_lineage_is_sealed_and_cannot_resume_v3(v3, tmp_path):
    with pytest.raises(ValueError, match="lineage"):
        v3.DataV3(tmp_path, True, "unknown")
    data = v3.DataV3(tmp_path, True, "m5_v2")
    assert v3.train(data) == 2
    h, report = v3.load_best(v3.DataV3(tmp_path, True, "m5_v2"))
    assert h.source["prior_lineage"] == "m5_v2"
    assert report["fold_d"]["identity"]["source"] == report["source"] == h.source
    for split in ("test_len256", "test_rdkit", "pcdes"):
        with pytest.raises(ValueError, match="Reserved"):
            data.pooled(split, locked=True)
    other = v3.HybridV3(v3.DataV3(tmp_path, True))
    with pytest.raises(ValueError, match="resume"):
        v3._resume(other, h.save / "latest.pt")
    with pytest.raises(ValueError, match="stale"):
        v3.load_best(other.data)


def test_locked_lineage_rejects_substituted_report_before_loading(v3, tmp_path):
    report = tmp_path / "runs/stage5_align_v2/metrics.json"
    report.parent.mkdir(parents=True)
    report.write_text("{}")
    with pytest.raises(ValueError, match="pinned"):
        v3.DataV3(tmp_path, prior_lineage="m5_v2")


def test_gate_and_predicted_slots_only(v3, tmp_path):
    h = v3.HybridV3(tiny(v3, tmp_path))
    assert not any(p.requires_grad for p in h.mlp.parameters())
    assert not h.mlp.training and h.net.chem_drop_prob == .15
    with pytest.raises(ValueError, match="Posterior"):
        h.data.split("val_len256", sequence=True)
    for name in ("test_len256", "test_rdkit", "pcdes"):
        with pytest.raises(ValueError, match="Reserved"):
            h.prepare(name, locked=True)
    curriculum = v3.Curriculum(h)
    early, info = curriculum.epoch("broad", 1, None)
    assert not info["fold_d_admitted"] and set(early) == {"prior", "tokens", "targets"}
    assert len(early["tokens"]) == 5
    assert early["prior"].device.type == "cpu" and early["prior"].dtype == torch.float16
    assert torch.equal(early["prior"][:3], h.predict(curriculum.chebi["text"]))
    assert h.inputs(early, [0], drop=True)[2] is None
    for phase, epoch in (("broad", 2), ("deep", 1)):
        with pytest.raises(ValueError, match="before sealing"):
            curriculum.epoch(phase, epoch, None)


def test_bank_reference_free_and_hash_checked_chunks(v3, tmp_path, monkeypatch):
    h = v3.HybridV3(tiny(v3, tmp_path))
    fold = h.prepare("fold_d")
    ds = {k: fold[k] for k in ("tokens", "prior")}
    progress = tmp_path / "progress.json"
    options = dict(progress=progress, identity={"checkpoint": "abc"})
    model = h.net.eval()
    expected = v3.generate_bank(h, model, ds, 2, **options)
    assert expected["logp"].shape == (2, 10)
    assert torch.isfinite(expected["raw_logp"]).all()
    assert torch.allclose(expected["logp"], expected["raw_logp"]/expected["lengths"].float().pow(.6))
    assert (expected["parents"][:, :, 0] == 0).all()
    assert not (expected["scorable"] & ~expected["valid"]).any()

    def forbidden(*args, **kwargs):
        raise AssertionError("Completed chunk decoded twice")
    monkeypatch.setattr(model, "decode_beam", forbidden)
    cached = v3.generate_bank(h, model, ds, 2, **options)
    assert cached["groups"] == expected["groups"] and torch.equal(cached["logp"], expected["logp"])
    with pytest.raises(ValueError, match="Stale"):
        v3.generate_bank(h, model, ds, 2, progress=progress, identity={"checkpoint": "zzz"})
    with (tmp_path / "progress_0.pt").open("ab") as f:
        f.write(b"altered")
    with pytest.raises(ValueError, match="partial"):
        v3.generate_bank(h, model, ds, 2, **options)


def test_seal_commit_recovery_and_phase_reset(v3, tmp_path, monkeypatch):
    save = tmp_path / "checkpoints" / v3.RUN
    folder = tmp_path / "runs" / v3.RUN
    replace = v3.os.replace

    def stop(src, dst):
        if dst == folder / v3.BANK:
            raise InterruptedError
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(v3.os, "replace", stop)
        with pytest.raises(InterruptedError):
            v3.train(tiny(v3, tmp_path))
    state = v3.read_pt(save / "latest.pt")
    assert state["epoch"] == 1 and state["extra"]["fold_d"] is None
    assert state["extra"]["teacher_sha256"] == v3.vae.digest(save / v3.TEACHER)
    assert not (folder / v3.BANK).exists() and (folder / v3.LOCK).exists()
    assert not (save / "broad_best.pt").exists()
    original = v3.train_epoch

    def inspect(h, ds, phase, epoch, optim, ema, progress, snapshot):
        assert (folder / v3.BANK).exists() and progress["fold_d"]
        if phase == "broad":
            assert epoch == 2 and optim[0].state and optim[1].last_epoch == 1
        elif epoch == 1:
            assert not optim[0].state and optim[1].last_epoch == 0
            selected = v3.read_pt(save / "broad_best.pt")
            assert selected["epoch"] == 2
            for key, value in selected["model"].items():
                assert torch.equal(h.net.state_dict()[key], value)
                assert torch.equal(ema.state_dict()[key], value)
        return original(h, ds, phase, epoch, optim, ema, progress, snapshot)

    monkeypatch.setattr(v3, "train_epoch", inspect)
    assert v3.train(tiny(v3, tmp_path), auto=True) == 4
    _, report = v3.load_best(tiny(v3, tmp_path))
    assert report["training_complete"]
    rows = report["history"]
    assert [r["samples"] for r in rows] == [5, 7, 5, 5]
    assert [r["label_smoothing"] for r in rows] == [.03, .03, .03, 0.]
    assert [r["fold_d_admitted"] for r in rows] == [False, True, True, True]
    assert rows[-1]["replay_count"] == rows[-1]["replay_unique"] == 1
    assert all("retention" in leader for leader in report["leaders"].values())
    assert all("val_nll_256" in r and "val_length_ratio_256" in r for r in rows)
    assert report["fold_d"]["bank_sha256"] == v3.vae.digest(folder / v3.BANK)
    bank = v3.read_pt(folder / v3.BANK)
    assert not {"refs", "targets", "gold"} & bank.keys()
    assert bank["sources"] == ["chebi", "pubchem"]
    assert len(bank["groups"]) == 2 and all(len(row) == 10 for row in bank["groups"])
    assert not list(folder.glob("*.pending.pt")) and not list(folder.glob("*progress*"))
    lock = folder / v3.LOCK
    saved = lock.read_bytes()
    lock.write_text("{}")
    with pytest.raises(ValueError, match="seal"):
        v3.train(tiny(v3, tmp_path), auto=True)
    lock.write_bytes(saved)
    with (folder / v3.BANK).open("ab") as f:
        f.write(b"altered")
    with pytest.raises(ValueError, match="Changed sealed"):
        v3.train(tiny(v3, tmp_path), auto=True)


def test_mid_update_boundary_is_reproducible(v3, tmp_path, monkeypatch):
    monkeypatch.setattr(v3, "CHECKPOINT_INTERVAL", 1)
    reference = tmp_path / "reference"
    assert v3.train(tiny(v3, reference, 1)) == 13
    rel = Path("checkpoints") / v3.RUN / "latest.pt"
    save = v3.vae.save_checkpoint

    def interrupt(*args, **kwargs):
        save(*args, **kwargs)
        if args[0] == tmp_path / rel:
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(v3.vae, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            v3.train(tiny(v3, tmp_path, 1))
    latest = v3.read_pt(tmp_path / rel)
    assert latest["global_step"] == 1
    assert latest["extra"]["partial"]["group"] == 1
    assert {"optimizer", "scheduler", "ema", "scaler", "config", "best_metric"} <= latest.keys()
    changed = tiny(v3, tmp_path, 1)
    changed.source = {"unexpected": True}
    with pytest.raises(ValueError, match="resume"):
        v3.train(changed, auto=True)
    assert v3.train(tiny(v3, tmp_path, 1), resume=tmp_path / rel) == 13
    actual = v3.read_pt(tmp_path / rel)
    expected = v3.read_pt(reference / rel)
    assert actual["scheduler"] == expected["scheduler"]
    for part in ("model", "ema"):
        for name, tensor in expected[part].items():
            assert torch.equal(tensor, actual[part][name]), name
    assert actual["extra"]["replay_cursor"] == 2
    assert actual["extra"]["fold_d"]["bank_sha256"] == v3.vae.digest(tmp_path / "runs" / v3.RUN / v3.BANK)


@pytest.mark.parametrize("script", ["train_hybrid_v3.py", "m6_fold_bank.py"])
def test_smoke_cli(v3, script, monkeypatch):
    path = v3.vae.ROOT / "scripts" / script
    monkeypatch.setattr(sys, "argv", [str(path), "--smoke-test"])
    runpy.run_path(str(path), run_name="__main__")
