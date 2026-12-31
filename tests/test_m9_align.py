"""Offline checks for the native XL interface, contrastive masks and v5 resume."""

from pathlib import Path
import sys

import pytest
import torch


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_align_v5
    torch.set_num_threads(2)
    return train_align_v5


def test_v5_production_projections_and_margin(stage):
    c = stage.vae.load_config(stage.CONFIG)["alignment"]
    assert stage.BACKBONES[c["text_model_name"]] == (24, 1024)
    assert (c["batch_size"], c["grad_accum"], c["checkpoint_threshold_mib"]) == (512, 1, 68*1024)
    assert c["phases"]["broad"]["validate"] == [1, 2, 4, 6]
    assert c["phases"]["hard"]["validate"] == list(range(2, 21, 2))
    model = stage.ChemTextAligner(**{k: c[k] for k in (
        "chem_in_dim", "text_in_dim", "align_dim", "proj_hidden_dim", "dropout", "init_temperature")})
    mol = model.encode_chem(torch.randn(4, 64, 32))
    text = model.encode_text(torch.randn(4, 1024))
    assert mol.shape == text.shape == (4, 512)
    torch.testing.assert_close(mol.norm(dim=-1), torch.ones(4))
    pos = torch.eye(4, dtype=torch.bool)
    rank = torch.ones((4, 2), dtype=torch.bool)
    # Tied negatives make the expected hinge exactly the configured margin.
    local = mol.detach()[:, None].expand(-1, 2, -1).requires_grad_()
    out = stage.objective(text, mol, model.logit_scale, pos, torch.ones_like(pos), local, rank,
                          rank, margin=c["margin"], rank_weight=c["rank_weight"])
    torch.testing.assert_close(out["loss_rank"], torch.tensor(.1))
    torch.testing.assert_close(out["loss"], .5*(out["loss_base"] + out["loss_hard"]) + .25*out["loss_rank"])
    out["loss"].backward()
    assert local.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_v5_true_batch_and_replay_coverage(stage):
    tokens = [[0] * (1 + i % 64) for i in range(1025)]
    broad = stage.epoch_batches(tokens, 850, 512, "broad", 150, 123)
    assert sorted(map(len, broad)) == [256, 257, 512]
    assert sorted(i for batch in broad for i in batch) == list(range(1025))
    hard = stage.epoch_batches(tokens, 850, 512, "hard", 150, 123)
    assert hard == stage.epoch_batches(tokens, 850, 512, "hard", 150, 123)
    rows = [i for batch in hard for i in batch]
    assert len(rows) == len(set(rows)) == 1000
    assert set(range(850)) <= set(rows)
    assert sum(i >= 850 for i in rows) == 150


def test_v5_multi_caption_and_external_rival_mining(stage, tmp_path):
    cfg = stage.configuration(tmp_path, True)
    model = stage.AlignmentV5(stage.Runtime(tmp_path, cfg, "cpu", True))
    rows = [dict(inchikey=block*14 + "-" + suffix, text=text, source=source)
            for block, suffix, text, source in [
                ("A", "1", "acid", "chebi"),
                ("A", "1", "a different prompt", "chebi"),
                ("A", "2", "same connectivity", "pubchem"),
                ("B", "1", " ACID ", "pubchem"),
                ("C", "1", "Systematic IUPAC name: example", "iupac"),
                ("D", "1", "other", "pubchem"),
                ("E", "1", "another", "pubchem"),
            ]]
    z = torch.randn(len(rows), 4, 16).half()
    targets = stage.Targets(rows, 2, z)
    masks, hard, _ = targets.batch([0, 1, 2, 3])
    assert hard is None
    assert masks["positive"][0].tolist() == [True, True, False, False]
    assert masks["allowed"][0].tolist() == [True, True, False, False]
    assert not masks["allowed"][3, :2].any()
    targets.mine(model, rows, depth=1)
    assert sorted(targets.neighbors[0, 0].tolist()) == [5, 6]
    masks, hard, _ = targets.batch([0, 5], hard_epoch=1)
    assert hard.shape == (2, 2, 4, 16)
    assert masks["rank"][0].all() and not masks["rank"][1].any()  # replay
    assert masks["extend"].sum() == 1  # row 5 is already in-batch


def test_v5_smoke_resume_and_frozen_export(stage, tmp_path, monkeypatch):
    folder = tmp_path / "checkpoints" / stage.RUN
    broad = stage.run(tmp_path, True, stop_after_broad=True)
    assert broad["global_step"] == 1 and not broad["complete"]
    assert not (folder / "best.pt").exists()
    replace = Path.replace

    def interrupt(src, dst):
        if dst == folder / "best.pt":
            raise InterruptedError
        return replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(InterruptedError):
            stage.run(tmp_path, True, auto_resume=True)
    state = stage.read_pt(folder / "latest.pt")
    assert {"model", "optimizer", "scaler", "scheduler", "epoch", "global_step", "best_metric", "config"} <= state.keys()
    assert state["global_step"] == 2 and state["scheduler"]["last_epoch"] == 1
    assert state["extra"]["history"][-1]["masks"]["rank_terms"] > 0
    report = stage.run(tmp_path, True, auto_resume=True)
    assert report["complete"] and report["global_step"] == report["best_epoch"] == 2
    assert report["best_metric"] == stage.selection(report["val_len384"])[0]
    assert report == stage.run(tmp_path, True, auto_resume=True)
    model = stage.load_aligner(tmp_path, "cpu", smoke=True)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    rows = [dict(text=f"synthetic molecule {i}") for i in range(5)]
    pooled = stage.embed_text(model, rows, batch_size=2)
    projected = stage.embed_text(model, rows, batch_size=2, projected=True)
    assert pooled.dtype == projected.dtype == torch.float16
    assert pooled.shape == projected.shape == (5, 64)
    torch.testing.assert_close(projected.float().norm(dim=1), torch.ones(5), atol=1e-3, rtol=0)
    score = stage.evaluate(model, rows, torch.randn(5, 4, 16), batch_size=2)
    assert score["count"] == 5 and score["m2t_r@5"] == score["t2m_r@5"] == 1.
    monkeypatch.setattr(sys, "argv", ["train_align_v5.py", "--smoke-test", "--work-root",
                                      str(tmp_path), "--auto-resume"])
    stage.main()
    with (folder / "best.pt").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        stage.load_aligner(tmp_path, "cpu", smoke=True)
