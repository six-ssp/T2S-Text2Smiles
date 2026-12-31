"""Cross-stage M8-2 tests. Separate modules exercise enumeration, KV, OOF and eval."""
from pathlib import Path
import math
import os
import subprocess
import sys

import pytest
import torch


@pytest.fixture
def sft(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import train_m8_2
    torch.set_num_threads(2)
    return train_m8_2


@pytest.mark.parametrize("script", ["train_m8_2.py", "train_m8_2_rpo.py"])
def test_two_updates_and_auto_resume_offline(sft, script):
    root = sft.vae.ROOT
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(root/"src"), str(root), env.get("PYTHONPATH", "")])
    proc = subprocess.run([sys.executable, str(root/"scripts"/script), "--smoke-test", "--auto-resume"],
                          env=env, capture_output=True, text=True, cwd=root, check=True)
    assert '"resume_step": 2' in proc.stdout
    assert '"complete": true' in proc.stdout
    assert '"global_step": 2' in proc.stdout


def test_enumeration_curriculum_rotates_only_noncanonical_targets(sft, tmp_path):
    h = sft.Run(tmp_path, True)
    h.c = sft.config()
    # Synthetic sentinel spellings identify views without a stochastic test.
    for row in h.data.train + h.data.rows["external"]:
        row["aug"] = [[100+i] for i in range(3)]
    corpus = sft.Curriculum(h)
    chosen = [[] for _ in range(8)]
    for epoch in range(1, 7):
        ds, stats = corpus.epoch("broad", epoch)
        assert ds == corpus.epoch("broad", epoch)[0]
        assert stats["p_aug"] == .5
        for j, mode in enumerate(ds["modes"]):
            assert ds["canonical"][j] == corpus.rows[j]["ids"]
            if mode:
                chosen[j].append(ds["targets"][j][0])
            else:
                assert ds["targets"][j] == ds["canonical"][j]
    assert chosen == [[100, 101, 102]]*8
    assert sft.schedule(h.c, "deep", 34) == (.65, .03)
    assert sft.schedule(h.c, "deep", 35) == (.25, 0.)
    assert sft.schedule(sft.config(fold="A"), "deep", 16) == (.25, 0.)


def test_rpo_length_margin_and_guard(sft):
    from train_m8_2_rpo import length_means, objective, choose
    lp = torch.tensor([[-1., -2., -999.], [-1., -1., -1.]])
    keep = torch.tensor([[True, True, False], [True, True, True]])
    assert length_means(lp, keep).tolist() == [-1.5, -1.]
    policy = torch.tensor([[-.5, -1.], [-.5, -1.]], requires_grad=True)
    ref = policy.detach().clone().requires_grad_(True)
    delta = torch.tensor([.05, .75])
    c = sft.config()["rpo"]
    loss, nll, ratio = objective(policy, ref, delta, c)
    assert ratio.item() == 0 and nll.item() == .5
    assert loss.item() == pytest.approx(.9*math.log(2))
    loss.backward()
    assert ref.grad is None and policy.grad[0, 0] < 0 < policy.grad[0, 1]
    assert (policy.grad[1, 0]/policy.grad[0, 0]).item() == pytest.approx(1.25/.55)

    def candidate(nll, exact, morgan):
        return dict(retention=dict(val_nll_256=nll), val_exact_256=exact, val_morgan_256=morgan)
    rows = [candidate(.3, .3, .6), candidate(.451, .8, .9), candidate(.449, .3, .61)]
    assert choose(rows, c["retention_tolerance"]) is rows[2]


def test_real_interruption_rpo_replays_remaining_half_only(sft, tmp_path, monkeypatch):
    import train_m8_2_rpo as rpo
    rpo.smoke_run(tmp_path)
    real = rpo.update
    calls = []

    def disconnect(*args):
        calls.append(True)
        if len(calls) == 2:
            raise InterruptedError
        real(*args)

    with monkeypatch.context() as patch:
        patch.setattr(rpo, "update", disconnect)
        with pytest.raises(InterruptedError):
            rpo.train(tmp_path, smoke=True)
    path = tmp_path/"checkpoints"/rpo.RPO/"latest.pt"
    ckpt = sft.read_pt(path)
    assert ckpt["global_step"] == 1
    assert {"scaler", "scheduler", "model", "optimizer", "ema", "config", "best_metric"} <= ckpt.keys()
    report = rpo.train(tmp_path, smoke=True, auto=True)
    assert [r["step"] for r in report["history"]] == [0, 1, 2]
    assert report["history"][:2] == ckpt["extra"]["history"]
    assert sum(r.get("pref_count", 0) for r in report["history"]) == report["source"]["total_pairs"]
    assert sum(r.get("replay_count", 0) for r in report["history"]) == 1


def test_sft_interruption_at_phase_boundary_and_hash_guard(sft, tmp_path, monkeypatch):
    original = sft.one_epoch

    def stop(h, ds, phase, *args):
        if phase == "deep":
            raise InterruptedError
        return original(h, ds, phase, *args)

    with monkeypatch.context() as patch:
        patch.setattr(sft, "one_epoch", stop)
        with pytest.raises(InterruptedError):
            sft.train(tmp_path, smoke=True)
    folder = tmp_path/"checkpoints"/sft.SFT
    latest = folder/"latest.pt"
    assert sft.read_pt(latest)["global_step"] == 1
    result = sft.train(tmp_path, smoke=True, resume=latest)
    assert [r["phase"] for r in result["history"]] == ["broad", "deep"]
    assert result["global_step"] == 2
    with (folder/"best.pt").open("ab") as f:
        f.write(b"guard")
    with pytest.raises(ValueError, match="changed"):
        sft.load_best(tmp_path, smoke=True)
