"""Offline M8-1 selection firewall, strict denominators, paired tests and one-shot resume."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def m8(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_m8_1
    torch.set_num_threads(2)
    return eval_m8_1


def test_space_is_only_lm_and_cosine(m8):
    bank = dict(groups=[["CC", "CO"], ["", "C"], ["", ""]],
                logp=torch.tensor([[-1., -2.], [-1., -2.], [-1., -2.]]),
                cos=torch.tensor([[.1, .9], [0., 0.], [0., 0.]]),
                scorable=torch.tensor([[True, True], [False, False], [False, False]]),
                valid=torch.tensor([[True, True], [False, True], [False, False]]))
    assert m8.space(bank, dict(a=.25, b=1.)) == ["CO", "C", ""]
    assert m8.space(bank, dict(a=1., b=1.)) == ["CC", "C", ""]
    bank["scorable"][0, 1] = False
    assert m8.space(bank, dict(a=.25, b=1.))[0] == "CC"


def test_fixed_lock_criterion_excludes_sft_and_oracle(m8):
    scores = {mode + "_" + d: dict(exact_count=2, morgan_fts=.5)
              for mode in m8.RL for d in (*m8.PURE, "space")}
    for name in ("sft_greedy", "tiered_oracle", "tiered_verifier"):
        scores[name] = dict(exact_count=100, morgan_fts=1.)
    rules = dict(tiered=m8.GRID[0], exact_only=m8.GRID[-1])
    assert m8.select(scores, rules) == dict(model="exact_only", decoder="greedy")
    scores["tiered_raw16"]["morgan_fts"] = .6
    scores["tiered_space"] = dict(exact_count=3, morgan_fts=.1)
    assert m8.select(scores, rules) == dict(model="tiered", decoder="space", **m8.GRID[0])
    assert m8.select(scores, rules, pure=True) == dict(model="tiered", decoder="raw16")


def test_reject_unmatched_design(m8):
    reports = {k: dict(training_complete=True, config=dict(mode=k, seed=42, total_steps=2, weights=k),
                       source=dict(replay="fixed"), global_step=2, step=2, optimizer_steps=4) for k in m8.RL}
    m8.matched(reports)
    reports["tiered"]["config"]["seed"] = 43
    with pytest.raises(ValueError, match="Unmatched"):
        m8.matched(reports)
    reports["exact_only"]["config"]["seed"] = 43
    reports["tiered"]["source"]["replay"] = "drift"
    with pytest.raises(ValueError, match="Unmatched"):
        m8.matched(reports)
    reports["exact_only"]["optimizer_steps"] = 3
    with pytest.raises(ValueError, match="Incomplete"):
        m8.matched(reports)


def test_archived_pairing_requires_prompt_order_and_hits(m8, tmp_path, monkeypatch):
    # Equal marginal counts alone cannot establish pairing.
    assert m8.HISTORICAL == {"greedy": 1035, "raw": 1070, "control": 1093,
                            "neuro_symbolic_v2": 1126, "ensemble_neuro": 1145}
    rt = SimpleNamespace(smoke=False, root=tmp_path, checked=lambda _: {})
    folder = tmp_path / "runs" / m8.M7
    folder.mkdir(parents=True)
    rows = [dict(smiles="CC", description="first"), dict(smiles="CO", description="second")]
    lock, report = folder / "weights.json", folder / "metrics.json"
    m8.vae.write_json(lock, {"synthetic": True})
    monkeypatch.setattr(m8, "M7_LOCK", m8.vae.digest(lock))
    info = dict(weights_sha256=m8.M7_LOCK, hashes=dict(prompts=m8.digest_json(["first", "second"])))
    pred = {k: ["CC", ""] for k in m8.HISTORICAL}
    pred["ensemble"] = ["", ""]  # Wrong dual arm: must not be selected.
    _, sha = m8.sealed(folder / "chebi_predictions.json", dict(info=info, predictions=pred))
    m8.vae.write_json(report, dict(chebi_trace=dict(trace_sha256=sha)))
    monkeypatch.setattr(m8, "M7_REPORT", m8.vae.digest(report))
    monkeypatch.setattr(m8, "HISTORICAL", dict.fromkeys(m8.HISTORICAL, 1))
    archived = m8.historical(rt, "synthetic", rows)
    assert archived["m7_ensemble_neuro"] == ["CC", ""] and "m7_ensemble" not in archived
    with pytest.raises(ValueError, match="Unpaired"):
        m8.historical(rt, "synthetic", rows[::-1])
    monkeypatch.setitem(m8.HISTORICAL, "greedy", 2)
    with pytest.raises(ValueError, match="Wrong historical arm"):
        m8.historical(rt, "synthetic", rows)


def test_seal_recovers_pending_file_but_not_mutation(m8, tmp_path):
    path = tmp_path / "trace.json"
    obj, sha = m8.sealed(path, dict(rows=[1, 2]))
    path.replace(path.with_suffix(".pending.json"))
    assert m8.sealed(path) == (obj, sha)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed sealed"):
        m8.sealed(path)


def test_validation_and_one_trace_per_corpus(m8, tmp_path, monkeypatch):
    from train_m8_grpo import tiny_clean, fit
    h = tiny_clean(tmp_path)
    for mode in m8.RL:
        fit(h, mode)
    rt = m8.Experiment(tmp_path, smoke=True)
    with pytest.raises(ValueError, match="unauthorized"):
        m8.final(rt, "0" * 64)
    sha = m8.publish(rt)
    assert not list(rt.folder.glob("*_predictions.json"))
    lock = rt.checked(sha)
    val = m8.read(rt.folder / "validation.json")
    assert len(val["generation"]) == 15 and set(val["oracle"]) == set(m8.STAGES)
    assert lock["production"] == val["production"]
    for mode in m8.STAGES:
        for decoder, width in m8.PURE.items():
            path = rt.folder / f"val_{mode}_{decoder}.progress.json"
            setup = m8.read(path)["setup"]
            assert setup["beam"] == width and setup["drop"] is True
    with pytest.raises(FileExistsError):
        m8.publish(rt)
    with pytest.raises(ValueError, match="unauthorized"):
        m8.chebi(rt, "0" * 64)

    # Interrupt just after committing the entire ChEBI panel, then forbid
    # re-decoding those rows or any further validation selection.
    with monkeypatch.context() as context:
        def stop(*args):
            raise InterruptedError
        context.setattr(m8, "handwritten", stop)
        with pytest.raises(InterruptedError):
            m8.final(rt, sha)
    assert (rt.folder / "chebi.json").exists()
    restarted = m8.Experiment(tmp_path, smoke=True)
    monkeypatch.setattr(m8, "chebi", lambda *_: pytest.fail("second ChEBI pass"))
    monkeypatch.setattr(m8, "select", lambda *_: pytest.fail("held-out selection"))
    result = m8.final(restarted, sha)
    assert result["test_previously_seen"] and result["weights_sha256"] == sha
    assert len(result["probes"]) == 8 and set(result["probe_bank_hits"]) == set(m8.RL)
    assert result["test_len256"]["exact_only_greedy"]["count"] == 3
    for name, row in result["test_rdkit"].items():
        assert row["count"] == 4 and row["excluded"] == 1
        assert row["exact_count"] == result["test_len256"][name]["exact_count"]
        assert {"inchi_exact", "bleu4", "maccs_fts", "rdk_fts", "morgan_fts", "sparse_morgan",
                "validity", "fcd", "uniqueness", "novelty"} <= row.keys()
    paired = result["paired"]["test_len256"]
    assert "tiered_raw16_vs_exact_only_raw16" in paired
    for base in m8.HISTORICAL:
        stats = paired["tiered_greedy_vs_m7_" + base]
        assert stats["paired_cluster_bootstraps"] == 10000 and 0 <= stats["mcnemar_p"] <= 1
        assert len(stats["exact_ci"]) == 2
    external = m8.read(rt.folder / "pcdes_zeroshot.json")
    assert not external["retuned"] and external["production"] == lock["production"]
    assert external["paired_disjoint"]["count"] == 3 and external["all_disjoint"]["count"] == 2
    assert len(list(rt.folder.glob("*_predictions.json"))) == 3
    with pytest.raises(FileExistsError):
        m8.final(restarted, sha)
    path = rt.folder / "val_sft_greedy.progress_0.pt"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed validation predictions"):
        rt.checked(sha)
