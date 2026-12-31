"""Offline M8-2 graph aggregation, validation firewall, and paired resume."""
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def ev(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_m8_2
    torch.set_num_threads(2)
    return eval_m8_2


def test_logsumexp_graph_marginal_over_both_roots(ev):
    masses = ev.graph_masses(["OCC", "CCO", "CN", ""], [-1., -1., -.5, 0.])
    assert masses == pytest.approx({"CCO": -1 + math.log(2), "CN": -.5})
    assert max(masses, key=masses.get) == "CCO"
    # No underflow or collapse to achiral connectivity.
    stereos = ev.graph_masses(["C/C=C/C", "C/C=C\\C"], [-1000., -1100.])
    assert sorted(stereos.values()) == [-1100., -1000.]
    with pytest.raises(ValueError, match="Nonfinite"):
        ev.graph_masses(["C"], [math.nan])

    def bank(smiles, raw, scaled):
        return dict(groups=[smiles + [""]*8, [""]*10],
                    raw_logp=torch.tensor([raw + [-2.]*8, [-1.]*10]),
                    logp=torch.tensor([scaled + [-2.]*8, [-1.]*10]))

    a = bank(["CN", "CCO"], [-.5, -1.], [-.5, -1.])
    b = bank(["OCC", ""], [-1., -1.], [-4., -1.])
    assert ev.marginalize(a, b) == ["CCO", ""]
    assert ev.marginalize(a, b, length_scaled=True) == ["CN", ""]
    b["raw_logp"] = b["raw_logp"][:, :9]
    with pytest.raises(ValueError, match="B10"):
        ev.marginalize(a, b)


def test_production_cannot_pick_dropped_or_verifier(ev):
    scores = {m + "_" + d: dict(exact_count=2, morgan_fts=.5)
              for m in ev.MODES for d in (*ev.PURE, "space", "rdkit")}
    rules = dict(sft=dict(a=.5, b=1.), rpo=dict(a=.25, b=1.))
    assert ev.select(scores, rules, False)["production"] == dict(model="sft", decoder="greedy")
    for k in ("sft_dropped_greedy", "sft_dropped_raw16", "rpo_marginal_scaled", "sft_oracle", "rpo_rdkit"):
        scores[k] = dict(exact_count=100, morgan_fts=1.)
    scores["sft_space"] = dict(exact_count=5, morgan_fts=.3)
    scores["rpo_marginal"] = dict(exact_count=2, morgan_fts=.6)
    selected = ev.select(scores, rules, True)
    assert selected["pure_single"] == selected["production"] == dict(model="rpo", decoder="marginal")
    assert selected["dual_space"] == dict(model="sft", decoder="space", **rules["sft"])
    assert selected["rdkit_ceiling"] == dict(model="rpo", decoder="rdkit")


def test_frozen_vae_eligibility_is_not_decoder_eligibility(ev, monkeypatch):
    bank = dict(groups=[["CCO", "CN"]], scorable=torch.tensor([[True, True]]),
                valid=torch.tensor([[True, True]]), logp=torch.tensor([[-1., -20.]]))
    monkeypatch.setattr(ev, "reencode", lambda *a, **kw: (torch.zeros(1, 2), torch.tensor([[False, True]])))
    rt = SimpleNamespace(data=SimpleNamespace(device="cpu"), workers=None)
    ev.Experiment.rerank(rt, bank, dict(text=torch.ones(1, 3)))
    assert ev.legacy.space(bank, dict(a=1., b=1.)) == ["CN"]
    assert bank["valid"].all() and bank["groups"][0][0] == "CCO"


def test_retention_guard_and_sft_parent_are_mandatory(ev):
    def row(nll):
        return dict(retention=dict(val_nll_256=nll))
    report = dict(history=[row(1.)], leaders=dict(deep=row(1.15)), source=dict(sft_sha256="one"),
                  config=dict(rpo=dict(retention_tolerance=.15)))
    assert ev.retention_guard(report, "one")["selected_nll"] == 1.15
    with pytest.raises(ValueError, match="retention guard"):
        ev.retention_guard(report, "two")
    for nll in (1.151, math.nan):
        report["leaders"]["deep"] = row(nll)
        with pytest.raises(ValueError, match="retention guard"):
            ev.retention_guard(report, "one")


def test_historical_predictions_must_be_paired_and_in_source_order(ev, tmp_path, monkeypatch):
    rt = SimpleNamespace(root=tmp_path, smoke=False)
    folder = tmp_path / "runs" / ev.legacy.RUN
    folder.mkdir(parents=True)
    rows = [dict(smiles="CC", description="a"), dict(smiles="CO", description="b")]
    monkeypatch.setattr(ev.legacy, "historical", lambda *_: {})
    monkeypatch.setattr(ev, "M81_HITS", {"tiered_greedy": 1})
    ev.vae.write_json(folder / "weights.json", dict(locked=True))
    monkeypatch.setattr(ev, "M81_LOCK", ev.vae.digest(folder / "weights.json"))
    identity = dict(weights_sha256=ev.M81_LOCK, corpus="chebi", prompts_sha256=ev.digest_json(["a", "b"]))
    _, sha = ev.sealed(folder / "chebi_predictions.json",
                       dict(identity=identity, predictions=dict(tiered_greedy=["CC", "N"])))
    ev.vae.write_json(folder / "metrics.json", dict(chebi_trace=dict(trace_sha256=sha)))
    monkeypatch.setattr(ev, "M81_REPORT", ev.vae.digest(folder / "metrics.json"))
    old = ev.historical(rt, "synthetic", rows)
    assert ev.expand_archive(old, [0, 2], 4) == dict(m8_1_tiered_greedy=["CC", "", "N", ""])
    with pytest.raises(ValueError, match="Unpaired"):
        ev.historical(rt, "synthetic", rows[::-1])
    with pytest.raises(ValueError, match="mapping"):
        ev.expand_archive(old, [2, 0], 4)
    monkeypatch.setitem(ev.M81_HITS, "tiered_greedy", 2)
    with pytest.raises(ValueError, match="Wrong archived"):
        ev.historical(rt, "synthetic", rows)


def test_single_locked_trace_and_resumable_panels(ev, tmp_path, monkeypatch):
    from train_m8_2_rpo import smoke
    smoke(tmp_path)
    first = ev.Experiment(tmp_path, smoke=True, diagnostic=True)
    diag, digest = ev.diagnostic(first)
    assert set(first.models) == {"sft"} and not first.path.exists()
    assert {"sft_dropped_raw16", "sft_raw16", "sft_aug16", "sft_marginal"} <= diag["generation"].keys()
    rt = ev.Experiment(tmp_path, smoke=True)
    with pytest.raises(ValueError, match="unauthorized"):
        ev.chebi(rt, "no lock")
    sha = ev.publish(rt)
    lock = rt.checked(sha)
    assert lock["diagnostic_sha256"] == digest
    assert not list(rt.folder.glob("*_predictions.json"))
    for name, (width, mode, drop) in {**ev.SEARCH, **ev.DROP}.items():
        cursor = rt.folder / f"val_sft_{name}.progress.json"
        assert diag["cursors"]["sft_" + name] == ev.vae.digest(cursor)
        setup = ev.read(cursor)["setup"]
        assert setup["beam"] == width and setup["drop"] is drop
        assert setup["identity"]["mode_id"] == mode
    with pytest.raises(FileExistsError):
        ev.publish(rt)
    with pytest.raises(ValueError, match="unauthorized"):
        ev.pcdes(rt, "0" * 64)

    def interrupt(*_):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(ev, "handwritten", interrupt)
        with pytest.raises(InterruptedError):
            ev.final(rt, sha)
    assert (rt.folder / "chebi.json").is_file()
    again = ev.Experiment(tmp_path, smoke=True)
    monkeypatch.setattr(ev, "chebi", lambda *_: pytest.fail("second ChEBI evaluation"))
    monkeypatch.setattr(ev, "select", lambda *_: pytest.fail("held-out selection"))
    result = ev.final(again, sha)
    assert result["weights_sha256"] == sha and result["test_previously_seen"]
    assert len(list(rt.folder.glob("*_predictions.json"))) == 3
    assert len(result["probes"]) == 8 and set(result["probe_bank_hits"]) == set(ev.MODES)
    expected = {m+"_"+d for m in ev.MODES for d in (*ev.PURE, "space")}
    assert set(result["test_rdkit"]) == expected == set(result["probe_hits"])
    assert result["test_len256"]["sft_raw16"]["count"] == 3
    assert result["test_rdkit"]["sft_raw16"]["count"] == 4
    assert result["test_rdkit"]["sft_raw16"]["excluded"] == 0
    assert result["beyond_len256"]["sft_raw16"]["count"] == 1
    assert len(ev.read(rt.folder / "chebi_predictions.json")["banks"]["sft"]["groups"]) == 4
    paired = result["paired"]["test_len256"]
    assert "rpo_marginal_vs_sft_marginal" in paired
    for base in ["m7_" + k for k in ev.legacy.HISTORICAL] + ["m8_1_" + k for k in ev.M81_HITS]:
        stats = paired["rpo_greedy_vs_" + base]
        assert stats["paired_cluster_bootstraps"] == 10000 and 0 <= stats["mcnemar_p"] <= 1
        assert len(stats["exact_ci"]) == 2
    external = ev.read(rt.folder / "pcdes_zeroshot.json")
    assert not external["retuned"] and external["production"] == lock["production"]
    assert external["paired_disjoint"]["count"] == 3 and external["all_disjoint"]["count"] == 2
    with pytest.raises(FileExistsError):
        ev.final(rt, sha)
    cursor = rt.folder / "val_sft_raw10.progress_0.pt"
    cursor.write_bytes(cursor.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed validation predictions"):
        rt.checked(sha)
