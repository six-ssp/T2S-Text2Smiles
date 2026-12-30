"""Offline outcome joins: denominators, matched contrasts, truncation and probes."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def panels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m6_panels
    return m6_panels


@pytest.fixture
def choices():
    rows = [
        dict(name="ethanol", smiles="CCO", description="alcohol", wordpieces=222),
        dict(name="alkene", smiles="C/C=C/C", description="trans isomer", wordpieces=223),
        dict(name="methanol", smiles="CO", description="ALCOHOL", wordpieces=7),
    ]
    groups = [["COC", "OCC"], [r"C/C=C\C", "C/C=C/C"], ["CO", "CO"]]
    scorable = torch.tensor([[True, True], [True, False], [False, True]])
    pred = dict(greedy=["COC", "", ""], raw=["COC", r"C/C=C\C", "CO"],
                control=["COC", r"C/C=C\C", "CO"], smiles_only=["OCC", r"C/C=C\C", "CO"],
                neuro_symbolic=["CCO", r"C/C=C\C", "CO"])
    return pred, groups, scorable, rows


def test_missing_rows_extend_every_denominator_without_mutation(panels, choices):
    pred, groups, scorable, rows = choices
    initial = deepcopy((pred, groups, rows))
    missing = [dict(smiles="C" * 16, description="16-carbon chain", wordpieces=250)]
    out = panels.panel(*choices, {"CCO"}, {"CCO", "CO"}, missing=missing, smoke=True)
    assert (pred, groups, rows) == initial
    assert out["count"] == 4 and out["excluded"] == 1
    scores = out["generation"]
    assert {s["count"] for s in scores.values()} == {4}
    assert scores["oracle"]["exact_count"] == 3
    assert scores["scorable_oracle"]["exact_count"] == 2
    neuro = scores["neuro_symbolic"]
    assert neuro["excluded"] == 1 and neuro["valid_count"] == 3
    assert neuro["partition"] == dict(exact=2, invalid=1, stereo_only=1, connectivity=0, formula_mismatch=0)
    assert neuro["exact_match"] == neuro["inchi_exact"] == .5
    assert neuro["morgan_fts"] == .75 and neuro["sparse_morgan"] == 1.
    assert neuro["novelty"] == pytest.approx(2/3) and neuro["novelty_union"] == pytest.approx(1/3)
    assert out["vs_raw"]["neuro_symbolic"] == dict(rescues=1, regressions=0)
    vs = out["paired"]["vs_control"]
    assert vs["exact_delta"] == .25 and vs["rescues"] == 1 and vs["regressions"] == 0
    assert vs["count"] == 4 and vs["clusters"] == 3 and vs["paired_cluster_bootstraps"] == 10000
    assert out["paired"]["vs_smiles_only"]["exact_ci"] == [0., 0.]
    json.dumps(out, allow_nan=False)


def test_prompt_truncation_and_overlapping_strata(panels, choices):
    missing = [dict(smiles="CCCC", description="trans-4-carbon", wordpieces=230)]
    out = panels.panel(*choices, set(), set(), missing=missing, smoke=True)
    d = out["prompt_diagnostics"]
    assert d["truncated"] == 2 and d["truncation_rate"] == .5 and d["content_limit"] == 222
    assert d["max_wordpieces"] == 230 and d["discarded_wordpieces"] == 9
    assert d["median_wordpieces"] == 222.5 and d["mean_wordpieces"] == (222+223+7+230)/4
    assert d["duplicate_texts"] == 0 and d["normalized_duplicates"] == 1
    strata = d["strata"]
    assert strata["stereo_cue"]["count"] == 2 and strata["carbon_cue"]["count"] == 1
    assert strata["untruncated"]["generation"]["neuro_symbolic"]["exact_match"] == 1.
    assert strata["truncated"]["generation"]["neuro_symbolic"]["exact_match"] == 0.
    no_c = panels.panel(*choices, set(), set(), smoke=True)["prompt_diagnostics"]["strata"]["carbon_cue"]
    assert no_c == dict(count=0, generation={})


def test_probes_canonical_availability_with_duplicates_and_stereo(panels, choices):
    alcohol, alkene, duplicate = panels.probes(*choices)
    assert alcohol["reference_in_bank"] and alcohol["reference_scorable"]
    assert alcohol["smiles_only"]["smiles"] == "CCO" and alcohol["smiles_only"]["exact_match"]
    assert not alcohol["control"]["connectivity_match"] and alcohol["control"]["formula_match"]
    assert alcohol["reference"]["stereochemistry_match"] is None
    assert alkene["reference_in_bank"] and not alkene["reference_scorable"]
    assert duplicate["reference_scorable"]
    assert alkene["reference"]["bonds"] == [(1, "E")]
    assert alkene["neuro_symbolic"]["bonds"] == [(1, "Z")]
    assert alkene["neuro_symbolic"]["connectivity_match"]
    assert not alkene["neuro_symbolic"]["stereochemistry_match"]
    assert not alkene["greedy"]["valid"] and alkene["greedy"]["chain"] is None
    assert alkene["greedy"]["morgan_fts"] == 0


def test_probe_chain_homolog_and_chirality(panels):
    rows = [dict(name="C16", smiles="C"*16 + "(=O)O", description="C16 acid"),
            dict(name="serine", smiles="N[C@@H](CO)C(=O)O", description="L-serine")]
    pred = dict(control=["C"*18 + "(=O)O", "N[C@H](CO)C(=O)O"])
    acid, chiral = panels.probes(pred, [[x] for x in pred["control"]], torch.ones((2, 1), dtype=torch.bool), rows)
    assert not acid["reference_in_bank"] and acid["control"]["morgan_fts"] == 1.
    assert acid["reference"]["formula"] == "C16H32O2" and acid["control"]["chain"] == 18
    assert not acid["control"]["formula_match"]
    assert chiral["control"]["sites"] == [(1, "R")] and chiral["reference"]["sites"] == [(1, "S")]
    assert chiral["control"]["connectivity_match"] and not chiral["control"]["exact_match"]
    json.dumps([acid, chiral], allow_nan=False)


def test_input_shape_and_arm_guards(panels, choices):
    pred, groups, scorable, rows = choices
    with pytest.raises(ValueError, match="Boolean mask"):
        panels.probes(pred, groups, scorable.float(), rows)
    with pytest.raises(ValueError, match="Boolean mask"):
        panels.probes(pred, groups, scorable[:, :1], rows)
    with pytest.raises(ValueError, match="prediction"):
        panels.panel(dict(pred, raw=[]), groups, scorable, rows, set(), set(), smoke=True)
    with pytest.raises(ValueError, match="reference-aware"):
        panels.panel(dict(pred, oracle=pred["control"]), groups, scorable, rows, set(), set(), smoke=True)
