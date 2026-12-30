"""M6 strict historical parity, compatibility, attribution and paired inference."""
import json
import math
from pathlib import Path
import random

import pytest

from t2s.utils.chemistry import evaluate_smiles_predictions


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m6_metrics
    return m6_metrics


def test_strict_parity_and_compatibility_denominators(m):
    pred = ["", "C(C)O", "CCO", "COC", "CCCCCCCCCCCCCCCC(=O)O"]
    refs = ["CC", "CCO", "CCC", "CCO", "CCCCCCCCCCCCCCCCC(=O)O"]
    old = evaluate_smiles_predictions(pred, refs, ["CCO"], compute_fcd=False)
    out = m.generation(pred, refs, {"CCO"}, {"CCO", "COC"}, smoke=True)
    for name, value in old.items():
        if name.endswith("_fts"):
            value *= old["validity"]
        assert out[name] == pytest.approx(value) if value is not None else out[name] is None
    assert out["novelty_union"] == pytest.approx(1/3)
    assert out["exact_count"] == out["inchi_exact_count"] == 1
    assert out["inchi_exact"] == pytest.approx(.2)
    assert out["formula_flags"]["C-1"] == 2  # CCO vs CCC and two adjacent acid chains
    assert out["valid_count"] == 4
    valid = m.generation(pred[1:], refs[1:], set(), set(), smoke=True)
    assert valid["sparse_morgan"] == out["sparse_morgan"]
    homolog = m.generation(pred[-1:], refs[-1:], set(), set(), smoke=True)
    assert homolog["morgan_fts"] == 1 > homolog["sparse_morgan"] > 0
    json.dumps(out, allow_nan=False)


def test_partition_preserves_isotopes_and_distinguishes_stereo(m):
    refs = ["CC", "O", "CC=CC", "C/C=C/C", "C[C@H](Cl)O", "CCO", "CCO", "CCO"]
    pred = ["", "O", "C/C=C/C", "CC=CC", "C[C@@H](Cl)O", "COC", "[13CH3]CO", "CCCCO"]
    out = m.generation(pred, refs, set(), set(), smoke=True)
    assert out["partition"] == dict(invalid=1, exact=1, stereo_only=3, connectivity=1, formula_mismatch=2)
    assert out["stereo_subtypes"] == dict(missing=1, extra=1, changed=1)
    assert out["count_mae"]["C"] == pytest.approx(2/7)
    assert out["formula_flags"]["C+2"] == 1
    assert out["stereo_coverage"]["pred"]["double_assigned"] == .5
    assert out["chiral_morgan"] < out["morgan_fts"]


def test_levenshtein_nltk_parity_across_word_sizes(m):
    from nltk.metrics.distance import edit_distance

    rng = random.Random(42)
    for n in (0, 1, 5, 63, 64, 65, 129):
        a = "".join(rng.choices("CCOCN=#/@()", k=n))
        b = "".join(rng.choices("CCOCN=#/@()", k=85))
        assert m._distance(a, b) == m._distance(b, a) == edit_distance(a, b)


def test_oracle_empty_rows_and_input_guards(m):
    pred, refs = ["", "N"], ["CC", "N"]
    out = m.oracle([[], ["", "N", "N"]], refs)
    assert out == dict(m.quick(pred, refs), maccs_fts=.5)
    assert out["exact_count"] == 1 and out["morgan_fts"] == .5
    blank = m.generation(["", ""], refs, set(), set(), smoke=True)
    assert blank["valid_count"] == blank["bleu4"] == blank["morgan_fts"] == 0
    assert blank["sparse_morgan"] is None
    with pytest.raises(ValueError, match="equal"):
        m.quick([], refs)
    with pytest.raises(ValueError, match="reference"):
        m.quick(pred, ["not valid", "N"])


def test_paired_cluster_bootstrap_and_exact_discordants(m):
    pred = ["CC", "N", "O", "S", "P", "F"]
    base = ["", "", "", "", "", ""]
    prompts = ["one", "ＯＮＥ", "two", "three", "four", "five"]
    out = m.compare(pred, base, pred, prompts)
    assert out == m.compare(pred, base, pred, prompts)
    assert out["clusters"] == 5 and out["singleton_count"] == 4
    assert out["paired_cluster_bootstraps"] == 10000
    assert out["rescues"] == 6 and out["regressions"] == 0
    assert out["exact_ci"] == out["morgan_ci"] == [1., 1.]
    assert out["mcnemar_p"] == pytest.approx(2/64)
    assert out["mcnemar_singleton_p"] == pytest.approx(2/16)
    # Opposing outcomes in the same cluster must stay together.
    mixed = m.compare(["CC", ""], ["", "N"], pred[:2], prompts[:2])
    assert mixed["mcnemar_p"] == 1
    assert mixed["rescues"] == mixed["regressions"] == 1
    assert mixed["exact_ci"] == mixed["morgan_ci"] == [0., 0.]


def test_fcd_only_valid_generated_all_references_cached_and_failure_explicit(m, monkeypatch):
    calls = []

    class Fake:
        def precalc(self, samples):
            calls.append(samples)
            return len(samples)

        def metric(self, pref, pgen):
            return pref - pgen

    m._distribution.cache_clear()
    monkeypatch.setattr(m, "_engine", Fake)
    try:
        for _ in range(2):
            out = m.generation(["C", "", "O"], ["O", "F", "S"], set(), set())
            assert out["fcd"] == 1.
        assert calls == [["O", "F", "S"], ["C", "O"]]
        monkeypatch.setattr(Fake, "metric", lambda *_: math.nan)
        bad = m._fcd(["C", "O"], ["O", "F", "S"], False)
        assert bad["fcd"] is None and "Nonfinite" in bad["fcd_error"]
    finally:
        m._distribution.cache_clear()
