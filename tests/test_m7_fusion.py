"""Tiny, offline M7-2 checks. No weights, data, or test-set labels required."""
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def fusion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import m7_fusion
    return m7_fusion


def _beam(values, offset=0.):
    row = values + [""]*(10-len(values))
    return dict(groups=[row], valid=torch.tensor([list(map(bool, row))]),
                logp=-torch.arange(10.)[None] - offset, cids=["A"],
                identity=dict(width=10, alpha=.6))


def _attach(fusion, bank):
    zeros = (torch.zeros_like(bank["logp"]), bank["valid"])
    return fusion.attach_cosines(bank, zeros, zeros)


def test_pool_canonical_isomers_blank_invalid_agreement_and_best_lm(fusion):
    left = _beam(["OCC", "CCO", "C/C=C/C", "C("], offset=3.5)
    right = _beam(["N", "C/C=C\\C", "CCO"])
    bank = fusion.pool(left, right)
    assert bank["groups"] == [["N", "C/C=C\\C", "CCO", "C/C=C/C"]+[""]*16]
    assert bank["logp"][0, :4].tolist() == [0., -1., -2., -5.5]
    assert bank["agree"].tolist() == [[0., 0., 1., 0.] + [0.]*16]
    assert bank["valid"].sum() == 4 and "scorable" not in bank
    # Inputs and their duplicates are untouched for single-model evaluation.
    assert left["groups"][0][:2] == ["OCC", "CCO"]


def test_repeated_raw_mass_without_false_agreement(fusion):
    left = _beam(["C", "C", "C"])
    right = _beam(["O"])
    pooled = fusion.pool(left, right)
    # Tied LM scores retain M7 first. Invalid raw slots vote zero, and the
    # candidate itself is excluded exactly once, leaving two other C votes.
    assert pooled["groups"][0][:2] == ["C", "O"]
    assert not pooled["agree"].any()
    assert pooled["mbr"][0, 0].item() == pytest.approx(2/19)
    assert pooled["mbr"][0, 1].item() == 0.


def test_mismatched_prompts_width_and_logp_are_rejected(fusion):
    beam = _beam(["C", "N"])
    with pytest.raises(ValueError, match="prompt order"):
        fusion.pool(beam, dict(beam, cids=["B"]))
    with pytest.raises(ValueError, match="Beam-10"):
        fusion.pool(beam, dict(beam, identity=dict(width=16)))
    with pytest.raises(ValueError, match="normalized"):
        fusion.pool(beam, dict(beam, raw_logp=beam["logp"], lengths=torch.full((1, 10), 4)))


def test_joint_eligibility_fallback_and_empty_pool(fusion):
    dual = fusion.pool(_beam(["N"]), _beam(["CO"]))
    x = torch.zeros_like(dual["logp"])
    one = dual["valid"].clone()
    one[0, 0] = False
    fusion.attach_cosines(dual, (x, dual["valid"]), (x, one))
    assert fusion.standalone(dual, x) == ["CO"]
    fusion.attach_cosines(dual, (x, ~one), (x, one))
    assert fusion.standalone(dual, x) == ["N"]
    empty = _attach(fusion, fusion.pool(_beam([]), _beam([])))
    assert fusion.standalone(empty, x) == [""]
    with pytest.raises(ValueError, match="re-encoding"):
        fusion.attach_cosines(dual, (x[:, :-1], one), (x, one))


def _example():
    valid = torch.tensor([[True, True]])
    return dict(groups=[["C", "O"]], logp=torch.tensor([[-.2, -.4]]),
                cos=torch.tensor([[.5, .8]]), mbr=torch.tensor([[.5, .1]]),
                valid=valid, scorable=valid)


def test_ensemble_formula_and_no_verifier_ablation(fusion):
    dual = dict(_example(), cos2=torch.tensor([[.8, .1]]), agree=torch.tensor([[0., 1.]]))
    rule = dict(track="ensemble", lm=.25, align=.65, align_v2=.35, w_ag=.1, b=.1, d=.15)
    scores = torch.tensor([[-.3, .3]])
    # C: .605 -> .560; O: .565 -> .610, adding .15*V.
    assert fusion.choose(dual, dict(rule, d=0.)) == ["C"]
    assert fusion.choose(dual, rule, scores) == ["O"]
    with pytest.raises(ValueError, match="verifier scores"):
        fusion.choose(dual, rule)
    with pytest.raises(ValueError, match="bank disagree"):
        fusion.choose(_example(), rule, scores)
    with pytest.raises(ValueError, match="fusion scores"):
        fusion.choose(dual, rule, scores*float("nan"))


def test_exact_grids_d_zero_shared_and_ties(fusion):
    single = _example()
    dual = _attach(fusion, fusion.pool(_beam(["C"]), _beam(["O"])))
    for bank, expected in ((single, [3, 15, 15]), (dual, [6, 12, 12])):
        signals = {arm: torch.zeros_like(bank["logp"]) for arm in fusion.ARMS}
        grid = fusion.surface(bank, ["O"], signals)
        assert list(map(len, grid.values())) == expected
        assert all(not row["d"] for row in grid[fusion.CONTROL])
        assert all(row["d"] for arm in fusion.ARMS for row in grid[arm])
        if bank is single:
            for arm in fusion.ARMS:
                assert {(row["b"], row["d"]) for row in grid[arm]+grid[fusion.CONTROL]} == {
                    (b, d) for b in (0., .1, .25) for d in (0., .05, .1, .15, .25, .35)}
        else:
            assert sum(map(len, grid.values())) <= 36
        selection = fusion.decide(grid)
        assert selection["chosen"]["arm"] == fusion.CONTROL
        assert set(fusion.predictions(bank, signals, selection["locked"])) == {fusion.CONTROL, *fusion.ARMS}
        json.dumps([selection, fusion.GRID], allow_nan=False)
        if bank is single:
            assert fusion.single_decision({16: selection, 10: selection})["width"] == 10


def test_matched_comparison_distinct_from_optimized_rules(fusion):
    signals = {arm: torch.zeros(1, 2) for arm in fusion.ARMS}
    grid = fusion.surface(_example(), ["C"], signals)
    grid[fusion.SYMBOLS][-1].update(J=1.9)
    grid[fusion.SMILES][0].update(J=2.)
    selection = fusion.decide(grid)
    assert selection["chosen"]["arm"] == fusion.SMILES
    match = selection["matched_smiles"]
    assert match["arm"] == fusion.SMILES and match["d"] == .35 and match["b"] == .25
    assert selection["locked"][fusion.SMILES]["d"] == .05
