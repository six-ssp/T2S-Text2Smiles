"""Fusion, attribution controls and fail-closed single-use locks, offline."""
from pathlib import Path

import pytest
import torch


@pytest.fixture
def fusion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import m6_fusion
    torch.set_num_threads(1)
    return m6_fusion


def test_population_sd_clipping_duplicates_and_missing(fusion):
    x = torch.tensor([[0., .2, 40.], [5., 5., 8.], [2., 3., 4.]])
    keep = torch.tensor([[1, 1, 0], [1, 1, 1], [0, 0, 0]], dtype=torch.bool)
    v = fusion.standardize(x, keep)
    torch.testing.assert_close(v[0], torch.tensor([-.4, .4, 0.]))
    torch.testing.assert_close(v[1], torch.tensor([-1., -1., 2.])/2**.5)
    assert not v[2].any()
    spike = torch.zeros(1, 16)
    spike[0, 1] = 50.
    assert fusion.standardize(spike, torch.ones_like(spike, dtype=torch.bool))[0, 1] == 3


def _bank():
    valid = torch.tensor([[1, 1], [0, 1], [0, 0], [1, 1]], dtype=torch.bool)
    ok = torch.tensor([[0, 1], [0, 0], [0, 0], [1, 1]], dtype=torch.bool)
    zeros = torch.zeros_like(ok, dtype=torch.float)
    return dict(groups=[["C", "O"], ["", "N"], ["", ""], ["CCC", "C"]], scorable=ok,
                valid=valid, logp=zeros, mbr=zeros, cos=zeros)


def test_fallback_ties_and_shared_abstention(fusion):
    bank = _bank()
    assert fusion.choose(bank, .1) == ["O", "N", "", "CCC"]
    # Only one usable molecule is too long: abstain for that entire row, both arms.
    chem = fusion.describe_bank(bank)
    chem["CCC"] = ([1]*480, [2]*40, {})
    pairs, info = fusion._pairs(bank["groups"], bank["scorable"].tolist(), [[5]]*4, chem, ())
    assert len(pairs) == 1 and pairs[0][1] == 0
    assert info["causes"] == {"overflow": 1, "none_scorable": 2}
    chem["O"] = None
    assert fusion._pairs(bank["groups"], bank["scorable"].tolist(), [[5]]*4, chem, ())[0] == []


def test_matched_control_never_competes_and_grid_is_closed(fusion):
    bank = _bank()
    v = {key: torch.zeros_like(bank["logp"]) for key in fusion.ARMS}
    grid = fusion.surface(bank, ["O", "C", "C", "C"], v)
    assert list(map(len, grid.values())) == [3, 12, 12]
    assert {r["d"] for r in grid["neuro_symbolic"]} == {.025, .05, .1, .15}
    grid["smiles_only"][-1].update(J=2, exact_count=512)
    decision = fusion.decide(grid)
    assert decision["chosen"]["arm"] == "control"
    assert decision["locked"]["smiles_only"]["d"] == .025
    assert decision["best"]["smiles_only"]["d"] == .15


def test_admission_boundaries(fusion):
    base = dict(exact_count=154, morgan_fts=.688, J=.989)
    better = dict(exact_count=159, morgan_fts=.686, J=.996)
    assert fusion.admit(better, base)
    for kwargs in (dict(exact_count=158), dict(J=.989), dict(morgan_fts=.6859)):
        assert not fusion.admit(dict(better, **kwargs), base)
    one = dict(seconds=10, decision=dict(chosen=base))
    two = dict(seconds=16, decision=dict(chosen=better))
    assert fusion.width_gate(one, two)["selected_width"] == 16
    assert fusion.width_gate(one, dict(two, seconds=16.01))["selected_width"] == 10
    assert fusion.width_gate(one, two, seconds_budget=100)["selected_width"] == 10


def test_smoke_lock_and_no_second_evaluation(fusion, tmp_path):
    import eval_m6_2 as ev

    rt = ev.smoke(tmp_path)
    lock, sha = ev.checked(rt)
    assert lock["production"]["arm"] in {"control", "neuro_symbolic"}
    for name in ("chebi", "pcdes", "probes"):
        assert ev.read(rt.folder/(name+"_predictions.json"))["info"]["weights_sha256"] == sha
    with pytest.raises(FileExistsError):
        ev.run(rt)
    with pytest.raises(ValueError, match="requires a lock"):
        rt.bank("test", {}, 10)
    with pytest.raises(FileExistsError):
        ev.lock_weights(rt, {})
    (rt.folder/"weights.json").write_text("{}")
    with pytest.raises(ValueError, match="stale"):
        ev.checked(rt)
