"""Paired M4-B reranking, diagnostic masks and validation-only selection."""
from pathlib import Path

import pytest
import torch


@pytest.fixture
def beams(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m5_beams
    return m5_beams


def test_beam_separation_excludes_equivalent_or_unscored_candidates(beams):
    groups = [["CCO", "OCC", "CCN", "CCC", "C"], ["CC", "C", "C", "C", "C"]]
    refs = ["CCO", "CC"]
    ok = torch.tensor([[True, True, True, True, False], [False, True, True, True, True]])
    bank = dict(competitors=beams._competitors(groups, refs, ok))
    cos = torch.tensor([[.8, .95, .5, .6, .99], [.1, .7, .8, .9, 1.]])
    assert beams._separation(bank, cos) == pytest.approx(
        dict(count=1, mean_margin=.2, win_rate=1., margin_ge_010=1.))


def test_beam_replay_and_lock(beams, tmp_path):
    beams.smoke(tmp_path)
    bank = beams.load_bank(tmp_path, beams.TEST)
    with pytest.raises(ValueError, match="selection requires validation"):
        beams.quick(bank, None, None)
    with pytest.raises(ValueError, match="validation beam lock"):
        beams.final(tmp_path, bank, None, None, "other-checkpoint")
    beams._path(tmp_path, beams.TEST).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cache changed"):
        beams.load_bank(tmp_path, beams.TEST)
