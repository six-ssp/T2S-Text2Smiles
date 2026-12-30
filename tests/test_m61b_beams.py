"""Validation-only M6-1B bank separation, sealing and prefix diagnostics."""
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def ev(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_m6_1_val
    torch.set_num_threads(2)
    return eval_m6_1_val


def test_prefix_recomputes_consensus_and_excludes_unscorable(ev):
    groups = [["C"] * 7 + ["N", "O", "O"]]
    mbr = ev.consensus(groups)
    valid = torch.ones_like(mbr, dtype=torch.bool)
    ok = valid.clone()
    ok[:, 7] = False
    bank = dict(identity={"width": 10}, groups=groups, mbr=mbr,
                logp=mbr * 0, cos=mbr * 0, scorable=ok, valid=valid, decode_seconds=1., oom_retries=0)
    view = ev.prefix8(bank)
    assert not torch.equal(view["mbr"], mbr[:, :8])
    assert torch.equal(view["mbr"], ev.consensus([groups[0][:8]]))

    def score(bank, b=None):
        return dict(morgan_fts=0., exact_match=float(b == 0))

    d = ev.diagnostics(view, "ten", ["N"], score)
    assert d["shared_decode"] and d["search_width"] == 10 and d["width"] == 8
    assert d["oracle"]["exact_count"] == 1 and d["scorable_oracle"]["exact_count"] == 0
    assert d["valid"] == 8 and d["scorable"] == 7 and d["unique_per_prompt"] == 2
    assert d["best_control"]["weights"]["mbr"] == 0
    assert d["best_three_signal"]["weights"]["mbr"] == .1
    with pytest.raises(ValueError, match="Beam-10"):
        ev.prefix8(dict(bank, identity={"width": 16}))


def test_independent_search_and_sealed_reuse(ev, tmp_path, monkeypatch):
    def data():
        return ev.DataV3(tmp_path, True, prior_lineage="m5_v2")

    ev.train(data())
    calls = []
    generate = ev.generate_bank

    def observe(h, model, ds, n, **kwargs):
        assert not {"refs", "targets", "gold"} & ds.keys()
        calls.append((kwargs["beam"], kwargs.get("drop", False)))
        return generate(h, model, ds, n, **kwargs)

    monkeypatch.setattr(ev, "generate_bank", observe)
    result = ev.evaluate(data())
    assert result["complete"] and result["validation_only"] and result["prior_lineage"] == "m5_v2"
    assert calls == [(10, False), (16, False), (1, False), (1, True)]
    folder = tmp_path / "runs" / ev.REPORT
    val = json.loads((folder / "metrics.json").read_bytes())["val_512"]
    banks = val["banks"]
    assert banks["prefix8"]["bank_sha256"] == val["bank_sha256"] == banks["beam10"]["bank_sha256"]
    assert banks["prefix8"]["raw"] == banks["beam10"]["raw"] == val["beam10_raw"]
    assert banks["beam10"]["bank_sha256"] != banks["beam16"]["bank_sha256"]
    for width, suffix in ((10, ""), (16, "16")):
        path = folder / f"val_512_beams{suffix}.pt"
        row = banks[f"beam{width}"]
        assert row["bank_sha256"] == ev.vae.digest(path)
        assert row["width"] == row["search_width"] == width and not row["shared_decode"]
        assert row["weighted"] == row["sweep"]["0.1"]
        assert set(row["sweep"]) == {"0.0", "0.1", "0.25"}
        bank = ev.read_pt(path)
        assert not {"refs", "targets", "gold"} & bank.keys()
        assert bank["identity"]["width"] == width and bank["identity"]["alpha"] == .6
        assert bank["parents"].shape[:2] == (3, width)
    assert not list(folder.glob("*progress*"))
    calls.clear()
    assert ev.evaluate(data())["val_512"]["banks"] == banks
    assert calls == [(1, False), (1, True)]
    with (folder / "val_512_beams16.pt").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="Changed validation bank"):
        ev.evaluate(data())
