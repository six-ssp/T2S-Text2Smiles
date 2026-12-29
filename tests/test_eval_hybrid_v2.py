"""Offline M5-2 regression checks: widths, stereo, split boundaries and lock integrity."""
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def ev(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_hybrid_v2
    return eval_hybrid_v2


def test_raw_prefix_recomputes_consensus_and_oracle(ev):
    groups = [["CC"] * 7 + ["N", "O", "O"]]
    cos = torch.zeros(1, 10)
    cos[0, -1] = 1.
    valid = torch.ones_like(cos, dtype=torch.bool)
    logp = -torch.arange(10).float().unsqueeze(0)
    mbr = ev.consensus(groups)
    bank = groups, cos, valid, logp, mbr
    widths = ev.paired_banks(bank)
    assert widths[10] is bank
    assert not torch.equal(widths[8][-1], mbr[:, :8])
    assert widths[8][-1][0, 0].item() == pytest.approx(6 / 7)
    assert ev.choose(widths[8])[0] == ev.choose(widths[10])[0] == ["CC"]
    assert ev.oracle_metrics(widths[8][0], ["O"])["exact_count"] == 0
    assert ev.oracle_metrics(widths[10][0], ["O"])["exact_count"] == 1
    with pytest.raises(ValueError, match="sorted Beam"):
        ev.paired_banks((groups, cos, valid, -logp, mbr))


def test_live_and_archived_alignment_use_identical_devices_and_scores(ev, tmp_path):
    from eval_onmanifold_rerank import reencode

    data = ev.DataV2(tmp_path, True)
    if torch.cuda.is_available():
        data.device = torch.device("cuda")
        data.dtype, data.enabled = ev.vae.resolve_amp_dtype("fp16", data.device)
        data.proj.to(data.device)
    groups = [["CC", "C", "", "CO"], ["CO", "N", "C", "CC"]]
    text = torch.randn(len(groups), data.cfg["alignment"]["align_dim"]).half()
    live, ok, latent = reencode(data, groups, text.to(data.device), return_latents=True)
    assert not ok[0, 2] and live[0, 2] == 0
    archived = ev._cosines(dict(groups=groups, **latent), data.proj, text)
    assert archived.device.type == live.device.type == "cpu"
    torch.testing.assert_close(live, archived, rtol=0., atol=1.e-6)


def test_probes_compare_isomeric_not_only_morgan(ev):
    assert len(ev.PROMPTS) == len(ev.TARGETS) == 8
    assert ev.probe_scores("c1ccccc1F", ev.TARGETS[0][1])["exact_match"]
    assert ev.probe_scores("c1ccccc1F", ev.TARGETS[0][1])["stereochemistry_match"] is None
    for name, ref in (ev.TARGETS[3], ev.TARGETS[5]):
        assert ev.probe_scores(ref, ref)["stereochemistry_match"], name
        inverted = ev.probe_scores(ref.replace("@@", "@", 1), ref)
        assert inverted["connectivity_match"] and not inverted["stereochemistry_match"]
        assert not inverted["exact_match"] and inverted["morgan_fts"] == 1.
    assert ev.probe_scores("", ev.TARGETS[1][1])["morgan_fts"] == 0.


def test_benchmark_excludes_failures_without_reordering(ev, monkeypatch):
    from types import SimpleNamespace

    tok, _, val, _ = ev.vae.tiny_data()
    data = SimpleNamespace(train_keys={"training"}, smoke=False, folder=None, tok=tok,
                           cfg={"data": {"max_mol_len": 32}})
    rows = [dict(val[0], cid=str(i), inchikey=str(i)) for i in range(3300)]
    rows[0]["selfies"] = None
    for row in rows[1:27]:
        row["selfies"] = "[C]" * 31
    monkeypatch.setattr(ev, "verified", lambda folder, file: rows)
    ds = dict(cids=[row["cid"] for row in rows[27:]], refs=[row["smiles"] for row in rows[27:]])
    assert ev.excluded(data, ds) == [val[0]["smiles"]] * 27
    with pytest.raises(ValueError, match="disagree"):
        ev.excluded(data, dict(ds, cids=ds["cids"][::-1]))
    data.train_keys.add(rows[0]["inchikey"])
    with pytest.raises(ValueError, match="leakage"):
        ev.excluded(data, ds)


def test_eval_once_after_weight_lock(ev, tmp_path, monkeypatch):
    data = ev.DataV2(tmp_path, True)
    ev.train(data)
    h, _ = ev.load_best(data)
    with pytest.raises(ValueError, match="not sealed"):
        ev.load_locked(data)
    lock = h.report.with_name("weights.json")
    guard = h.report.with_name("evaluating.lock")
    guard.touch()
    with pytest.raises(FileExistsError):
        ev.run(data)
    assert not lock.exists()
    guard.unlink()
    events = []
    prepare, decode, grid = ev.HybridV2.prepare, ev.decode, ev.grid_search

    def guarded(self, name, **kwargs):
        if name == ev.TEST:
            assert kwargs["locked"]
            assert ev.vae.digest(lock) == json.loads(h.report.read_text())["weights_sha256"]
        events.append(name)
        return prepare(self, name, **kwargs)

    def record(*args, **kwargs):
        events.append(("decode", args[3], kwargs.get("drop", False)))
        return decode(*args, **kwargs)

    def search(bank, refs):
        assert ev.TEST not in events
        events.append(("sweep", len(bank[0][0])))
        return grid(bank, refs)

    monkeypatch.setattr(ev.HybridV2, "prepare", guarded)
    monkeypatch.setattr(ev, "decode", record)
    monkeypatch.setattr(ev, "grid_search", search)
    report = ev.run(data)
    assert events == [ev.VAL, ("decode", 1, False), ("decode", 1, True),
                      ("decode", 10, False), ("sweep", 8), ("sweep", 10),
                      ev.TEST, ("decode", 1, False), ("decode", 10, False),
                      ("decode", 10, False)]  # Eight fixed probes
    assert report["test_previously_seen"] and report["evaluation_complete"]
    assert report["test"] == report[ev.TEST]["beam10_weighted"]
    assert [p["prompt"] for p in report["probes"]] == ev.PROMPTS
    assert report["probe_exact_count"] == sum(p["exact_match"] for p in report["probes"])
    for split in (ev.TEST, "test_rdkit"):
        scores = report[split]
        assert set(scores) == {"greedy", "beam8_raw", "beam10_raw", "beam8_weighted", "beam10_weighted"}
        assert scores["beam8_raw"] == scores["beam10_raw"]
        for row in scores.values():
            assert row["excluded"] == int(split == "test_rdkit")
            assert {"exact_match", "morgan_fts", "maccs_fts", "rdk_fts", "bleu2", "bleu4",
                    "levenshtein", "fcd", "validity", "novelty", "uniqueness"} <= row.keys()
    assert ev.load_locked(data)[2] == report["val_512"]["weights"]["beam10"]
    sealed = h.report.read_bytes()
    with pytest.raises(FileExistsError):
        ev.run(data)
    assert h.report.read_bytes() == sealed
    val = json.loads(lock.read_text())
    val["weights"]["beam10"]["lm"] = 999
    ev.vae.write_json(lock, val)
    with pytest.raises(ValueError, match="changed validation lock"):
        ev.load_locked(data)
    with pytest.raises(ValueError, match="winner changed"):
        ev.checked_weights(h, dict(report, val_512=val, weights_sha256=ev.vae.digest(lock)))
    (h.save / "best.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        ev.load_locked(data)
