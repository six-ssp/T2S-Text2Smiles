"""Offline tests for the sealed PCDes protocol, including M1 metadata recovery."""
import hashlib
import json
from multiprocessing.pool import ThreadPool
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def pc(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_pcdes_zeroshot
    return eval_pcdes_zeroshot


def test_official_order_blank_lines_and_truncation(pc, tmp_path):
    assert (pc.START, pc.STOP) == (12000, 15000)
    smiles, text = tmp_path / pc.SMILES, tmp_path / pc.TEXT
    smiles.write_text("N\n" * 12000 + "CC\n\n" + "C\n" * 2998 + "O\n")
    text.write_text("excluded\n" * 12000 + "first\nsecond\n" + "test\n" * 2998 + "excluded\n")
    pairs = pc.test_pairs(tmp_path)
    assert len(pairs) == 3000 and pairs[:2] == [(12000, "CC", "first"), (12001, "", "second")]
    assert pairs[-1] == (14999, "C", "test")
    text.write_text("a\n" * 14999)
    with pytest.raises(ValueError, match="Missing official"):
        pc.test_pairs(tmp_path)


def test_fetch_content_lock_and_offline_reuse(pc, tmp_path, monkeypatch):
    import requests

    raw = b"CCO\n" * 15000
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(content=raw, raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(ValueError, match="Truncated"):
        pc.fetch(tmp_path)
    assert not (tmp_path / "sources.json").exists()
    monkeypatch.setattr(pc, "SOURCE_BYTES", {pc.TEXT: len(raw), pc.SMILES: len(raw)})
    with pytest.raises(ValueError, match="Unexpected source SHA-256"):
        pc.fetch(tmp_path)
    monkeypatch.setattr(pc, "SOURCE_SHA256", dict.fromkeys(pc.SOURCE_BYTES, hashlib.sha256(raw).hexdigest()))
    sources = pc.fetch(tmp_path)
    assert sources == pc.fetch(tmp_path)
    assert len(calls) == 4 and all(f"/{pc.REVISION}/Ret/" in url for url in calls)
    assert sources[pc.SMILES]["sha256"] == hashlib.sha256(raw).hexdigest()
    (tmp_path / pc.TEXT).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Changed source"):
        pc.fetch(tmp_path)
    with pytest.raises(ValueError, match="protocol"):
        pc.freeze(tmp_path / "sources.json", {})


def test_key_disjointness_eligibility_and_stage1_slice(pc):
    tok = pc.vae.tiny_data()[0]

    def key(s):
        return pc.m1.convert(s)["inchikey"]

    keys = {pc.vae.TRAIN: {key("CCO")}, pc.CLEAN: {key("CCN")}, "val.jsonl": {key("CCF")}}
    examples = ["OCC", "NCC", "FCC", "CCCC", "CCC", "CC", "CO", "OC", "CBr", "C" * 31, "?", "N"]
    pairs = [(i, s, "prompt" if s != "N" else "") for i, s in enumerate(examples)]
    rows, audit = pc.select_rows(pairs, tok, 32, keys, {key("CCCC")})
    assert [r["index"] for r in rows] == [3, 4, 5, 6]
    assert [r["seen_m1"] for r in rows] == [True, False, False, False]
    assert audit["stage1_overlap"] == 1 and audit["all_disjoint"] == 3
    assert audit["drops"] == dict(overlap=3, duplicate_key=1, overflow=1, invalid=1, oov=1, empty_text=1)
    assert audit["matching_rows"] == dict.fromkeys(keys, 1)
    assert audit["overlap"] == dict.fromkeys(keys, 0)
    assert audit["strict_overlap"] == dict(audit["overlap"], stage1=0)
    with pytest.raises(ValueError, match="No eligible"):
        pc.select_rows(pairs[:3], tok, 32, keys, set())


@pytest.mark.parametrize("size,expected", [(1500, 1500), (1501, 1000)])
def test_cap_is_after_filtering_and_preserves_order(pc, monkeypatch, size, expected):
    monkeypatch.setattr(pc.m1, "convert", lambda s: dict(inchikey=s, selfies="[C]"))
    pairs = [(i, str(i), "text") for i in range(size+1)]
    rows, audit = pc.select_rows(pairs, pc.vae.tiny_data()[0], 32, {"train": {"0"}}, {"1"})
    assert [r["index"] for r in rows] == list(range(1, expected+1))
    assert audit["eligible"] == size and audit["capped"] == size - expected
    assert audit["all_disjoint"] == expected-1


def test_stage1_replay_verifies_original_bytes(pc, tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "get_context", lambda _: SimpleNamespace(Pool=ThreadPool))
    pub, zinc = tmp_path / "pubchemstm.csv", tmp_path / "zinc.csv"
    pub.write_text("SMILES\nCC\nCCC\n")
    zinc.write_text("SMILES\nCC\nCCCC\n")

    def meta(path, **counts):
        return dict(sha256=pc.vae.digest(path), selected=1, counts=dict(
            input=2, eligible_short=1, eligible_long=0, **counts))

    rng = random.Random(42)
    rows = [rng.sample([pc.m1.convert(s)], 1)[0] for s in ("CCC", "CCCC")]
    rng.shuffle(rows)
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    union = dict(seed=42, sha256=hashlib.sha256(raw).hexdigest(),
                 sources=dict(pubchemstm=meta(pub, excluded_chebi=1), zinc=meta(zinc, excluded_chebi=1)))
    path = tmp_path / "replayed.jsonl"
    excluded = {pc.m1.convert("CC")["inchikey"]}
    pc.replay_union(tmp_path, path, union, excluded, 1)
    assert path.read_bytes() == raw
    with pytest.raises(ValueError, match="training bytes"):
        pc.replay_union(tmp_path, path, dict(union, sha256="stale"), excluded, 1)
    assert path.read_bytes() == raw


def test_pcdes_requires_sealed_chebi_and_excludes_concurrent_eval(pc, tmp_path, monkeypatch):
    import eval_hybrid_v2
    from train_hybrid_v2 import RUN

    guard = tmp_path / "runs" / RUN / "pcdes_zeroshot.lock"
    guard.parent.mkdir(parents=True)
    guard.touch()
    with pytest.raises(FileExistsError):
        pc.run(tmp_path, smoke=True)
    guard.unlink()

    def unsealed(data):
        raise ValueError("missing ChEBI seal")

    monkeypatch.setattr(eval_hybrid_v2, "load_locked", unsealed)
    monkeypatch.setattr(pc, "select_rows", lambda *args: pytest.fail("PCDes opened before lock check"))
    with pytest.raises(ValueError, match="missing ChEBI seal"):
        pc.run(tmp_path, smoke=True)
    assert not guard.exists() and not (tmp_path / "data/pcdes").exists()


def test_pcdes_end_to_end_sealed_smoke(pc):
    result = subprocess.run([sys.executable, pc.__file__, "--smoke-test"], check=True,
                            stdout=subprocess.PIPE, text=True)
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    final = next(event for event in events if "pcdes_sha256" in event)
    for key, count in (("paired_disjoint", 4), ("all_disjoint", 3)):
        assert final[key]["count"] == count
        scores = final[key]["generation"]
        assert set(scores) == {"m4b", "greedy", "beam10_raw", "beam10_weighted"}
        assert all(x["count"] == count for x in scores.values())
        for version in ("v1", "v2"):
            recalls = final[key]["retrieval"][version]
            assert recalls["count"] == count
            for direction in ("t2m", "m2t"):
                values = [recalls[f"{direction}_r@{k}"] for k in (1, 5, 10)]
                assert 0 <= values[0] <= values[1] <= values[2] <= 1
