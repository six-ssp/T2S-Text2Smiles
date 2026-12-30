"""Offline M7-2 list construction and rejection tests, without model downloads."""
import json
from collections import Counter
from pathlib import Path

import pytest
import torch


@pytest.fixture
def g(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m7_groups
    return m7_groups


def molecule(g, smiles, text):
    smi, key, _ = g.base.identity(smiles)
    return dict(smiles=smi, inchikey=key, description=text, cid=key, origin="synthetic")


def test_oof_admission_excludes_ambiguous_and_oversize_answers(g, monkeypatch):
    rows = [molecule(g, smi, f"Example {i}") for i, smi in enumerate(
        ("CCO", "CCC", "CCF", "CCS", "CCCl", "CCBr", "CCN"))]
    rows[5]["description"] = "a"*222 + " one"
    rows[6]["description"] = "a"*222 + " two"
    ext = [molecule(g, "OCC", "other name"), molecule(g, "CCOC", "Ｅxample   1")]
    original = g.tokens
    monkeypatch.setattr(g, "tokens", lambda smi: ([1]*500, [1]*60, 0) if smi == "CCF" else original(smi))
    assert g.eligible_oof(None, rows, ext, g.TinyTokenizer()) == [3, 4]


def test_v2_top_four_eligible_wrong_beams_and_uncued_stereo_hygiene(g):
    row = molecule(g, "C[C@H](O)Cl", "an alcohol")
    pool = g.base.Neighbors(g.base._features((s,)) for s in
                            ("CCO", "CCN", "CCF", "CCC", "CC=O", "CCS", "CCBr", "CCCl"))
    beams = [row["smiles"], "CO", "C[C@@H](O)Cl", "CCO", "OCC", "CCN", "CCC", "CCF", "CC=O", ""]
    jobs = [g._job(row, g.TinyTokenizer(), "chebi", beams)]
    deny = {g.base.identity("CO")[1]}
    group, stats = next(g._lists(jobs, 1, pool, deny, set(pool.keys)))
    audit = group["audit"]
    assert group["source"] == "deep_oof" and audit["natural_hit"]
    assert audit["keys"][1:5] == [g.base.identity(s)[1] for s in ("CCO", "CCN", "CCC", "CCF")]
    assert stats["beam:blocked"] == stats["beam:uncued"] == 1
    assert audit["families"].count("beam") == 4
    assert group["symbol_ids"][0] == g.tokens(row["smiles"])[1]
    assert len(group["symbol_ids"][0]) < len(g.base.tokens(row["smiles"])[1])
    assert len(set(audit["keys"])) == 8 and not deny.intersection(audit["keys"])
    assert any(f in g.base.REAL for f in audit["families"])


def tiny_archive(g, root, monkeypatch):
    monkeypatch.setattr(g, "REQUESTED", dict(deep_oof=2, chebi=1, external=1))
    train = [molecule(g, smi, "train " + smi) for smi in
             ("CCO", "CCN", "CCF", "CCC", "CC=O", "CCS", "CCBr", "CCCl", "CCOC", "COC")]
    ext = [molecule(g, "CCCCCO", "primary alcohol")]
    folds = [g.fold_of(r["inchikey"]) for r in train]
    idx = [folds.index(f) for f in "AB"]
    paired = {r["inchikey"] for r in train + ext}
    deny = {g.base.identity("CO")[1]}
    monkeypatch.setattr(g, "training_inputs", lambda root: (
        train, train, ext, deny, paired, dict(deny_counts={"union": 1}, sha256={"deny_keys.json": "-"})))
    monkeypatch.setattr(g, "snapshot", lambda root, model: {"model": model})
    monkeypatch.setattr(g, "load_tokenizer", lambda model: g.TinyTokenizer())
    beams = [[r["smiles"] for r in train]] * 2
    logp = -torch.arange(10).expand(2, -1).float()
    teachers = {}
    for held in "AB":
        seen = [i for i, fold in enumerate(folds) if fold != held]
        source = dict(held_out_fold=held, update_rows=len(seen), indices_sha256=g.digest_json(seen),
                      corpus_sha256=g.CORPUS_SHA, train_sha256=g.LOCK[g.TRAIN], broad_sha256=g.BROAD,
                      scope=g.SCOPE, prior="always None")
        teachers[held] = dict(held=held, overlap=0, epoch=15, width=10, alpha=.6, count=1,
                              indices_sha256=g.digest_json([folds.index(held)]), source=source)
    bank = dict(cids=[train[i]["cid"] for i in idx], folds=list("AB"), indices=idx, groups=beams,
                identity=dict(scope=g.SCOPE, teachers=teachers, alpha=.6, width=10),
                raw_logp=logp, logp=logp, lengths=torch.ones_like(logp),
                valid=torch.ones_like(logp).bool(), scorable=torch.ones_like(logp).bool())
    path = root/g.RUN/"deep_oof_beams.pt"
    path.parent.mkdir(parents=True)

    def seal():
        torch.save(bank, path)
        g.vae.write_json(path.with_name("deep_oof_seal.json"), dict(
            bank_sha256=g.vae.digest(path), natural_hits=2, teachers=teachers, scope=g.SCOPE,
            width=10, fold_counts=Counter(folds), count=2))

    seal()
    return train, bank, path, seal


def test_sealed_identity_and_lm_order_are_checked_before_mining(g, tmp_path, monkeypatch):
    train, bank, path, seal = tiny_archive(g, tmp_path, monkeypatch)
    path.write_bytes(b"not even a checkpoint")
    with pytest.raises(ValueError, match="Unverified"):
        g.sealed_bank(tmp_path, train)
    bank["folds"].reverse()
    seal()
    with pytest.raises(ValueError, match="identity"):
        g.sealed_bank(tmp_path, train)
    bank["folds"].reverse()
    bank["raw_logp"] = bank["logp"] = bank["logp"].flip(-1)
    seal()
    with pytest.raises(ValueError, match="ordering"):
        g.sealed_bank(tmp_path, train)


@pytest.mark.parametrize("change", ["wrong_complement", "wrong_held_rows", "broad", "epoch"])
def test_resealed_bank_cannot_substitute_a_teacher(g, tmp_path, monkeypatch, change):
    train, bank, _, seal = tiny_archive(g, tmp_path, monkeypatch)
    a, b = (bank["identity"]["teachers"][k] for k in "AB")
    if change == "wrong_complement":
        a["source"]["indices_sha256"] = b["source"]["indices_sha256"]
    elif change == "wrong_held_rows":
        b["indices_sha256"] = a["indices_sha256"]
    elif change == "broad":
        b["source"]["broad_sha256"] = "unverified"
    else:
        a["epoch"] = 14
    seal()  # Even a matching file digest cannot bypass semantic checks.
    with pytest.raises(ValueError, match="teacher"):
        g.sealed_bank(tmp_path, train)


def test_builder_audits_every_group_and_refuses_stale_replay(g, tmp_path, monkeypatch):
    import train_verifier_v2 as verifier

    tiny_archive(g, tmp_path, monkeypatch)
    result = g.build(tmp_path, 1)
    assert result["pairs"] == 32 and result["counts"] == g.REQUESTED
    assert result["distinct_prompt_ids"] == result["distinct_prompts"] == 4
    assert not any(result["overlap"].values())
    assert result["accepted_beams_per_oof_prompt"] == {"4": 2}
    assert result["deep_oof_natural_hits"] == 2 and result["deep_oof_injected"] == 0
    path = tmp_path/"data/m7/verifier_groups.jsonl"
    assert g.vae.digest(path) == result["sha256"]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(len(r["smiles_ids"]) == len(r["symbol_ids"]) == len(set(r["audit"]["keys"])) == 8
               for r in rows)
    monkeypatch.setattr(verifier, "COUNTS", g.REQUESTED)
    monkeypatch.setattr(verifier, "snapshot", g.snapshot)
    paired, provenance = verifier.groups(tmp_path)
    assert len(paired) == 4 and provenance["sha256"] == result["sha256"]
    assert all("audit" not in group for group in paired)
    assert g.build(tmp_path, 1) == result
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Stale"):
        g.build(tmp_path, 1)


def test_no_substitution_for_failed_deep_oof_rows(g, tmp_path):
    row = molecule(g, "CCO", "a primary alcohol")
    jobs = [g._job(row, g.TinyTokenizer(), "chebi", ["CCO"])]
    with pytest.raises(ValueError, match="Cannot replace"):
        g._write(tmp_path/"toy", jobs, [(None, {"gold:overflow": 1})], set(), set(), {"deep_oof": 1})
