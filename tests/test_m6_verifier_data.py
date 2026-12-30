"""Matched-list checks using synthetic training-only structures; no pretrained files."""
from pathlib import Path
import random

import pytest


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m6_verifier_data
    return m6_verifier_data


def example(builder, smiles="CCCCC(=O)O", text="a carboxylic acid"):
    canonical, key, _ = builder.identity(smiles)
    row = dict(smiles=canonical, inchikey=key, source="chebi", description=text, cid="1")
    origin = ["CCO", "CCCO", "CCC", "CCN", "CCF", "CCCl", "CCS", "CC=O", "CCCC", "CCOC", "COC",
              "CNC", "CCCOC", "CCCCC", "CCCCOC=O", "CCC(C)C(=O)O", "CC(C)CC(=O)O"]
    pool = builder.Neighbors(builder._features((smiles,)) for smiles in origin)
    return row, pool


def test_smoke_and_sealed_bank_rejects_untrusted_pickle(builder, tmp_path):
    assert builder.smoke()["sources"] == ["fold_d", "chebi"]
    folder = tmp_path / "runs/stage6_hybrid_v3"
    folder.mkdir(parents=True)
    (folder / "fold_d_beams.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unverified"):
        builder.sealed_bank(tmp_path, [])


def test_singleton_and_hash_selection_include_ineligible_training_rows(builder):
    rows = [dict(inchikey=str(i), description=f"Compound {i}") for i in range(5)]
    extra = [dict(inchikey="9", description=" ＣＯＭＰＯＵＮＤ    1 "),
             dict(inchikey="2", description="conflicting name")]
    anchors = builder.unique_anchors({"chebi": rows}, rows+extra)
    assert anchors == builder.unique_anchors({"chebi": rows[::-1]}, rows+extra)
    assert set(r["inchikey"] for r in anchors["chebi"]) == {"0", "3", "4"}


def test_beam_order_denied_keys_equivalent_smiles_and_real_minimum(builder):
    row, pool = example(builder)
    denied = {builder.identity("CO")[1], builder.identity("CCN")[1]}
    beams = [row["smiles"], "O=C(O)CCCC", "CO", "CCN", "CCl", "ClC", "CCC", "CCF", "CCCO"]
    args = ((row, [12], beams), pool, denied, set(pool.keys) | {row["inchikey"]})
    group, stats = builder.assemble(*args)
    assert builder.assemble(*args) == (group, stats)
    audit = group["audit"]
    assert audit["natural_hit"] and group["source"] == "fold_d"
    assert audit["keys"][1:4] == [builder.identity(sm)[1] for sm in ("CCl", "CCC", "CCF")]
    assert len(set(audit["keys"])) == 8 and not denied.intersection(audit["keys"])
    assert audit["families"][1:4] == ["beam"]*3
    assert sum(x in builder.REAL for x in audit["families"]) >= 2
    assert len(group["smiles_ids"]) == len(group["symbol_ids"]) == 8
    with pytest.raises(ValueError, match="blocked"):
        builder.assemble(args[0], pool, {row["inchikey"]}, set())


def test_stereo_only_hygiene_in_beams_and_edits(builder):
    for cue in ("(2R,3S)", "L-serine", "D-sugar", "cis-", "trans-", "α-", "beta", "(E)"):
        assert builder.stereo_cue(cue)
    for no_cue in ("betadine", "translated", "abscisic acid", "a small molecule"):
        assert not builder.stereo_cue(no_cue)
    row, pool = example(builder, "C[C@H](Cl)O", "an alcohol")
    smi, key, _ = builder.identity("C[C@@H](Cl)O")
    item = (row, [1], [smi])
    plain, stats = builder.assemble(item, pool, set(), set(pool.keys))
    assert stats["beam:uncued"] == 1 and stats["skipped_uncued_edit_sites"] == 1
    assert key not in plain["audit"]["keys"]
    row["description"] = "(R)-alcohol"
    cued, _ = builder.assemble(item, pool, set(), set(pool.keys))
    assert cued["audit"]["keys"][1] == key
    assert cued["audit"]["possible_stereo_false_negatives"] == ["beam"]
    assert cued["audit"]["natural_hit"] is False


def test_train_only_ranking_composition_first_and_morgan_ties(builder):
    row, pool = example(builder)
    _, _, mol = builder.identity(row["smiles"])
    ranked = dict(pool.rank(mol, builder.edits.connectivity(mol), random.Random(42)))
    assert len(ranked["isomer"]) >= 2
    fp = builder.edits.MORGAN.GetFingerprint(mol)
    assert ranked["morgan"].tolist() == sorted(
        range(len(pool.keys)),
        key=lambda i: (-builder.DataStructs.TanimotoSimilarity(fp, pool.fps[i]), pool.keys[i]))
    group, _ = builder.assemble((row, [1], None), pool, set(), set(pool.keys))
    real = [x for x in group["audit"]["families"] if x in builder.REAL]
    assert real[:4] == ["isomer", "isomer", "morgan", "morgan"]


def test_no_molecule_truncation_positive_or_negative(builder, monkeypatch):
    row, pool = example(builder)
    original = builder.tokens
    too_long = ([1]*300, [1]*20, 0)
    monkeypatch.setattr(builder, "tokens", lambda s: too_long if s == "CCO" else original(s))
    item = (row, [1]*222, ["CCO", "CCN"])
    group, stats = builder.assemble(item, pool, set(), set(pool.keys))
    assert group["audit"]["keys"][1] == builder.identity("CCN")[1] and stats["beam:overflow"] == 1
    monkeypatch.setattr(builder, "tokens", lambda s: too_long)
    group, stats = builder.assemble(item, pool, set(), set(pool.keys))
    assert group is None and stats == {"gold:overflow": 1}
