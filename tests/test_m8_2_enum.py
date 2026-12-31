"""Offline checks of enumeration, source mappings, and the M8-2 cache firewall."""
from pathlib import Path

import pytest
import selfies as sf

from t2s.data.smiles_aug import enumerate_selfies
from t2s.data.tokenizer import MoleculeTokenizer
from t2s.utils.chemistry import canonicalize_smiles


@pytest.fixture
def enum(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import prepare_m8_2_enum
    return prepare_m8_2_enum


@pytest.fixture
def tok():
    return MoleculeTokenizer().fit(["[C][O][Cl][Br][F][=O][=C][Branch1][=Branch1][Ring1][C@H1][C@@H1]"])


@pytest.mark.parametrize("s", ["CCO", "CC[C@H](O)C(=O)O", "ClCCBr", "C[C@@H](O)F"])
def test_enumeration_isomeric_identity_and_per_molecule_seed(s, tok):
    before = dict(tok.token_to_id)
    views = enumerate_selfies(s, tok, k=12)
    enumerate_selfies("CC(=O)Cl", tok, k=3, seed=17)  # advance RDKit's global RNG
    assert views == enumerate_selfies(s, before, k=12)
    assert 1 < len(views) <= 12 and len(set(map(tuple, views))) == len(views)
    assert tok.encode(sf.encoder(s)) not in views
    for ids in views:
        assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id and tok.unk_id not in ids
        assert canonicalize_smiles(sf.decoder(tok.decode(ids))) == s
    assert tok.token_to_id == before


def test_canonical_fallback_no_oov_or_silent_truncation(tok):
    assert enumerate_selfies("CC", tok) == [tok.encode("[C][C]")]
    assert enumerate_selfies("CC", tok, max_len=3) == []
    assert enumerate_selfies("CCO", MoleculeTokenizer().fit(["[C]"])) == []
    assert enumerate_selfies("CCO", tok, max_len=5) == [tok.encode("[O][C][C]")]
    assert enumerate_selfies("not-a-molecule", tok) == []
    with pytest.raises(ValueError):
        enumerate_selfies("CCO", tok, k=0)


def test_preserve_source_indices_and_pack_verified_views(tmp_path, enum, tok):
    source = [dict(selfies=s) for s in [None, "[C]"*255, "[C][C]", "[C]"*383, "[C][C][O]", "[C]"*382]]
    assert enum.eligible(source, tok, 256) == [2, 4]
    assert enum.eligible(source, tok, 384) == [1, 2, 4, 5]
    rows = enum.encode(source, [2, 4], tok, "train_no_leak")
    assert [r["source_idx"] for r in rows] == [2, 4]
    canonical = [list(r["ids"]) for r in rows]
    views = [enumerate_selfies(s, tok, k=3) for s in ("CC", "CCO")]
    path = tmp_path/"tiny.npz"
    info = enum.pack(path, rows, views, 3)
    enum.unpack(path, rows, info)
    assert rows[0]["aug"] == [] and rows[1]["aug"] == views[1]
    assert [r["ids"] for r in rows] == canonical
    with path.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        enum.unpack(path, rows, info)


def test_both_training_pools_are_audited_before_length_filter(enum):
    denied = {n: {n} for n in ("val", "test_rdkit", "pcdes", "retention")}
    rows = {n: [dict(inchikey=n)] for n in ("train_no_leak", "external")}
    assert all(not any(v.values()) for v in enum.audit(rows, denied).values())
    for name in rows:
        for split in denied:
            bad = {**rows, name: rows[name] + [dict(inchikey=split, selfies="[C]"*400)]}
            with pytest.raises(ValueError, match="overlap"):
                enum.audit(bad, denied)
    with pytest.raises(ValueError, match="Incomplete"):
        enum.audit(rows, dict(denied, pcdes=set()))
