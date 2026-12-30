"""Candidate-only v1 descriptors and paired-control input invariants (offline)."""
import pytest
from rdkit import Chem
import torch

from t2s.models.verifier import SCIBERT, TinyTokenizer, build_verifier, collate_pairs, encode_prompt
from t2s.utils.symbolic import (
    MASK_ID, STEREO_FIELDS, TAG_NAMES, TOKEN_NAMES, encode_smiles_ascii,
    encode_symbolic_tokens, s, serialize,
)


def test_traversal_invariance_and_cache_isolation():
    smi = "F/C(Cl)=C(/C)C[C@H](O)Br"
    mol = Chem.MolFromSmiles(smi)
    expected = s(smi)
    assert expected["sites"] and expected["bonds"]
    for i in range(mol.GetNumAtoms()):
        traversal = Chem.MolToSmiles(mol, canonical=False, rootedAtAtom=i)
        assert s(traversal) == expected
    modified = s(smi)
    modified["sites"].clear()
    modified["bonds"].clear()
    modified["elements"]["H"] = -1
    assert s(smi) == expected


def test_fatty_acids_and_exact_v1_serialization():
    rows = [s("C" * n + "(=O)O") for n in (16, 17, 18)]
    assert [r["chain"] for r in rows] == [16, 17, 18]
    assert [r["formula"] for r in rows] == ["C16H32O2", "C17H34O2", "C18H36O2"]
    assert len({tuple(encode_symbolic_tokens(r)) for r in rows}) == 3
    assert serialize(rows[-1]) == (
        "v1 formula=C18H36O2 heavy=20 elements=H:36,C:18,O:2 chain=18 rings=0 "
        "aromR=0 aromA=0 charge=0 fragments=1 tetra=0 R=0 S=0 U=0 E=0 Z=0 EU=0 "
        "sites=- bonds=- tags=10000000000"
    )


@pytest.mark.parametrize("smi,n", [
    ("C1CCCCC1", 0), ("O", 0), ("COC", 1), ("CC(C)(C)C", 3),
    ("C#CC=CC(=O)O", 5), ("CCOCCCC.C", 4),
    ("CCc1ccccc1CCC", 3), ("CC1CCCCC1C", 1), ("CCC(CC)CCCC", 7),
])
def test_carbon_forest(smi, n):
    assert s(smi)["chain"] == n


def test_aromatic_perimeter_and_fusion():
    naphthalene = s("C1=CC=C2C=CC=CC2=C1")
    assert naphthalene == s("c1ccc2ccccc2c1")
    assert [naphthalene[k] for k in ("rings", "aromR", "aromA")] == [2, 2, 10]
    partial = s("c1ccc2c(c1)CCCC2")
    assert [partial[k] for k in ("rings", "aromR", "aromA")] == [2, 1, 6]


def test_double_bond_cip_and_potential_stereo():
    for smi, label, field in [("C/C=C/C", "E", "E"), (r"C/C=C\C", "Z", "Z"),
                              ("CC=CC", "?", "EU")]:
        row = s(smi)
        assert row["bonds"] == [(1, label)]
        assert row["E"] + row["Z"] + row["EU"] == row[field] == 1
    assert "bonds=1:E,3:E" in serialize(s("C/C=C/C=C/C"))
    assert not s("CC=C")["bonds"]


def test_tetra_inversion_unassigned_and_pseudoasymmetry():
    left, right, unknown = map(s, ("N[C@@H](CO)C(=O)O", "N[C@H](CO)C(=O)O", "NC(CO)C(=O)O"))
    assert left["sites"] == [(1, "S")]
    assert right["sites"] == [(1, "R")]
    assert unknown["sites"] == [(1, "?")]
    assert left["S"] == right["R"] == unknown["U"] == 1
    assert left["formula"] == right["formula"] == unknown["formula"]
    assert left["chain"] == right["chain"] == unknown["chain"]
    row = s("C1C[C@H](C)[C@H](C)[C@H](C)C1")
    assert sorted(label for _, label in row["sites"]) == ["R", "S", "s"]
    assert row["tetra"] == 3 and row["S"] == 2 and row["R"] == 1


def test_salts_isotopes_charges_and_hydrogens():
    row = s("[13CH3][C@H](F)[2H].[Na+].[Cl-]")
    assert row["formula"] == "C[13C]H4DClFNa"
    assert list(row["elements"].items()) == [("H", 5), ("C", 2), ("F", 1), ("Na", 1), ("Cl", 1)]
    assert row["heavy"] == 5 and row["charge"] == 0 and row["fragments"] == 3
    assert s("CC(=O)[O-]")["charge"] == -1
    assert s("[NH4+]")["charge"] == 1
    assert s("[2H][2H]")["heavy"] == 0


def test_smarts_order_and_nonexclusive_bits():
    examples = ["CC(=O)O", "CC(=O)[O-]", "COC(C)=O", "CC(=O)N", "CN", "CO",
                "Oc1ccccc1", "CC#N", "CCl", "C=C", "O=C1CCN1"]
    assert len(examples) == len(TAG_NAMES) == 11
    for i, smi in enumerate(examples):
        bits = s(smi)["tags"]
        assert [j for j, bit in enumerate(bits) if bit == "1"] == ([3, 10] if i == 10 else [i])


@pytest.mark.parametrize("bad", [None, 0, "", "   ", "C1CC", "C C", "C name", "C\x00", "C☃", "C(C)(C)(C)(C)C"])
def test_invalid_candidate_rejected(bad):
    with pytest.raises(ValueError):
        s(bad)


def test_token_namespaces_case_signed_integer_and_length_preserving_masks():
    smi = r"CNc1ccc(Cl)cc1/C=C\C[C@H](O)N"
    ascii_ids = encode_smiles_ascii(smi)
    assert "".join(TOKEN_NAMES[i] for i in ascii_ids) == smi
    assert len(set(encode_smiles_ascii("CcNn"))) == 4
    for bad in ("", "C C", "C→O"):
        with pytest.raises(ValueError):
            encode_smiles_ascii(bad)
    row = s(smi)
    ids = encode_symbolic_tokens(row)
    names = [TOKEN_NAMES[i] for i in ids]
    assert MASK_ID not in ids
    assert names[1] == "formula"
    assert names[2:names.index("end")] == list(row["formula"])
    assert len({i for i in ids if TOKEN_NAMES[i] == "C"}) == 2  # formula and element
    assert names[-11:] == [f"{name} {bit}" for name, bit in zip(TAG_NAMES, row["tags"])]
    for n in (-513, -512, 512, 513):
        custom = encode_symbolic_tokens(dict(row, charge=n))
        charge = [TOKEN_NAMES[i] for i in custom]
        assert charge[charge.index("charge")+1:charge.index("fragments")] == (
            [str(n)] if abs(n) <= 512 else [*f"{n:+d}", "end"]
        )
    masks = [("formula", "elements", "chain"), STEREO_FIELDS, ("tags",)]
    changed = []
    for mask in masks:
        masked = encode_symbolic_tokens(row, mask)
        assert len(masked) == len(ids)
        changed.append({j for j, i in enumerate(masked) if i == MASK_ID})
        assert changed[-1]
        assert all(i == MASK_ID or i == ref for i, ref in zip(masked, ids))
    assert sum(map(len, changed)) == len(set.union(*changed))
    assert len(changed[-1]) == 12
    with pytest.raises(ValueError):
        encode_symbolic_tokens(row, {"invalid_field"})


@torch.no_grad()
def test_gold_label_permutation_invariance_both_arms():
    """Exact logit equality with gold metadata present, permuted or removed."""
    tok = TinyTokenizer()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = build_verifier(dict(text_model_name=SCIBERT, tiny=dict(width=16, heads=2, layers=2),
                                    freeze_layers=1, dropout=.1, seed=42), tok).eval()
    prompt = encode_prompt(tok, "a four-carbon alkene")
    bank = ["C/C=C/C", r"C/C=C\C", "CC=CC"]

    def logits(arm, metadata):
        pairs = [(prompt, encode_smiles_ascii(smi), encode_symbolic_tokens({**s(smi), **meta}))
                 for smi, meta in zip(bank, metadata)]
        return model(**collate_pairs(pairs, tok, arm, "cpu"))

    labels = [{"gold": v} for v in (1, 0, 0)]
    for arm in ("smiles_only", "neuro_symbolic"):
        reference = logits(arm, labels)
        assert reference.unique().numel() > 1
        assert torch.equal(reference, logits(arm, labels[::-1]))
        assert torch.equal(reference, logits(arm, [{}] * len(bank)))
