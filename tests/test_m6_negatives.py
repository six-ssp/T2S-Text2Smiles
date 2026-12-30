"""Typed-edit invariants, exact train-only retrieval, deny-list and cache binding."""
from pathlib import Path
import sys

import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors
import selfies as sf
import torch

from t2s.data.tokenizer import MoleculeTokenizer


@pytest.fixture
def neg(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m6_negatives
    return m6_negatives


@pytest.mark.parametrize("delta", [-2, -1, 1, 2])
def test_chain_delta_unbranched_not_branch_or_stereo(neg, delta):
    mol = Chem.MolFromSmiles("CCCCCO")
    sites = neg.stereo_sites(mol)
    spec = next(s for s in neg.proposals(mol, sites)["chain"] if s[0] == delta)
    p, smiles, order = neg._edit(mol, "chain", spec)
    assert neg._verify(mol, sites, p, order, "chain", spec)
    assert smiles == "C" * (5 + delta) + "O"
    assert neg.longest_chain(p) == neg.longest_chain(mol) + delta
    assert neg.elements(p)[1] == neg.elements(mol)[1] + 2*delta
    for s in ("C1CCCCC1", "CC(C)C", "C[C@H](F)Cl", "CC(=O)O"):
        m = Chem.MolFromSmiles(s)
        assert not neg.proposals(m, neg.stereo_sites(m))["chain"]


@pytest.mark.parametrize("site_size", [1, 2])
def test_stereo_mapped_tetra_and_ez_no_collateral_flip(neg, site_size):
    mol = Chem.MolFromSmiles("F/C(Cl)=C(/C)C[C@H](O)Br")
    sites = neg.stereo_sites(mol)
    proposals = neg.proposals(mol, sites)["stereo"]
    assert len(proposals) == 2
    spec = next(s for s in proposals if len(s) == site_size)
    p, smiles, order = neg._edit(mol, "stereo", spec)
    assert neg._verify(mol, sites, p, order, "stereo", spec)
    changed = neg.stereo_sites(Chem.MolFromSmiles(smiles), order)
    assert [k for k in sites if sites[k] != changed[k]] == [spec]
    assert neg.connectivity(p) == neg.connectivity(mol)
    assert Chem.MolToInchiKey(mol) != Chem.MolToInchiKey(p)
    assert not neg._verify(mol, sites, p, order, "stereo", next(s for s in proposals if s != spec))
    unassigned = Chem.MolFromSmiles("CC(F)Cl")
    assert not neg.proposals(unassigned, neg.stereo_sites(unassigned))["stereo"]


@pytest.mark.parametrize("smi, family, target", [
    ("Cc1ccc(O)cc1", "position", "Cc1cccc(O)c1"),
    ("CCCl", "element", "CCBr"),
    ("c1ccccc1", "element", "c1ccncc1"),
    ("n1ccccc1", "element", "c1ccccc1"),
])
def test_position_and_element(neg, smi, family, target):
    mol = Chem.MolFromSmiles(smi)
    sites = neg.stereo_sites(mol)
    products = set()
    for spec in neg.proposals(mol, sites)[family]:
        p, smiles, order = neg._edit(mol, family, spec)
        if neg._verify(mol, sites, p, order, family, spec):
            products.add(smiles)
            assert Chem.GetFormalCharge(mol) == Chem.GetFormalCharge(p)
            assert len(Chem.GetMolFrags(mol)) == len(Chem.GetMolFrags(p))
            if family == "position":
                assert rdMolDescriptors.CalcMolFormula(mol) == rdMolDescriptors.CalcMolFormula(p)
                assert neg.connectivity(mol) != neg.connectivity(p)
    assert target in products


def test_deterministic_distinct_safe_variants_and_budget(neg):
    mol = Chem.MolFromSmiles("CCC[C@H](O)CCCl")
    tok = MoleculeTokenizer().fit(["[C][C@H1][C@@H1][O][Cl][F][Br][Branch1]"])
    result = neg.mine(mol, tok, 32, set(), 42)
    assert result == neg.mine(mol, tok, 32, set(), 42)
    rows, counts = result
    assert len({r["family"] for r in rows}) == len({r["inchikey"] for r in rows}) == len(rows) == 2
    assert sum(v for k, v in counts.items() if k.endswith(":attempts")) <= 24
    for r in rows:
        assert sf.encoder(r["smiles"]) == r["selfies"]
        assert neg.selfies_to_canonical_smiles(r["selfies"]) == r["smiles"]
        assert tok.unk_id not in tok.encode(r["selfies"])
    denied = {r["inchikey"] for r in rows}
    others, _ = neg.mine(mol, tok, 32, denied, 42)
    assert not denied & {r["inchikey"] for r in others}
    assert neg.mine(mol, tok, 3, set(), 42)[0] == []
    assert neg.mine(mol, MoleculeTokenizer(), 32, set(), 42)[0] == []
    many = Chem.MolFromSmiles("Cc1cc(O)c(Cl)cc1CCc1cc(Cl)c(O)cc1C")
    _, counts = neg.mine(many, MoleculeTokenizer(), 32, set(), 42, attempts=200)
    assert sum(v for k, v in counts.items() if k.endswith(":attempts")) == 24


def test_cip_failure_never_accepts_unchecked_variants(neg, monkeypatch):
    def exhausted(_):
        raise RuntimeError("CIP iteration budget")
    monkeypatch.setattr(neg, "stereo_sites", exhausted)
    mol = Chem.MolFromSmiles("CCCC")
    tok = MoleculeTokenizer().fit(["[C]"])
    assert neg.mine(mol, tok, 32, set(), 42) == ([], {"source_stereo_failure": 1})


def test_top8_exact_chunked_distinct_ties_and_reserved_slot(neg):
    # CCO and OCC are duplicate positives. The isomer COC must survive even
    # when several unrelated molecules have higher Morgan similarity.
    mols = list(map(Chem.MolFromSmiles, [
        "CCO", "OCC", "CCCO", "CCCCO", "CCCCCO", "CCCCCCO", "CCCCCCCO", "CCCCCCCCO",
        "NCCO", "CCN", "CCF", "COC", "CO", "CNC", "O", "c1ccccc1"]))
    desc = list(map(neg.descriptors, mols))
    keys = list(map(Chem.MolToInchiKey, mols))
    fps = list(map(neg.MORGAN.GetFingerprint, mols))
    idx, sims, profile = neg.nearest(desc, keys, "cpu", chunk=3)
    assert 11 in idx[0] and profile["isomer"] and profile["adjacent"] and profile["reserved"]
    for i, picked in enumerate(idx.tolist()):
        scores = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        assert sims[i].tolist() == pytest.approx([scores[j] for j in picked])
        ranked = sorted((j for j in range(len(mols)) if keys[i] != keys[j]),
                        key=lambda j: (-scores[j], keys[j], j))
        distinct = {}
        for j in ranked:
            distinct.setdefault(keys[j], j)
        assert picked[:7] == list(distinct.values())[:7]
        assert len({keys[j] for j in [i] + picked}) == 9
        iso = [j for j in ranked if desc[j][2] == desc[i][2] and desc[j][1] != desc[i][1]]
        adj = [j for j in ranked if desc[i][3] == desc[j][3] and sum(
            abs(desc[i][4][a]-desc[j][4][a]) for a in (6, 7, 8, 9)) in (1, 2)]
        if iso or adj:
            assert (iso or adj)[0] in picked


def test_latent_and_deny_manifest_bound(neg, tmp_path):
    from stage2_data import ChemicalData, vae

    data = ChemicalData(tmp_path, vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml"), True)
    stats = data.prepare()["stats"]
    cache, meta = neg.prepare(data, data.train, stats)
    assert meta["overlap"] == 0 and sum(meta["accepted"].values()) == len(cache["z_norm"])
    assert cache["z_norm"].dtype == torch.float16 and torch.isfinite(cache["z_norm"]).all()
    assert [v["z_idx"] for group in cache["variants"] for v in group] == list(range(meta["variants"]))
    data.blocked = {cache["variants"][0][0]["inchikey"]}
    with pytest.raises(ValueError, match="Stale"):
        neg.prepare(data, data.train, stats)


def test_cli_smoke(neg, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["m6_negatives.py", "--smoke-test"])
    neg.main()
