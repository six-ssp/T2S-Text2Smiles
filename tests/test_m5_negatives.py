"""Check exact training-neighbour retrieval, mutant validity, and cache identity."""
from pathlib import Path
import tempfile

import pytest
from rdkit import Chem, DataStructs
import selfies as sf
import torch

from t2s.data.tokenizer import MoleculeTokenizer


@pytest.fixture
def negatives(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m5_negatives
    return m5_negatives


def test_exact_tanimoto_masks_duplicate_keys_and_breaks_ties(negatives):
    molecules = list(map(Chem.MolFromSmiles, ["CCO", "OCC", "CCCO", "CCCO", "CN", "c1ccccc1"]))
    keys = list(map(Chem.MolToInchiKey, molecules))
    fps = list(map(negatives.MORGAN.GetFingerprint, molecules))
    bits = torch.tensor([list(fp) for fp in fps], dtype=torch.uint8)
    idx, sims = negatives.nearest(bits, keys, "cpu", chunk=2)
    assert idx[0] == idx[1] == 2
    for i, fp in enumerate(fps):
        scores = [s if keys[i] != k else -1. for k, s in
                  zip(keys, DataStructs.BulkTanimotoSimilarity(fp, fps))]
        assert sims[i].item() == pytest.approx(max(scores))
        assert idx[i] == scores.index(max(scores))
    with pytest.raises(ValueError, match="distinct keys"):
        negatives.nearest(bits[:2], keys[:2], "cpu")


def test_stereo_mutant_respects_excluded_keys(negatives):
    a, b = "C[C@H](F)Cl", "C[C@@H](F)Cl"
    tok = MoleculeTokenizer().fit([sf.encoder(a), sf.encoder(b), "[O][N]"])
    mol = Chem.MolFromSmiles(a)
    other = Chem.MolToInchiKey(Chem.MolFromSmiles(b))
    args = sf.encoder(a), mol, negatives.MORGAN.GetFingerprint(mol), tok, 32
    own = Chem.MolToInchiKey(mol)
    flip = negatives.mutant(*args, {own}, 42)
    assert flip["inchikey"] == other and flip["edits"] == 1
    alt = negatives.mutant(*args, {own, other}, 42)
    assert alt["inchikey"] not in {own, other}
    assert alt == negatives.mutant(*args, {own, other}, 42)


def test_saturated_termini_have_internal_edits(negatives):
    # All charged/explicit sites: a prefix or suffix need not survive decoding.
    smiles = "[O-][Mg+2][O-]"
    text = sf.encoder(smiles)
    tok = MoleculeTokenizer().fit([text, "[C][N][O]"])
    mol = Chem.MolFromSmiles(smiles)
    own = Chem.MolToInchiKey(mol)
    row = negatives.mutant(text, mol, negatives.MORGAN.GetFingerprint(mol), tok, 32, {own}, 42)
    assert row["inchikey"] != own and row["edits"] == 1


def test_hard_pair_cache_roundtrip(negatives):
    from nltk.metrics.distance import edit_distance
    from stage2_data import ChemicalData, read_pt, vae

    with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
        cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
        data = ChemicalData(Path(tmp), cfg, True)
        bundle = data.prepare()
        z, stats = bundle["train"], bundle["stats"]
        hard, summary = negatives.prepare(data, z, stats)
        assert hard.dtype == torch.float16 and hard.shape == (8, 2, 4, 16)
        assert not any(summary["overlap"].values())
        cached = read_pt(data.folder / negatives.CACHE)
        assert torch.equal(hard[:, 0], z[cached["nearest"]])
        for source, mutant in zip(data.train, cached["mutants"], strict=True):
            assert negatives.selfies_to_canonical_smiles(mutant["selfies"]) == mutant["smiles"]
            assert negatives.selfies_to_canonical_smiles(mutant["edited"]) == mutant["smiles"]
            assert data.tok.unk_id not in data.tok.encode(mutant["selfies"])
            distance = edit_distance(data.tok.tokenize(source["selfies"]), data.tok.tokenize(mutant["edited"]))
            assert distance == mutant["edits"] in (1, 2)
        assert torch.equal(negatives.prepare(data, z, stats)[0], hard)
        with pytest.raises(ValueError, match="Stale or corrupt"):
            negatives.prepare(data, z.flip(0), stats)
