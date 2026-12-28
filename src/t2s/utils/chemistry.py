"""RDKit & SELFIES chemistry utilities for canonicalization, leakage checks, and evaluation."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys
    from rdkit.Chem.inchi import MolToInchiKey

    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except ImportError:  # pragma: no cover - allows zero-dep local smoke tests
    HAS_RDKIT = False

try:
    import selfies as sf

    HAS_SELFIES = True
except ImportError:  # pragma: no cover
    HAS_SELFIES = False


def _require_rdkit() -> None:
    if not HAS_RDKIT:
        raise ImportError("RDKit is required for this chemistry operation. Install with `pip install rdkit`.")


def canonicalize_smiles(smiles: str, isomeric: bool = True) -> Optional[str]:
    """Return canonical SMILES if chemically valid, else None."""
    _require_rdkit()
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def randomize_smiles(smiles: str, isomeric: bool = True) -> Optional[str]:
    """Generate a valid randomized (non-canonical) SMILES enumeration of the same molecule."""
    _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=False, doRandom=True, isomericSmiles=isomeric)


def smiles_to_inchikey(smiles: str) -> Optional[str]:
    """Compute InChIKey for strict train/val/test deduplication and leakage checks."""
    _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MolToInchiKey(mol)


def smiles_to_selfies(smiles: str) -> Optional[str]:
    """Convert SMILES to SELFIES string (canonicalizes first if RDKit is available)."""
    if not HAS_SELFIES:
        raise ImportError("`selfies` package is required. Install with `pip install selfies`.")
    if HAS_RDKIT:
        smiles = canonicalize_smiles(smiles) or ""
    if not smiles:
        return None
    try:
        return sf.encoder(smiles)
    except Exception:
        return None


def selfies_to_canonical_smiles(selfies_str: str, isomeric: bool = True) -> Optional[str]:
    """Decode SELFIES to canonical SMILES."""
    if not HAS_SELFIES:
        raise ImportError("`selfies` package is required. Install with `pip install selfies`.")
    if not selfies_str:
        return None
    try:
        raw_smiles = sf.decoder(selfies_str)
    except Exception:
        return None
    if HAS_RDKIT:
        return canonicalize_smiles(raw_smiles, isomeric=isomeric)
    return raw_smiles


def check_inchikey_leakage(train_smiles: Iterable[str], eval_smiles: Iterable[str]) -> Set[str]:
    """Return overlapping InChIKeys between train and eval sets (empty set = clean split)."""
    _require_rdkit()
    train_keys = {k for s in train_smiles if (k := smiles_to_inchikey(s)) is not None}
    eval_keys = {k for s in eval_smiles if (k := smiles_to_inchikey(s)) is not None}
    return train_keys.intersection(eval_keys)


def evaluate_smiles_predictions(
    preds: Sequence[str],
    refs: Sequence[str],
    train_smiles: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    """Compute standard text-to-SMILES generation metrics via RDKit."""
    _require_rdkit()
    if len(preds) != len(refs):
        raise ValueError(f"Length mismatch: {len(preds)} predictions vs {len(refs)} references")
    n = len(preds)
    if n == 0:
        return {}

    train_set: Set[str] = set()
    if train_smiles is not None:
        train_set = {c for s in train_smiles if (c := canonicalize_smiles(s)) is not None}

    valid_canon: List[str] = []
    exact_matches = 0
    maccs_sims: List[float] = []
    rdk_sims: List[float] = []
    morgan_sims: List[float] = []

    for pred_s, ref_s in zip(preds, refs):
        pred_mol = Chem.MolFromSmiles(pred_s) if pred_s else None
        ref_mol = Chem.MolFromSmiles(ref_s) if ref_s else None
        if pred_mol is None:
            continue

        pred_c = Chem.MolToSmiles(pred_mol, canonical=True)
        valid_canon.append(pred_c)

        if ref_mol is not None:
            ref_c = Chem.MolToSmiles(ref_mol, canonical=True)
            if pred_c == ref_c:
                exact_matches += 1

            maccs_sims.append(
                DataStructs.FingerprintSimilarity(
                    MACCSkeys.GenMACCSKeys(pred_mol), MACCSkeys.GenMACCSKeys(ref_mol)
                )
            )
            rdk_sims.append(
                DataStructs.FingerprintSimilarity(Chem.RDKFingerprint(pred_mol), Chem.RDKFingerprint(ref_mol))
            )
            morgan_sims.append(
                DataStructs.TanimotoSimilarity(
                    AllChem.GetMorganFingerprintAsBitVect(pred_mol, 2, nBits=2048),
                    AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048),
                )
            )

    num_valid = len(valid_canon)
    unique_valid = set(valid_canon)
    metrics: Dict[str, float] = {
        "validity": num_valid / n,
        "uniqueness": (len(unique_valid) / num_valid) if num_valid > 0 else 0.0,
        "exact_match": exact_matches / n,
        "maccs_fts": float(sum(maccs_sims) / len(maccs_sims)) if maccs_sims else 0.0,
        "rdk_fts": float(sum(rdk_sims) / len(rdk_sims)) if rdk_sims else 0.0,
        "morgan_fts": float(sum(morgan_sims) / len(morgan_sims)) if morgan_sims else 0.0,
    }
    if train_set and num_valid > 0:
        novel = [s for s in unique_valid if s not in train_set]
        metrics["novelty"] = len(novel) / len(unique_valid)
    return metrics
