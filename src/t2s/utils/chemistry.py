"""RDKit & SELFIES chemistry utilities for canonicalization, leakage checks, and evaluation."""

from __future__ import annotations

import math
from collections import Counter
from statistics import mean
from typing import Dict, Iterable, Optional, Sequence, Set

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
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
    if not smiles or any(ch.isspace() for ch in smiles.strip()):
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or not mol.GetNumAtoms():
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


def _bleu(preds: Sequence[str], refs: Sequence[str], order: int) -> float:
    """Character corpus BLEU, clipped per pair, effective order, no smoothing."""
    pred_len = sum(map(len, preds))
    if not pred_len:
        return 0.0
    log_precisions = []
    for n in range(1, order + 1):
        matches = total = 0
        for pred, ref in zip(preds, refs):
            if len(pred) < n:
                continue
            hyp = Counter(pred[i:i + n] for i in range(len(pred) - n + 1))
            gold = Counter(ref[i:i + n] for i in range(len(ref) - n + 1))
            total += sum(hyp.values())
            matches += sum((hyp & gold).values())
        if not total:
            break
        if not matches:
            return 0.0
        log_precisions.append(math.log(matches / total))
    return math.exp(min(0.0, 1 - sum(map(len, refs)) / pred_len) + mean(log_precisions))


def _fcd(valid, references):
    if min(len(valid), len(references)) < 2:
        return None
    try:
        from fcd_torch import FCD
    except ModuleNotFoundError as exc:
        if exc.name == "fcd_torch":
            return None
        raise
    return float(FCD(device="cpu")(gen=valid, ref=references))


def evaluate_smiles_predictions(
    preds: Sequence[str],
    refs: Sequence[str],
    train_smiles: Optional[Iterable[str]] = None,
    *,
    compute_fcd: bool = True,
) -> Dict[str, Optional[float]]:
    """Score all rows for exact/string metrics; only valid predictions for FTS."""
    _require_rdkit()
    from nltk.metrics.distance import edit_distance

    if len(preds) != len(refs) or not preds:
        raise ValueError(f"Expected equal non-empty inputs: {len(preds)} predictions vs {len(refs)} references")

    valid, references = [], []
    exact = 0
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = {
        "maccs_fts": MACCSkeys.GenMACCSKeys,
        "rdk_fts": Chem.RDKFingerprint,
        "morgan_fts": morgan.GetFingerprint,
    }
    totals = dict.fromkeys(fingerprints, 0.0)
    for i, (pred, ref) in enumerate(zip(preds, refs), 1):
        gold = canonicalize_smiles(ref)
        if not gold:
            raise ValueError(f"Invalid reference SMILES at row {i}")
        references.append(gold)
        canon = canonicalize_smiles(pred)
        if not canon:
            continue
        valid.append(canon)
        exact += canon == gold
        a, b = Chem.MolFromSmiles(canon), Chem.MolFromSmiles(gold)
        for name, fp in fingerprints.items():
            totals[name] += DataStructs.TanimotoSimilarity(fp(a), fp(b))

    unique = set(valid)
    novelty = None
    if train_smiles is not None:
        train = {canonicalize_smiles(s) for s in train_smiles}
        if not train or None in train:
            raise ValueError("Novelty needs valid, non-empty training SMILES")
        novelty = len(unique - train) / len(unique) if unique else 0.0
    return {
        "validity": len(valid) / len(preds),
        "uniqueness": len(unique) / len(valid) if valid else 0.0,
        "novelty": novelty,
        "exact_match": exact / len(preds),
        "bleu2": _bleu(preds, refs, 2),
        "bleu4": _bleu(preds, refs, 4),
        "levenshtein": mean(edit_distance(p, r) for p, r in zip(preds, refs)),
        **{name: value / len(valid) if valid else 0.0 for name, value in totals.items()},
        "fcd": _fcd(valid, references) if compute_fcd else None,
    }
