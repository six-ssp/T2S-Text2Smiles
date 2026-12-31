"""M8 rollout rewards. Only chemistry is cached, never prompt-specific cosines."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
from typing import NamedTuple

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from .chemistry import canonicalize_smiles, selfies_to_canonical_smiles


WEIGHTS = {
    "tiered": dict(space=.20, tanimoto=.25, comp=.20, stereo=.10, exact=.25),
    "exact_only": dict(space=0., tanimoto=0., comp=0., stereo=0., exact=1.),
}
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_BOND_CODES = {Chem.BondStereo.STEREOE: "E", Chem.BondStereo.STEREOZ: "Z"}


@lru_cache(maxsize=65536)
def canonical_candidate(value: str | None, *, selfies: bool = False) -> str | None:
    """Choose the representation explicitly: bracketed SMILES are not SELFIES."""
    if not value or not value.isascii() or not value.isprintable():
        return None
    try:
        return selfies_to_canonical_smiles(value) if selfies else canonicalize_smiles(value)
    except (ValueError, RuntimeError, OverflowError):
        return None


class _Signature(NamedTuple):
    fingerprint: DataStructs.ExplicitBitVect
    elements: Counter
    formula: str
    rings: int
    charge: int
    connectivity: str
    stereo: Counter


@lru_cache(maxsize=32768)
def _signature(canonical: str) -> _Signature:
    mol = Chem.MolFromSmiles(canonical)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Expected a valid canonical SMILES")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    # Find potential sites with modern perception, but use the fast labels
    # above. includeCIP=True would trigger recursive AssignCIPLabels internally.
    stereo = Counter()
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, includeCIP=False,
                                        useLegacyImplementation=False)
    for idx, _ in centers:
        atom = mol.GetAtomWithIdx(idx)
        code = atom.GetProp("_CIPCode").upper() if atom.HasProp("_CIPCode") else "?"
        stereo["tetra", code if code in ("R", "S") else "?"] += 1
    for site in Chem.FindPotentialStereo(mol):
        if site.type == Chem.StereoType.Bond_Double:
            bond = mol.GetBondWithIdx(site.centeredOn)
            stereo["double", _BOND_CODES.get(bond.GetStereo(), "?")] += 1
    return _Signature(
        _MORGAN.GetFingerprint(mol),
        Counter(atom.GetSymbol() for atom in Chem.AddHs(mol).GetAtoms()),
        rdMolDescriptors.CalcMolFormula(mol, separateIsotopes=True),
        len(Chem.GetSymmSSSR(mol)), Chem.GetFormalCharge(mol),
        Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False), stereo,
    )


def _jaccard(a: Counter, b: Counter) -> float:
    return sum((a & b).values()) / max(1, sum((a | b).values()))


@lru_cache(maxsize=65536)
def _chemical_scores(candidate: str, reference: str):
    if candidate == reference:
        return 1., 1., 1., 1.
    a, b = _signature(candidate), _signature(reference)
    tanimoto = DataStructs.TanimotoSimilarity(a.fingerprint, b.fingerprint)
    ring_charge = .5 * (a.rings == b.rings) + .5 * (a.charge == b.charge)
    comp = (.60 * _jaccard(a.elements, b.elements)
            + .25 * (a.formula == b.formula) + .15 * ring_charge)
    match = _jaccard(a.stereo, b.stereo) if b.stereo else float(not a.stereo)
    stereo = .5 * (a.connectivity == b.connectivity) + .5 * match
    return tanimoto, comp, stereo, 0.


def score_canonical(candidate: str | None, reference: str, space_cos: float, mode="tiered",
                    *, weights=None) -> dict:
    """Fast path after deduplication. Inputs are canonical SMILES or None (invalid).

    Keep component diagnostics identical in the control: only weights change.
    """
    if mode not in WEIGHTS:
        raise ValueError(f"Unknown reward mode: {mode}")
    if not reference:
        raise ValueError("Invalid reward reference")
    if not candidate:
        return dict(valid=False, reward_total=0., r_space=0., r_tanimoto=0.,
                    r_comp=0., r_stereo=0., r_exact=0.)
    if weights is None:
        weights = WEIGHTS[mode]
    elif (weights.keys() != WEIGHTS[mode].keys()
          or not all(0 <= w <= 1 for w in weights.values())
          or not math.isclose(math.fsum(weights.values()), 1.)):
        raise ValueError("Expected five nonnegative reward weights summing to one")
    space = float(space_cos)
    if not math.isfinite(space):
        raise ValueError("Non-finite space cosine")
    tanimoto, comp, stereo, exact = _chemical_scores(candidate, reference)
    parts = dict(r_space=min(1., max(0., space)), r_tanimoto=tanimoto,
                 r_comp=comp, r_stereo=stereo, r_exact=exact)
    total = math.fsum(w * parts["r_" + name] for name, w in weights.items())
    return dict(valid=True, reward_total=total, **parts)


def score_reward(candidate: str | None, reference: str, space_cos: float, mode="tiered",
                 *, selfies=False, weights=None) -> dict:
    """Score a SMILES (or SELFIES) candidate against a SMILES reference."""
    return score_canonical(canonical_candidate(candidate, selfies=selfies),
                           canonical_candidate(reference), space_cos, mode, weights=weights)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    for mode in WEIGHTS:
        print(mode, score_reward("C[C@H](Cl)C(=O)O", "C[C@@H](Cl)C(=O)O", .8, mode))
