"""Candidate-only RDKit readouts and case-sensitive chemical vocabulary.

No description, reference, split, beam position or generator score is an input.
The human-readable string and typed tokens use the same field order. M7's
v2_comp_stereo skips tag extraction entirely; M6's v1 remains the default.
"""
from __future__ import annotations

from collections import Counter, deque
from functools import lru_cache
import hashlib
import json
from typing import Iterable

from rdkit import Chem, rdBase
from rdkit.Chem import rdCIPLabeler, rdMolDescriptors

from .chemistry import canonicalize_smiles


STEREO_FIELDS = ("tetra", "R", "S", "U", "E", "Z", "EU", "sites", "bonds")
FIELDS = ("formula", "heavy", "elements", "chain", "rings", "aromR", "aromA",
          "charge", "fragments", *STEREO_FIELDS, "tags")
V2 = "v2_comp_stereo"
V2_FIELDS = FIELDS[:-1]
_SMARTS = {
    "acid": "[CX3](=[OX1])[OX2H1]",
    "carboxylate": "[CX3](=[OX1])[O-]",
    "ester": "[CX3](=[OX1])[OX2H0][#6]",
    "amide": "[CX3](=[OX1])[NX3]",
    "amine-like": "[NX3;!$(N[C,S,P]=[O,S,N])]",
    "alcohol": "[OX2H1][CX4]",
    "phenol": "[OX2H1][c]",
    "nitrile": "[C]#[N]",
    "halo": "[F,Cl,Br,I][#6]",
    "alkene": "[CX3]=[CX3]",
    "4-ring amide motif": "[C;r4](=[O])@[N;r4]",
}
TAG_NAMES = tuple(_SMARTS)
_QUERIES = tuple(Chem.MolFromSmarts(q) for q in _SMARTS.values())
_ELEMENTS = tuple(Chem.GetPeriodicTable().GetElementSymbol(z) for z in range(119))


def _chain(mol) -> int:
    """Two BFS sweeps per acyclic carbon component, counting vertices."""
    graph = {a.GetIdx(): [] for a in mol.GetAtoms()
             if a.GetAtomicNum() == 6 and not a.GetIsAromatic() and not a.IsInRing()}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in graph and j in graph and not bond.IsInRing():
            graph[i].append(j)
            graph[j].append(i)

    def farthest(start):
        queue, seen = deque([(start, 1)]), {start}
        while queue:
            node, size = queue.popleft()
            for other in graph[node]:
                if other not in seen:
                    seen.add(other)
                    queue.append((other, size + 1))
        return node, size, seen

    remaining, longest = set(graph), 0
    while remaining:
        end, _, component = farthest(next(iter(remaining)))
        remaining.difference_update(component)
        longest = max(longest, farthest(end)[1])
    return longest


@lru_cache(maxsize=8192)
def _extract(canonical: str, schema_hash: str) -> dict:
    # Reparsing, not just canonical writing, stabilizes both atom and bond indices.
    mol = Chem.MolFromSmiles(canonical)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Cannot reparse candidate")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    rdCIPLabeler.AssignCIPLabels(mol, maxRecursiveIterations=250000)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    sites = sorted((i, v if v in ("R", "S", "r", "s") else "?") for i, v in centers)
    bonds, unsupported = [], []
    for info in Chem.FindPotentialStereo(mol):
        i = info.centeredOn
        if info.type == Chem.StereoType.Bond_Double:
            b = mol.GetBondWithIdx(i)
            v = b.GetProp("_CIPCode") if b.HasProp("_CIPCode") else None
            bonds.append((i, v if v in ("E", "Z") else "?"))
        elif info.type != Chem.StereoType.Atom_Tetrahedral:
            unsupported.append((str(info.type), i))
    tetra = Counter(v.upper() for _, v in sites)
    double = Counter(v for _, v in bonds)
    counts = Counter(a.GetAtomicNum() for a in Chem.AddHs(mol).GetAtoms())
    rings = Chem.GetSymmSSSR(mol)
    aromatic = sum(all(mol.GetBondBetweenAtoms(r[i - 1], r[i]).GetIsAromatic()
                       for i in range(len(r))) for r in rings)
    row = {
        "formula": rdMolDescriptors.CalcMolFormula(mol, separateIsotopes=True),
        "heavy": sum(a.GetAtomicNum() > 1 for a in mol.GetAtoms()),
        "elements": {_ELEMENTS[z]: counts[z] for z in sorted(counts)},
        "chain": _chain(mol),
        "rings": len(rings), "aromR": aromatic,
        "aromA": sum(a.GetIsAromatic() for a in mol.GetAtoms()),
        "charge": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
        "fragments": len(Chem.GetMolFrags(mol)),
        "tetra": len(sites), "R": tetra["R"], "S": tetra["S"], "U": tetra["?"],
        "E": double["E"], "Z": double["Z"], "EU": double["?"],
        "sites": sites, "bonds": sorted(bonds),
    }
    if schema_hash == SCHEMA_HASH:
        row["tags"] = "".join("1" if mol.HasSubstructMatch(q) else "0" for q in _QUERIES)
    row["unsupported_stereo"] = sorted(unsupported)  # audit only, never serialized
    return row


def s(smiles: str, symbolic_schema: str = "v1") -> dict:
    """Return a fresh readout for a valid candidate; never invent a missing value."""
    if not isinstance(smiles, str) or not smiles.isascii() or not smiles.isprintable():
        raise ValueError("Expected an ASCII SMILES candidate")
    try:
        canonical = canonicalize_smiles(smiles)
        if not canonical:
            raise ValueError("Invalid or empty SMILES candidate")
        if symbolic_schema not in ("v1", V2):
            raise ValueError(f"Unknown symbolic schema: {symbolic_schema}")
        row = _extract(canonical, SCHEMA_HASH if symbolic_schema == "v1" else V2_SCHEMA_HASH)
    except (RuntimeError, OverflowError) as exc:
        raise ValueError("Candidate descriptor failed") from exc
    # A caller's mutations must not affect cached values or later prompts.
    return {k: v.copy() if isinstance(v, (dict, list)) else v for k, v in row.items()}


def _layout(row, symbolic_schema):
    if symbolic_schema is None:
        symbolic_schema = "v1" if "tags" in row else V2
    if symbolic_schema == V2:
        return V2, V2_FIELDS
    if symbolic_schema != "v1" or "tags" not in row:
        raise ValueError(f"Unknown or incompatible symbolic schema: {symbolic_schema}")
    return "v1", FIELDS


def serialize(row: dict, symbolic_schema: str | None = None) -> str:
    """Compact text for human inspection, not a WordPiece input."""
    version, fields = _layout(row, symbolic_schema)
    parts = [version]
    for key in fields:
        value = row[key]
        if key in ("elements", "sites", "bonds"):
            items = value.items() if key == "elements" else value
            value = ",".join(f"{i}:{v}" for i, v in items) or "-"
        parts.append(f"{key}={value}")
    return " ".join(parts)


# Each namespace gets disjoint rows even when the readable initialization
# coincides (e.g. atom C, ASCII C, integer 1, ASCII 1, field S and label S).
MASK_ID, _VERSION_ID, _END_ID = 0, 1, 2
_ASCII = tuple(map(chr, range(33, 127)))
_LABELS = ("R", "S", "r", "s", "?", "E", "Z")
_TAG_STATES = tuple(f"{name} {state}" for name in TAG_NAMES for state in (0, 1))
TOKEN_NAMES = ("[MASK]", "v1", "end", *_ASCII, *FIELDS,
               *map(str, range(-512, 513)), *_ELEMENTS, *_LABELS, *_TAG_STATES)
_ASCII_ID = {c: 3 + i for i, c in enumerate(_ASCII)}
_FIELD_ID = {k: 3 + len(_ASCII) + i for i, k in enumerate(FIELDS)}
_ZERO_ID = _FIELD_ID["tags"] + 1 + 512
_ELEMENT_ID = {sym: _ZERO_ID + 513 + i for i, sym in enumerate(_ELEMENTS)}
_TAG_START = len(TOKEN_NAMES) - len(_TAG_STATES)
_LABEL_ID = {v: _TAG_START - len(_LABELS) + i for i, v in enumerate(_LABELS)}
SCHEMA_HASH = hashlib.sha256(json.dumps(
    ["v1", rdBase.rdkitVersion, list(_SMARTS.items()), TOKEN_NAMES],
    separators=(",", ":")
).encode()).hexdigest()
# Keep all shared token IDs fixed. The old field slot is unused; the 22
# tag-state rows are not allocated at all in either M7 verifier arm.
V2_TOKEN_NAMES = (TOKEN_NAMES[0], V2, *TOKEN_NAMES[2:_FIELD_ID["tags"]],
                  "[unused]", *TOKEN_NAMES[_FIELD_ID["tags"] + 1:_TAG_START])
V2_SCHEMA_HASH = hashlib.sha256(json.dumps(
    [V2, rdBase.rdkitVersion, V2_FIELDS, V2_TOKEN_NAMES], separators=(",", ":")
).encode()).hexdigest()


def token_names(symbolic_schema: str = "v1"):
    if symbolic_schema == "v1":
        return TOKEN_NAMES
    if symbolic_schema == V2:
        return V2_TOKEN_NAMES
    raise ValueError(f"Unknown symbolic schema: {symbolic_schema}")


def encode_smiles_ascii(smiles: str) -> list[int]:
    """One case-sensitive ID per printable, non-space character. No truncation."""
    if not isinstance(smiles, str) or not smiles:
        raise ValueError("Empty chemical input")
    try:
        return [_ASCII_ID[c] for c in smiles]
    except KeyError as exc:
        raise ValueError("Non-ASCII or whitespace in chemical input") from exc


def _integer(n: int) -> list[int]:
    if -512 <= n <= 512:
        return [_ZERO_ID + n]
    return [*encode_smiles_ascii(f"{n:+d}"), _END_ID]


def encode_symbolic_tokens(row: dict, mask: Iterable[str] = (), *,
                           symbolic_schema: str | None = None) -> list[int]:
    """Encode typed fields. Diagnostic masks replace complete spans in place."""
    _, fields = _layout(row, symbolic_schema)
    hidden = set(mask)
    if hidden.difference(fields):
        raise ValueError(f"Unknown symbolic mask: {hidden.difference(fields)}")
    ids = [_VERSION_ID]
    for key in fields:
        start = len(ids)
        ids.append(_FIELD_ID[key])
        value = row[key]
        if key == "formula":
            ids.extend(encode_smiles_ascii(value))
            ids.append(_END_ID)
        elif key == "elements":
            for sym, count in value.items():
                ids.append(_ELEMENT_ID[sym])
                ids.extend(_integer(count))
            ids.append(_END_ID)
        elif key in ("sites", "bonds"):
            for i, label in value:
                ids.extend(_integer(i))
                ids.append(_LABEL_ID[label])
            ids.append(_END_ID)
        elif key == "tags":
            ids.extend(_TAG_START + 2 * i + int(bit) for i, bit in enumerate(value))
        else:
            ids.extend(_integer(value))
        if key in hidden:
            ids[start:] = [MASK_ID] * (len(ids) - start)
    return ids


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    for example in ("C/C=C/C", "C[C@@H](O)C(=O)O"):
        row = s(example)
        print(serialize(row), len(encode_symbolic_tokens(row)))
