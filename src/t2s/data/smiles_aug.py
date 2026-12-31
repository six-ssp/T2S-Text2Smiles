"""Deterministically enumerate verified, untruncated molecular spellings."""
from __future__ import annotations

import hashlib

from rdkit import Chem
import selfies as sf

from t2s.data.tokenizer import MoleculeTokenizer
from t2s.utils.chemistry import canonicalize_smiles


def enumerate_selfies(canonical_smiles, vocab, max_len=384, k=12, seed=42):
    """Return distinct alternative token lists (including BOS/EOS).

    If none pass, return just the original if it also passes. Callers must
    keep that fallback in mode 0. RDKit's random SMILES generator has
    process-global state: use process, not thread, parallelism.
    """
    if k < 1 or max_len < 3:
        raise ValueError("Require k >= 1 and room for BOS, at least one token and EOS")
    tok = vocab if isinstance(vocab, MoleculeTokenizer) else MoleculeTokenizer(
        vocab=vocab.get("token_to_id", vocab))
    if tok.mode != "selfies":
        raise ValueError("Expected SELFIES vocabulary")
    mol = Chem.MolFromSmiles(canonical_smiles)
    if not mol or not mol.GetNumAtoms():
        return []

    def encode(value):
        body = tok.tokenize(value)
        if len(body) + 2 > max_len or "".join(body) != value:
            return None
        ids = (tok.bos_id, *(tok.token_to_id.get(t, tok.unk_id) for t in body), tok.eos_id)
        return None if tok.unk_id in ids else ids

    errors = (ValueError, RuntimeError, IndexError, KeyError, OverflowError, RecursionError,
              sf.EncoderError, sf.DecoderError)
    try:
        original = sf.encoder(canonical_smiles)
        canonical = encode(original)
    except errors:
        canonical = None
    # 0 or a seed overflowing signed int leaves RDKit's RNG *unseeded*.
    key = hashlib.sha256(f"{seed}:{canonical_smiles}".encode()).digest()
    state = int.from_bytes(key[:4], "big") % 2147483647 + 1
    # MolToSmiles lacks a seed argument. The vector API seeds the same
    # random-traversal engine; continue its stream for additional attempts.
    initial = Chem.MolToRandomSmilesVect(mol, k, randomSeed=state, isomericSmiles=True)
    seen = {canonical_smiles}
    found = {}
    for i in range(max(16, 4*k)):
        try:
            smi = initial[i] if i < k else Chem.MolToSmiles(
                mol, doRandom=True, canonical=False, isomericSmiles=True)
            if smi in seen:
                continue
            seen.add(smi)
            view = sf.encoder(smi)
            ids = encode(view)
            if ids is None or ids == canonical or ids in found:
                continue
            if canonicalize_smiles(sf.decoder(view)) == canonical_smiles:
                found[ids] = list(ids)
                if len(found) == k:
                    break
        except errors:
            continue
    if not found and canonical:
        try:
            if canonicalize_smiles(sf.decoder(original)) == canonical_smiles:
                return [list(canonical)]
        except errors:
            pass
    return list(found.values())


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", required=True, action="store_true")
    p.parse_args()
    token = MoleculeTokenizer().fit(["[C][O][Branch1]"])
    assert enumerate_selfies("CC", token) == [token.encode("[C][C]")]
    assert enumerate_selfies("CCO", token) == enumerate_selfies("CCO", token)
