"""Cache reproducible, vocabulary-safe randomized SELFIES for Stage 1."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import selfies as sf
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t2s.data.tokenizer import MoleculeTokenizer
from t2s.utils.chemistry import selfies_to_canonical_smiles

TRAIN = "train_no_leak.jsonl"
VIEWS = "aug_views_train.jsonl"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def enumerate_views(row, tokenizer, limit, seed, count=4):
    mol = Chem.MolFromSmiles(row["smiles"])
    result = []
    for smi in Chem.MolToRandomSmilesVect(mol, 12, randomSeed=seed):
        try:
            # The regular smiles_to_selfies helper would canonicalize away the view.
            view = sf.encoder(smi)
            if view == row["selfies"] or view in result:
                continue
            tokens = tokenizer.tokenize(view)
            if len(tokens) + 2 > limit or any(t not in tokenizer.token_to_id for t in tokens):
                continue
            if selfies_to_canonical_smiles(view) != row["smiles"]:
                continue
        except (sf.EncoderError, ValueError, RuntimeError, RecursionError):
            continue
        result.append(view)
        if len(result) == count:
            break
    return result


def _init(tok, limit, seed):
    global _settings
    _settings = tok, limit, seed


def _worker(item):
    i, row = item
    tok, limit, seed = _settings
    return {"cid": row["cid"], "views": enumerate_views(row, tok, limit, seed + i)}


def prepare(folder, workers, seed=42, limit=256):
    train = folder / TRAIN
    vocab = folder / "vocab_selfies.json"
    tok = MoleculeTokenizer.load(vocab)
    manifest = json.loads((folder / "data_stats.json").read_text())["manifest"][TRAIN]
    if digest(train) != manifest["sha256"]:
        raise ValueError("M0 training manifest mismatch")
    dest = folder / VIEWS
    meta = folder / "aug_manifest.json"
    params = dict(train_sha256=manifest["sha256"], vocab_sha256=digest(vocab), seed=seed, limit=limit)
    if dest.exists() and meta.exists():
        old = json.loads(meta.read_text())
        if old["params"] == params and old["sha256"] == digest(dest):
            print("Using verified cache:", old)
            return
    hist = [0] * 5
    tmp = dest.with_suffix(".tmp")
    with get_context("spawn").Pool(workers, _init, (tok, limit, seed)) as pool, tmp.open("w", encoding="utf8") as f:
        for i, entry in enumerate(pool.imap(_worker, enumerate(read_rows(train)), chunksize=32), 1):
            hist[len(entry["views"])] += 1
            f.write(json.dumps(entry) + "\n")
            if i % 2000 == 0:
                print(i, hist, flush=True)
    if sum(hist) != manifest["rows"]:
        raise ValueError("View count mismatch")
    tmp.replace(dest)
    report = dict(params=params, sha256=digest(dest), rows_by_view_count=hist)
    tmp = meta.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(meta)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        row = dict(smiles="CCO", selfies="[C][C][O]")
        tok = MoleculeTokenizer().fit([row["selfies"]])
        print(enumerate_views(row, tok, 32, 42))
    else:
        prepare(Path(os.environ["WORK_ROOT"]) / "data/chebi20", args.workers)
