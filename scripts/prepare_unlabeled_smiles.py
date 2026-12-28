"""Build a training-only SELFIES union on the Colab SSD, never on the client."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from urllib.request import urlopen

import selfies as sf
from rdkit import Chem
from prepare_views import TRAIN, MoleculeTokenizer, digest, read_rows, selfies_to_canonical_smiles

SOURCES = {
    "pubchemstm": "https://huggingface.co/datasets/chao1224/MoleculeSTM/resolve/main/PubChemSTM_data/raw/CID2SMILES.csv",
    "zinc": "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv",
}
SPLITS = (TRAIN, "val.jsonl", "test_rdkit.jsonl")
UNLABELED = "unlabeled_no_leak.jsonl"
VOCAB = "vocab_selfies_v2.json"
MANIFEST = "unlabeled_manifest.json"


def download(name, folder):
    path = folder / (name + ".csv")
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urlopen(SOURCES[name], timeout=60) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if tmp.stat().st_size < 1_000_000:
            raise ValueError("Incomplete download")
        tmp.replace(path)
    return path


def smiles_column(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        field = next((k for k in reader.fieldnames if k.lower() == "smiles"), None)
        if not field:
            raise ValueError(f"No SMILES column in {path}")
        for row in reader:
            yield (row[field] or "").strip()


def convert(smi):
    try:
        if not smi or any(c.isspace() for c in smi):
            return "invalid"
        mol = Chem.MolFromSmiles(smi)
        if not mol or not mol.GetNumAtoms():
            return "invalid"
        if mol.GetNumAtoms() > 254:
            return "overflow"
        canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        key = Chem.MolToInchiKey(mol)
        if not key:
            return "missing_key"
        text = sf.encoder(canon)
        length = sf.len_selfies(text)
        if length > 254:
            return "overflow"
        if selfies_to_canonical_smiles(text) != canon:
            return "roundtrip_failed"
        return dict(smiles=canon, inchikey=key, selfies=text, length=length)
    except (ValueError, RuntimeError, sf.EncoderError, IndexError, KeyError, OverflowError):
        return "conversion_failed"


def collect(rows, excluded, seen, counts):
    groups = ([], [])
    for i, row in enumerate(rows, 1):
        counts["input"] += 1
        if isinstance(row, str):
            counts[row] += 1
        elif row["inchikey"] in excluded:
            counts["excluded_chebi"] += 1
        elif row["inchikey"] in seen:
            counts["duplicate"] += 1
        else:
            seen.add(row["inchikey"])
            groups[int(row["length"] >= 60)].append(row)
        if i % 25000 == 0:
            print(i, "eligible short/long:", *map(len, groups), flush=True)
    counts.update(eligible_short=len(groups[0]), eligible_long=len(groups[1]))
    return groups


def select(groups, count, rng):
    short, long = groups
    n = min(len(long), count)
    return rng.sample(long, n) + rng.sample(short, min(len(short), count - n))


def check_keys(rows, splits):
    keys = {r["inchikey"] for r in rows}
    overlap = {name: len(keys & existing) for name, existing in splits.items()}
    if len(keys) != len(rows) or any(overlap.values()):
        raise ValueError(f"Duplicate or leaked InChIKey: {overlap}")
    return overlap


def prepare(root, workers, seed):
    chebi, out = root / "data/chebi20", root / "data/stage1_unlabeled"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((chebi / "data_stats.json").read_text())["manifest"]
    hashes = {s: digest(chebi / s) for s in SPLITS}
    if any(hashes[s] != manifest[s]["sha256"] for s in SPLITS):
        raise ValueError("Unverified M0 split")
    rows = {s: list(read_rows(chebi / s)) for s in SPLITS}
    splits = {s: {r["inchikey"] for r in records} for s, records in rows.items()}
    if splits[TRAIN] & (splits[SPLITS[1]] | splits[SPLITS[2]]):
        raise ValueError("M0 leakage")
    excluded = set.union(*splits.values())
    seen, sources, pools = set(), {}, {}
    with get_context("spawn").Pool(workers) as pool:
        for name, url in SOURCES.items():
            print("Reading", name, flush=True)
            try:
                path = download(name, out)
            except (OSError, ValueError) as exc:
                sources[name] = dict(url=url, error=str(exc))
                print(name, exc, flush=True)
                continue
            counts = Counter()
            pools[name] = collect(pool.imap(convert, smiles_column(path), chunksize=64),
                                  excluded, seen, counts)
            sources[name] = dict(url=url, sha256=digest(path), counts=counts)
            print(name, counts, flush=True)

    rng = random.Random(seed)
    chosen = []
    for name, groups in pools.items():
        target = {"pubchemstm": 60000, "zinc": 50000}[name] if len(pools) == 2 else 120000
        selected = select(groups, target, rng)
        sources[name].update(selected=len(selected), selected_long=sum(r["length"] >= 60 for r in selected))
        chosen.extend(selected)
    if len(chosen) < 100000:
        raise ValueError("Insufficient clean molecules")
    rng.shuffle(chosen)
    overlap = check_keys(chosen, splits)
    tmp = out / (UNLABELED + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for row in chosen:
            f.write(json.dumps(row) + "\n")
    tmp.replace(out / UNLABELED)
    old = MoleculeTokenizer.load(chebi / "vocab_selfies.json")
    tok = MoleculeTokenizer().fit(r["selfies"] for group in (rows[TRAIN], chosen) for r in group)
    tok.save(out / (VOCAB + ".tmp")).replace(out / VOCAB)

    def oov(tokenizer, records):
        return sum(any(t not in tokenizer.token_to_id for t in tokenizer.tokenize(r["selfies"]))
                   for r in records if r["selfies"])

    report = dict(seed=seed, sources=sources, split_sha256=hashes, overlap=overlap,
                  rows=len(chosen), sha256=digest(out / UNLABELED), vocab_sha256=digest(out / VOCAB),
                  vocab_size=tok.vocab_size, versions={p: version(p) for p in ("rdkit", "selfies")},
                  oov={s: dict(before=oov(old, rows[s]), after=oov(tok, rows[s]),
                               evaluated=sum(bool(r["selfies"]) for r in rows[s])) for s in SPLITS[1:]})
    tmp = out / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(out / MANIFEST)
    print(report)


def smoke_test():
    keys = {"train": {convert("CCO")["inchikey"]}, "val": {convert("CN")["inchikey"]},
            "test": {convert("CO")["inchikey"]}}
    counts = Counter()
    groups = collect(map(convert, ("CCO", "CN", "CO", "CCN", "NCC", "C" * 60, "C" * 255, "?")),
                     set.union(*keys.values()), set(), counts)
    picked = select(groups, 1, random.Random(42))
    assert counts["excluded_chebi"] == 3 and counts["duplicate"] == 1
    assert counts["overflow"] == 1 and counts["invalid"] == 1 and picked[0]["length"] == 60
    print(counts, check_keys(picked, keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test()
    else:
        root = Path(os.environ["WORK_ROOT"]).resolve()
        if not root.is_relative_to("/content"):
            parser.error("Only download molecules on Colab")
        prepare(root, args.workers, 42)
