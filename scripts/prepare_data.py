"""Build pinned ChEBI-20 splits on Colab. --smoke-test uses only synthetic rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t2s.data.tokenizer import MoleculeTokenizer
from t2s.utils.chemistry import canonicalize_smiles, smiles_to_inchikey, smiles_to_selfies

REV = "754f9bffa4a638e2f1386d0ca19b5c3ed0a5b4aa"
BASE = f"https://raw.githubusercontent.com/blender-nlp/MolT5/{REV}/ChEBI-20_data"
SOURCES = {
    "train": ("train", "f8ad6001a1302fa5e1c7f3dbbe62d6c57deef475d51f417178382f7cda655a32"),
    "val": ("validation", "f410b58e6825986577d01b4f0c14b59ed61c1343a15118ba584de4bbcea1508c"),
    "test": ("test", "91776254b54ef13ad701ede0ecdbd7bcd30c19a66e52aa34a6dac8d0e7306d72"),
}
HEADER = "CID\tSMILES\tdescription"
SYNTHETIC = {
    "train": "1\tCCO\tethanol\n2\tCC\tethane\n3\tbad!\tinvalid\n4\tN\tammonia\n",
    "val": "5\tOCC\tethanol\n6\tCl\tchloride\n",
    "test": "7\tN\tammonia\n8\tC.C\ttwo methane molecules\n",
}


def source(split, smoke):
    if smoke:
        return HEADER + "\n" + SYNTHETIC[split], {"url": "synthetic"}
    name, expected = SOURCES[split]
    url = f"{BASE}/{name}.txt"
    with urlopen(url, timeout=90) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    print(url, digest, flush=True)
    if digest != expected:
        raise ValueError(f"SHA256 mismatch for {url}: {digest}")
    return data.decode("utf-8-sig"), {"url": url, "sha256": digest}


def clean(text):
    lines = text.splitlines()
    if not lines or lines[0] != HEADER:
        raise ValueError("Unexpected ChEBI-20 header")
    rows, keys, rdkit_rows = [], set(), []
    drops = Counter(malformed=0, invalid_smiles=0, missing_inchikey=0, selfies_failed=0)
    for line in lines[1:]:
        fields = [v.strip() for v in line.split("\t", 2)]
        if len(fields) != 3 or not fields[0].isdigit() or not fields[2]:
            drops["malformed"] += 1
            continue
        cid, raw, description = fields
        smiles = canonicalize_smiles(raw)
        if not smiles:
            drops["invalid_smiles"] += 1
            continue
        key = smiles_to_inchikey(smiles)
        if not key:
            drops["missing_inchikey"] += 1
            continue
        keys.add(key)  # audit before any representation-specific filtering
        selfies = smiles_to_selfies(smiles)
        row = dict(cid=cid, smiles=smiles, description=description, inchikey=key, selfies=selfies)
        rdkit_rows.append(row)
        if not selfies:
            drops["selfies_failed"] += 1
            continue
        rows.append(row)
    counts = dict(raw=len(lines) - 1, clean=len(rows), drops=dict(drops), raw_unique_keys=len(keys))
    counts["selfies_failed_cids"] = [r["cid"] for r in rdkit_rows if not r["selfies"]]
    return rows, keys, counts, rdkit_rows


def percentiles(values):
    result = np.percentile(values, [50, 90, 95, 99, 100])
    return dict(zip(("p50", "p90", "p95", "p99", "max"), map(float, result)))


def lengths(rows, vocabs):
    stats = {
        "description_words": percentiles([len(r["description"].split()) for r in rows]),
        "description_chars": percentiles([len(r["description"]) for r in rows]),
    }
    for mode, tokenizer in vocabs.items():
        sizes = []
        unseen = 0
        for row in rows:
            tokens = tokenizer.tokenize(row[mode])
            if "".join(tokens) != row[mode]:
                raise ValueError(f"Lossy {mode} tokenization for CID {row['cid']}")
            sizes.append(len(tokens))
            unseen += any(t not in tokenizer.token_to_id for t in tokens)
        stats[mode] = {
            **percentiles(sizes),
            "rows_with_unk": unseen,
            "overflow_incl_bos_eos": {
                str(limit): sum(n + 2 > limit for n in sizes)
                for limit in (128, 160, 192, 224, 256, 320, 384, 512)
            },
        }
    return stats


def prepare(out: Path, smoke=False):
    splits, keys, counts, sources = {}, {}, {}, {}
    benchmarks = {}
    for split in SOURCES:
        text, sources[split] = source(split, smoke)
        splits[split], keys[split], counts[split], rdkit_rows = clean(text)
        if split != "train" and len(rdkit_rows) != len(splits[split]):
            benchmarks[split + "_rdkit"] = rdkit_rows
        print(split, counts[split], flush=True)

    benchmark = keys["val"] | keys["test"]
    safe = [r for r in splits["train"] if r["inchikey"] not in benchmark]
    splits["train_no_leak"] = safe
    clean_keys = {s: {r["inchikey"] for r in rows} for s, rows in splits.items()}
    if not all(splits.values()) or clean_keys["train_no_leak"] & benchmark:
        raise ValueError("Empty split or residual train leakage")
    overlap = {
        split: {
            "raw": len(keys["train"] & keys[split]),
            "clean": len(clean_keys["train"] & clean_keys[split]),
            "after": len(clean_keys["train_no_leak"] & keys[split]),
        }
        for split in ("val", "test")
    }
    print("Distinct train InChIKey overlaps:", overlap, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    vocabs = {}
    for mode in ("selfies", "smiles"):
        vocab = MoleculeTokenizer(mode).fit(r[mode] for r in safe)
        vocab.save(out / f"vocab_{mode}.json")
        vocabs[mode] = vocab

    stats = {
        "sources": sources,
        "versions": {p: version(p) for p in ("rdkit", "selfies", "numpy")},
        "splits": counts,
        "train_inchikey_overlap": overlap,
        "train_rows_removed": len(splits["train"]) - len(safe),
        "training_split": "train_no_leak.jsonl",
        "vocab_sizes": {k: v.vocab_size for k, v in vocabs.items()},
        "lengths_excluding_bos_eos": {},
        "manifest": {},
    }
    for split, rows in {**splits, **benchmarks}.items():
        if split in splits:
            stats["lengths_excluding_bos_eos"][split] = lengths(rows, vocabs)
        path = out / f"{split}.jsonl"
        digest = hashlib.sha256()
        with path.open("wb") as stream:
            for row in rows:
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                digest.update(line)
                stream.write(line)
        stats["manifest"][path.name] = dict(
            rows=len(rows), unique_keys=len({r["inchikey"] for r in rows}), sha256=digest.hexdigest()
        )
    (out / "data_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            stats = prepare(args.out_dir or Path(tmp), smoke=True)
            assert stats["train_rows_removed"] == 2
        return
    root = Path(os.environ.get("WORK_ROOT", "/content/t2s_work"))
    out = (args.out_dir or root / "data/chebi20").resolve()
    if not Path("/content").is_dir() or Path("/content") not in out.parents:
        parser.error("Full dataset requires Colab /content; use --smoke-test locally")
    # Publish the manifest last; a failed download cannot corrupt existing splits.
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        stats = prepare(stage)
        for path in sorted(stage.iterdir(), key=lambda p: p.name == "data_stats.json"):
            os.replace(path, out / path.name)
    print(out, stats["manifest"], stats["vocab_sizes"])


if __name__ == "__main__":
    main()
