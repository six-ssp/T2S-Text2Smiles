"""M8-2: audit source identities and cache train-only randomized SELFIES.

Protected inputs provide only identity/eligibility indices, never decoded
examples, prompts, or model-selection statistics. load_enum does not access them.
"""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
from importlib.metadata import version
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from prepare_views import MoleculeTokenizer, digest, read_rows
from t2s.data.smiles_aug import enumerate_selfies

CORPUS = "data/m7_corpus"
M7 = "b009e79d3a02d3d3fc06ca845a55a495135049c425eae3921aa140a1783b635c"
CACHE = "cache/m8_2_enum"
VOCAB = "vocab_selfies_m7.json"
FILES = dict(train_no_leak="data/chebi20/train_no_leak.jsonl",
             external=CORPUS+"/m7_paired_clean.jsonl", val_len384="data/chebi20/val.jsonl",
             retention=CORPUS+"/retention.jsonl")
K = dict(train_no_leak=12, external=3)
LIMIT, SEED = 384, 42


def params():
    return dict(seed=SEED, k=K, max_len=LIMIT, rdkit=version("rdkit"), selfies=version("selfies"),
                implementation=digest(Path(__file__).resolve().parents[1]/"src/t2s/data/smiles_aug.py"))


def sources(root, audit=False):
    from m6_splits import LOCK

    base = root/CORPUS
    if digest(base/"manifest.json") != M7:
        raise ValueError("Unrecognized M7 corpus")
    meta = json.loads((base/"manifest.json").read_bytes())
    paths = {k: LOCK[k] for k in FILES.values() if k.startswith("data/chebi20/")}
    paths.update({CORPUS+"/"+n: meta["sha256"][n] for n in
                  (VOCAB, "m7_paired_clean.jsonl", "retention.jsonl", "deny_keys.json")})
    if audit:
        for path in ("data/chebi20/test_rdkit.jsonl", "data/pcdes/manifest.json"):
            paths[path] = LOCK[path]
    for name, sha in paths.items():
        if digest(root/name) != sha:
            raise ValueError("Source digest changed: "+name)
    return paths


def eligible(rows, tok, limit):
    return [i for i, r in enumerate(rows)
            if r["selfies"] and len(tok.tokenize(r["selfies"])) + 2 <= limit]


def encode(rows, idx, tok, name):
    out = []
    source = "pubchem" if name in ("external", "retention") else "chebi"
    for i in idx:
        r = rows[i]
        ids = tok.encode(r["selfies"], max_len=LIMIT)
        if (len(ids) > LIMIT or name in K and (tok.unk_id in ids or tok.decode(ids) != r["selfies"])):
            raise ValueError("OOV or truncated training target")
        r.update(ids=ids, source_idx=i, source=source, aug=[])
        out.append(r)
    return out


def audit(rows, denied):
    if set(denied) != {"val", "test_rdkit", "pcdes", "retention"} or not all(denied.values()):
        raise ValueError("Incomplete deny lists")
    keys = {n: {r["inchikey"] for r in rows[n]} for n in K}
    if (not all(all(x) for x in [*keys.values(), *denied.values()])
            or keys["train_no_leak"] & keys["external"] or len(keys["external"]) != len(rows["external"])):
        raise ValueError("Missing or duplicate external identity")
    overlap = {n: {label: len(ks & blocked) for label, blocked in denied.items()} for n, ks in keys.items()}
    if any(any(v.values()) for v in overlap.values()):
        raise ValueError("Held-out InChIKey overlap")
    return overlap


def make_manifest(root, tok):
    from m6_splits import pcdes_keys

    provenance = sources(root, audit=True)
    raw = {n: list(read_rows(root/path)) for n, path in FILES.items()}
    # Only SELFIES length and deny identity flow out of the test split.
    test = [dict(inchikey=r["inchikey"], selfies=r["selfies"])
            for r in read_rows(root/"data/chebi20/test_rdkit.jsonl")]
    pc, pc_sha = pcdes_keys(root/"data/pcdes")
    pc_idx = json.loads((root/"data/pcdes/manifest.json").read_bytes())
    val = raw["val_len384"]
    denied = dict(val={r["inchikey"] for r in val}, test_rdkit={r["inchikey"] for r in test},
                  pcdes=pc, retention={r["inchikey"] for r in raw["retention"]})
    if sorted(set.union(*denied.values())) != json.loads((root/CORPUS/"deny_keys.json").read_bytes()):
        raise ValueError("Deny identities changed")
    overlap = audit(raw, denied)  # includes overlength training rows
    indices = {n: eligible(v, tok, LIMIT) for n, v in raw.items()}
    old = eligible(val, tok, 256)
    indices.update(val_len256=old, val_512=old[:512], val_256=old[:256],
                   test_rdkit=list(range(len(test))), test_len256=eligible(test, tok, 256),
                   test_len384=eligible(test, tok, LIMIT), pcdes_583=pc_idx["selected_indices"],
                   pcdes_570=pc_idx["all_disjoint_indices"])
    counts = {n: len(v) for n, v in indices.items()}
    expected = dict(val_len256=3274, test_len256=3273, test_rdkit=3300, retention=256,
                    pcdes_583=583, pcdes_570=570, external=280000)
    old_train = len(eligible(raw["train_no_leak"], tok, 256))
    if tok.vocab_size != 765 or old_train != 26015 or any(counts[n] != v for n, v in expected.items()):
        raise ValueError("Unexpected M7 vocabulary or split membership")
    report = dict(params=params(), sources=provenance, corpus_sha256=M7, overlap=overlap,
                  before={n: len(v) for n, v in raw.items()}, counts=counts, train_len256=old_train,
                  external_origins=Counter(r["origin"] for r in raw["external"]),
                  deny_counts={n: len(v) for n, v in denied.items()}, pcdes_index_sha256=pc_sha,
                  index_basis="zero-based source order; test_rdkit.jsonl for test, align_smiles.txt for PCDes",
                  indices=indices, pools={})
    return raw, report


def init_worker(tok):
    global TOKEN
    TOKEN = tok


def worker(item):
    smi, k = item
    return enumerate_selfies(smi, TOKEN, LIMIT, k, SEED)


def pack(path, rows, views, k):
    """One contiguous uint16 stream plus nested offsets, no pickle."""
    tokens, ends, counts = array("H"), array("I", [0]), array("I", [0])
    hist = [0]*(k+1)
    for i, (r, group) in enumerate(zip(rows, views, strict=True), 1):
        if group == [r["ids"]]:
            group = []  # symmetric molecule: the canonical fallback must retain mode 0
        hist[len(group)] += 1
        for ids in group:
            tokens.extend(ids)
            ends.append(len(tokens))
        counts.append(len(ends)-1)
        if i % 20000 == 0:
            print(path.stem, i, hist, flush=True)
    with path.open("wb") as f:
        np.savez(f, tokens=np.asarray(tokens), ends=np.asarray(ends), offsets=np.asarray(counts))
    return dict(histogram=hist, rows=len(rows), alternatives=counts[-1], bytes=path.stat().st_size,
                sha256=digest(path))


def unpack(path, rows, info):
    if len(rows) != info["rows"] or digest(path) != info["sha256"]:
        raise ValueError("Enum cache integrity failure")
    with np.load(path, allow_pickle=False) as archive:
        tokens = memoryview(archive["tokens"])
        ends, offsets = archive["ends"].tolist(), archive["offsets"].tolist()
    if len(offsets) != len(rows)+1 or offsets[-1]+1 != len(ends) or ends[-1] != len(tokens):
        raise ValueError("Enum cache offsets changed")
    for i, row in enumerate(rows):
        row["aug"] = [tokens[ends[j]:ends[j+1]].tolist() for j in range(offsets[i], offsets[i+1])]


def load_manifest(root):
    path = root/CACHE/"manifest.json"
    if digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Enum seal changed")
    report = json.loads(path.read_bytes())
    if (report["params"] != params() or report["corpus_sha256"] != M7
            or any(any(v.values()) for v in report["overlap"].values())
            or any(report["sources"][n] != s for n, s in sources(root).items())):
        raise ValueError("Enum provenance changed")
    return report


def load_enum(root):
    report = load_manifest(root)
    tok = MoleculeTokenizer.load(root/CORPUS/VOCAB)
    rows = {}
    for name, filename in FILES.items():
        raw = list(read_rows(root/filename))
        indices = report["indices"][name]
        if indices != eligible(raw, tok, LIMIT):
            raise ValueError("Changed eligibility: "+name)
        rows[name] = encode(raw, indices, tok, name)
        if name in K:
            unpack(root/CACHE/(name+".npz"), rows[name], report["pools"][name])
    val = {r["source_idx"]: r for r in rows["val_len384"]}
    for name in ("val_len256", "val_512", "val_256"):
        rows[name] = [val[i] for i in report["indices"][name]]
    return rows, report


def prepare(root, workers):
    out = root/CACHE
    out.mkdir(parents=True, exist_ok=True)
    if (out/"manifest.json").exists():
        return load_enum(root)[1]
    # Worst case: 1.16M sequences x 384 x 2 bytes plus offsets and manifest.
    if shutil.disk_usage(root).free < 16*2**30:
        raise OSError("Need 15 GiB free plus 1 GiB enumeration reserve")
    tok = MoleculeTokenizer.load(root/CORPUS/VOCAB)
    raw, report = make_manifest(root, tok)
    print(json.dumps(dict(counts=report["counts"], overlap=report["overlap"])), flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        with get_context("fork").Pool(workers, init_worker, (tok,)) as pool:
            for name, k in K.items():
                rows = encode(raw[name], report["indices"][name], tok, name)
                groups = pool.imap(worker, ((r["smiles"], k) for r in rows), chunksize=32)
                report["pools"][name] = pack(stage/(name+".npz"), rows, groups, k)
        path = stage/"manifest.json"
        path.write_text(json.dumps(report, separators=(",", ":"))+"\n", encoding="utf8")
        path.with_suffix(".sha256").write_text(digest(path)+"\n")
        for file in ("train_no_leak.npz", "external.npz", "manifest.sha256", "manifest.json"):
            (stage/file).replace(out/file)
    return load_manifest(root)


def smoke():
    tok = MoleculeTokenizer().fit(["[C][O][Branch1]"])
    init_worker(tok)
    rows = [dict(ids=tok.encode(s)) for s in ("[C][C]", "[C][C][O]")]
    views = [worker((smi, 3)) for smi in ("CC", "CCO")]
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
        path = Path(tmp)/"tiny.npz"
        info = pack(path, rows, views, 3)
        unpack(path, rows, info)
        assert not rows[0]["aug"] and rows[1]["aug"] == views[1] and len(views[1]) >= 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=80)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        smoke()
    else:
        report = prepare(Path(os.environ["WORK_ROOT"]), args.workers)
        print(json.dumps({k: v for k, v in report.items() if k != "indices"}), flush=True)
