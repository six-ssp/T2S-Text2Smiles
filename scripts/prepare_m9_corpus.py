"""M9-1. Seal all held identities before exposing training rows, including unpaired data."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import tempfile
import time

from rdkit import Chem, RDLogger
import selfies as sf

from m6_splits import LOCK, normalize_text
from m9_data import CORPUS, RUN, SPLITS, VOCAB, read_rows, sha, space, verify, write_json
from m9_sources import SOURCES, fetch
from prepare_m7_corpus import captions, description
from prepare_views import MoleculeTokenizer, read_rows as jsonl, selfies_to_canonical_smiles

M7_SHA = "b009e79d3a02d3d3fc06ca845a55a495135049c425eae3921aa140a1783b635c"
KEY = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
LIMIT = 384
IUPAC = "Systematic IUPAC name: "


def emit(**d):
    print(json.dumps(dict(run="stage9_corpus", **d), allow_nan=False), flush=True)


def identity(smiles, *, allow_hypervalent=False):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None and allow_hypervalent:
        # KV-PLM row 12072: perchloryl fluoride. Block it even though it cannot be trained.
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol:
            mol.UpdatePropertyCache(strict=False)
    if not mol or not mol.GetNumAtoms() or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        raise ValueError("No defined molecular graph")
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    key = Chem.MolToInchiKey(mol)
    if not KEY.fullmatch(key):
        raise ValueError("Missing key")
    return canonical, key


def pcdes_block(strings):
    if len(strings) != 3000:
        raise ValueError("Expected all 3,000 official PCDes rows")
    result = []
    for i, raw in enumerate(strings, 12000):
        if raw == "*":
            result.append(dict(index=i, raw=raw, reason="wildcard_no_chemical_identity"))
        else:
            smi, key = identity(raw, allow_hypervalent=raw == "O=Cl(=O)(=O)F")
            result.append(dict(index=i, smiles=smi, inchikey=key))
    return result


class Deny:
    def __init__(self, **panels):
        self.inchikeys, self.connectivity, self.cids = set(), set(), set()
        self.counts = {}
        self.wildcards = []
        for name, rows in panels.items():
            self.add(name, rows)

    def add(self, name, rows):
        if not rows or name in self.counts:
            raise ValueError("Missing or duplicate holdout: " + name)
        self.counts[name] = len(rows)
        for r in rows:
            if name == "pcdes" and r.get("raw") == "*":
                self.wildcards.append(r["index"])
                continue
            k = r["inchikey"]
            if not KEY.fullmatch(k):
                raise ValueError("Invalid held identity")
            self.inchikeys.add(k)
            self.connectivity.add(k[:14])
            cid = str(r.get("cid", ""))
            if cid.isdigit():
                self.cids.add(str(int(cid)))

    def hit(self, r):
        k = r["inchikey"]
        if not KEY.fullmatch(k):
            raise ValueError("Invalid training key")
        if k in self.inchikeys:
            return "inchikeys"
        if k[:14] in self.connectivity:
            return "connectivity"
        cid = str(r.get("cid", ""))
        if cid.isdigit() and str(int(cid)) in self.cids:
            return "cids"

    def export(self):
        return dict(inchikeys=sorted(self.inchikeys), connectivity=sorted(self.connectivity),
                    cids=sorted(self.cids), counts=self.counts, pcdes_undefined_indices=self.wildcards,
                    reject_wildcards=True)


def stored(r, source, origin):
    """Sealed M0/M7 RDKit outputs; normalize length convention, not the molecular graph."""
    row = dict(smiles=r["smiles"], inchikey=r["inchikey"], selfies=r.get("selfies"),
               length=sf.len_selfies(r["selfies"])+2 if r.get("selfies") else None,
               origin=origin, source=source)
    if r.get("description"):
        row["text"] = r["description"].strip()
    if str(r.get("cid", "")).isdigit():
        row["cid"] = str(int(r["cid"]))
    return row


def convert(item):
    if item == "archive_overflow":
        return item
    smi, text, cid, origin = item
    try:
        if origin == "mol_instructions":
            smi = sf.decoder(smi)
        if not smi or "*" in smi or len(smi) > 2500 or any(c.isspace() for c in smi):
            return "invalid"
        canon, key = identity(smi)
        s = sf.encoder(canon)
        n = sf.len_selfies(s) + 2
        if n > LIMIT:
            return "overflow"
        if selfies_to_canonical_smiles(s) != canon:
            return "roundtrip_failed"
        if canon != smi and Chem.MolToInchiKey(Chem.MolFromSmiles(canon)) != key:
            return "canonical_key_changed"
        row = dict(smiles=canon, inchikey=key, selfies=s, length=n, origin=origin, source="pubchem")
        if cid is not None:
            row["cid"] = str(int(cid))
        if text:
            if origin == "iupac":
                row.update(text=IUPAC + text, source="iupac")
            else:
                cap = description(text)
                if cap is None:
                    return "trivial_description"
                row["text"] = cap[1]
        return row
    except (sf.EncoderError, sf.DecoderError, IndexError, KeyError, RuntimeError, ValueError,
            TypeError, RecursionError, OverflowError):
        return "conversion_failed"


def holdouts(root):
    refs = {n: h for n, h in LOCK.items() if n.startswith(("data/chebi20/", "data/pcdes/", "data/pubchemstm/"))}
    refs["data/m7_corpus/manifest.json"] = M7_SHA
    data = root / "data"
    pc = data / "pcdes"
    for name, pin in refs.items():
        if sha(root / name) != pin:
            raise ValueError("Source digest drift: " + name)
    m7 = data / "m7_corpus"
    for name, pin in json.loads((m7 / "manifest.json").read_bytes())["sha256"].items():
        if sha(m7 / name) != pin:
            raise ValueError("M7 archive mismatch: " + name)
    pcmeta = json.loads((pc / "manifest.json").read_bytes())
    lines = []
    for name in ("align_smiles.txt", "align_des_filt3.txt"):
        if sha(pc / name) != pcmeta["sources"][name]["sha256"]:
            raise ValueError("Changed PCDes source")
        with (pc / name).open(encoding="utf-8-sig") as f:
            lines.append([s.strip() for s in f.readlines()[12000:15000]])
    block = pcdes_block(lines[0])
    if [r["index"] for r in block if "raw" in r] != [13119, 13717] or len(lines[1]) != 3000:
        raise ValueError("PCDes undefined identities or line boundaries changed")
    panels = {}
    for name, field, n in (("pcdes_583", "selected_indices", 583),
                           ("pcdes_570", "all_disjoint_indices", 570)):
        ids = pcmeta[field]
        if len(set(ids)) != n or sorted(set(ids)) != ids or not set(ids) <= set(pcmeta["selected_indices"]):
            raise ValueError("PCDes membership drift")
        rows = []
        for i in ids:
            r = block[i - 12000]
            s = sf.encoder(r["smiles"])
            if i != r["index"] or not lines[1][i-12000] or sf.len_selfies(s) > 254:
                raise ValueError("PCDes indexing or length drift")
            rows.append(dict(r, selfies=s, text=lines[1][i-12000], length=sf.len_selfies(s)+2,
                             source="pcdes", origin="kv_plm"))
        panels[name] = rows

    def chebi(name):
        return [stored(r, "chebi", "chebi20") for r in jsonl(data / "chebi20" / (name+".jsonl"))]

    train, val, test = map(chebi, ["train_no_leak", "val", "test_rdkit"])
    if (len(train), len(val), len(test)) != (26252, 3301, 3300):
        raise ValueError("M0 input cardinalities changed")
    for r in val + test:
        if identity(r["smiles"])[1] != r["inchikey"]:
            raise ValueError("ChEBI held identity drift")
    panels["test_rdkit"] = test
    for name, rows in (("val", val), ("test", test)):
        for n in (256, LIMIT):
            panels[f"{name}_len{n}"] = [r for r in rows if r["length"] and r["length"] <= n]
    if (len(panels["val_len256"]), len(panels["test_len256"])) != (3274, 3273):
        raise ValueError("Historical denominators changed")
    ret = [stored(r, "pubchem", "pubchemstm") for r in jsonl(m7 / "retention.jsonl")]
    panels["retention_m7"] = ret
    deny = Deny(val=val, test_rdkit=test, pcdes=block, retention_m7=ret)
    paired = [stored(r, "pubchem", r["origin"]) for r in jsonl(m7 / "m7_paired_clean.jsonl")]
    if len(paired) != 280000 or len(ret) != 256:
        raise ValueError("M7 denominator drift")
    # Select without seeing benchmark prompts. Require distinct captions, keys and connectivity.
    used = {r["inchikey"][:14] for r in train}
    texts = Counter(normalize_text(r["text"]) for r in train + paired + ret)
    fresh = []
    for r in sorted(paired, key=lambda x: hashlib.sha256(("M9:42:"+x["inchikey"]).encode()).digest()):
        if deny.hit(r) or r["inchikey"][:14] in used or texts[normalize_text(r["text"])] != 1:
            continue
        fresh.append(r)
        used.add(r["inchikey"][:14])
        if len(fresh) == 512:
            break
    if len(fresh) != 512:
        raise ValueError("Not enough unambiguous retention identities")
    panels["retention_m9"] = fresh
    deny.add("retention_m9", fresh)
    return panels, train, paired, deny, refs


def parquet(path, columns):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(4096, columns=columns):
        yield from zip(*(col.to_pylist() for col in batch.columns))


def raw_rows(name, path):
    if name == "lpm24":
        for smi, caption in parquet(path, ["molecule", "caption"]):
            yield smi, caption, None, name
    elif name == "iupac":
        for cid, smi, title, archived in parquet(path, ["CID", "SMILES", "iupac", "SELFIES"]):
            # Do not send out-of-budget symmetric graphs through costly InChI
            # canonicalization (e.g. CID 170652618, 904 archive tokens).
            # Only a prefilter: every retained graph is re-encoded by convert.
            if archived and archived.count("[") + 2 > LIMIT:
                yield "archive_overflow"
                continue
            clean = " ".join((title or "").split())
            if len(clean) < 4 or not any(c.isalpha() for c in clean) or len(clean) > 640:
                clean = None
            yield smi, clean, cid, name
    elif name == "cid_smiles":
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                yield r["SMILES"], None, r["CID"], name
    else:
        for _, smi, text in captions(name, path, {}):
            yield smi, text, None, name


def audit(rows, deny, *, unique=False):
    overlap = Counter(dict(inchikeys=0, connectivity=0, cids=0))
    seen = set()
    for r in rows:
        hit = deny.hit(r)
        if hit:
            overlap[hit] += 1
        index = r["inchikey"] if unique else (r["inchikey"], normalize_text(r["text"]))
        if index in seen or not 2 < r["length"] <= LIMIT or "*" in r["smiles"]:
            raise ValueError("Duplicate, overflow or undefined molecular graph")
        seen.add(index)
    if not seen or any(overlap.values()):
        raise ValueError(f"Empty pool or held identity exposure: {overlap}")
    return dict(overlap)


def coverage(tok, rows):
    seqs = [tok.tokenize(r["selfies"]) for r in rows]
    misses = [sum(t not in tok.token_to_id for t in seq) for seq in seqs]
    return dict(rows=len(rows), unknown_rows=sum(n > 0 for n in misses), unknown_tokens=sum(misses),
                token_coverage=1-sum(misses)/sum(map(len, seqs)),
                row_coverage=1-sum(n > 0 for n in misses)/len(rows))


def save_rows(path, rows):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                                               mtime=0, compresslevel=2) as out:
        for row in rows:
            out.write((json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n").encode())


def export(root, panels, deny, pairs, molecules, report, *, production=True):
    out, run = root / CORPUS, root / RUN
    for p in (out, run):
        p.mkdir(parents=True, exist_ok=True)
    overlap = dict(paired=audit(pairs, deny), unlabeled=audit(molecules, deny, unique=True))
    if not {r["inchikey"] for r in pairs} <= {r["inchikey"] for r in molecules}:
        raise ValueError("Paired key not in VAE pool")
    if len({r["smiles"] for r in molecules}) != len(molecules):
        raise ValueError("Duplicate canonical graph")
    tok = MoleculeTokenizer().fit(r["selfies"] for r in molecules)
    oov = {k: coverage(tok, panels[k]) for k in ("val_len384", "test_len384")}
    iupac = sum(r["source"] == "iupac" for r in pairs)
    natural = len(pairs)-iupac
    if production and (not 700000 <= len(pairs) <= 1100000 or not 800000 <= len(molecules) <= 1200000
                       or not 350000 <= iupac <= 500000 or natural < 350000
                       or any(v["token_coverage"] < .999 for v in oov.values())):
        raise ValueError(f"Review size/coverage before training: {natural}, {iupac}, {len(molecules)}, {oov}")
    panels.update(paired=pairs, unlabeled=molecules)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        dest = Path(temp)
        tok.save(dest / VOCAB)
        # Preserve repository special IDs and provide canonical bracket aliases in the metadata.
        vocab = json.loads((dest / VOCAB).read_bytes())
        vocab["special_token_ids"] = {"[PAD]": tok.pad_id, "[BOS]": tok.bos_id,
                                      "[EOS]": tok.eos_id, "[UNK]": tok.unk_id}
        write_json(dest / VOCAB, vocab)
        if MoleculeTokenizer.load(dest / VOCAB).token_to_id != tok.token_to_id:
            raise ValueError("Vocab roundtrip")
        for name in SPLITS:
            save_rows(dest / (name+".jsonl.gz"), panels[name])
        hashes = {p.name: sha(p) for p in dest.iterdir()}
        size = sum(p.stat().st_size for p in dest.iterdir())
        if size > 1_500_000_000:
            raise ValueError("M9 compressed corpus budget exceeded")
        for p in dest.iterdir():
            p.replace(out / p.name)
    write_json(run / "deny_keys.json", deny.export())
    digest = sha(run / "deny_keys.json")
    (run / "deny_keys.sha256").write_text(digest+"\n")
    report.update(complete=True, smoke=not production, sha256=hashes, deny_sha256=digest,
                  paired_count=len(pairs), natural_count=natural, iupac_count=iupac,
                  unlabeled_count=len(molecules), paired_by_origin=Counter(r["origin"] for r in pairs),
                  unlabeled_by_origin=Counter(r["origin"] for r in molecules),
                  long_unlabeled=sum(r["length"] > 200 for r in molecules),
                  deny_rows=deny.counts, deny_full_keys=len(deny.inchikeys),
                  deny_connectivity=len(deny.connectivity), deny_cids=len(deny.cids),
                  undefined_pcdes_indices=deny.wildcards, overlap=overlap, coverage=oov,
                  split_counts={name: len(rows) for name, rows in panels.items()}, bytes=size,
                  vocab_size=tok.vocab_size, vocab_fit="unlabeled", length_includes_bos_eos=True)
    write_json(run / "manifest.json", report)
    (run / "manifest.sha256").write_text(sha(run / "manifest.json")+"\n")
    return verify(root)


def prepare(root, workers):
    import fcntl
    run = root / RUN
    space(root, 3)
    run.mkdir(exist_ok=True, parents=True)
    lock = (run / "prepare.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run / "manifest.sha256").exists():
        return verify(root)
    start = time.monotonic()
    if not (run / "sources.json").exists():
        fetch(root)
    sources = json.loads((run / "sources.json").read_bytes())
    paths = {}
    m7 = root / "data/m7_corpus"
    for name, (repo, revision, rel, size, pin) in SOURCES.items():
        if name == "lpm24" and not sources[name]["status"].startswith("verified"):
            continue
        path = (root / CORPUS if name in {"lpm24", "iupac"} else m7) / "raw" / Path(rel).name
        if (sha(path) != pin or path.stat().st_size != size or sources[name]["revision"] != revision
                or sources[name]["repository"] != repo or sources[name]["sha256"] != pin):
            raise ValueError(f"Unverified archive: {path}")
        paths[name] = path
    panels, train, base, deny, refs = holdouts(root)
    withheld = {normalize_text(r["text"]) for name in ("retention_m9", "retention_m7") for r in panels[name]}
    emit(phase="identities", counts=deny.counts, undefined_pcdes=deny.wildcards,
         panels={k: len(v) for k, v in panels.items()})
    pairs, mols, seen, counts = [], {}, set(), {}
    chebi_keys = {r["inchikey"] for r in train}
    iupac_count = 0

    def ingest(label, records):
        nonlocal iupac_count
        c = Counter()
        for r in records:
            c["input"] += 1
            if c["input"] % 100000 == 0:
                emit(phase=label, processed=c["input"], paired_count=len(pairs), unlabeled_count=len(mols))
            if isinstance(r, str):
                c[r] += 1
                continue
            k = r["inchikey"]
            if r["length"] > LIMIT:
                c["overflow"] += 1
                continue
            hit = deny.hit(r)
            if hit:
                c["blocked_"+hit] += 1
                continue
            if k in chebi_keys and r["source"] != "chebi":
                c["reserved_train_identity"] += 1
                continue
            if "text" in r:
                text = normalize_text(r["text"])
                index = k, hashlib.sha256(text.encode()).digest()
                systematic = r["source"] == "iupac"
                if not text or text in withheld:
                    c["held_or_empty_caption"] += 1
                    continue
                if index in seen:
                    c["duplicate_pair"] += 1
                    continue
                if (systematic and iupac_count >= 480000) or (not systematic and len(pairs) >= 595000):
                    c["pair_cap"] += 1
                else:
                    pairs.append(r)
                    seen.add(index)
                    iupac_count += int(systematic)
                    c["added_pairs"] += 1
            else:
                c["no_caption"] += 1
            if k not in mols:
                mols[k] = {field: val for field, val in r.items() if field != "text"}
                c["new_molecules"] += 1
            else:
                c["existing_key"] += 1
        counts[label] = c
        emit(phase=label, counts=c, paired_count=len(pairs), unlabeled_count=len(mols),
             seconds=round(time.monotonic()-start))

    ingest("train_no_leak", train)
    ingest("m7_paired", base)
    ingest("m7_unlabeled", (stored(r, "pubchem", "m7_unlabeled") for r in jsonl(m7/"m7_unlabeled_clean.jsonl")))
    ingest("pubchemstm", (stored(r, "pubchem", "pubchemstm") for r in
                          jsonl(root / "data/pubchemstm/pubchemstm_clean.jsonl")))
    with mp.get_context("fork").Pool(workers) as pool:
        for name in ("lpm24", "pubchem_sft", "mol_instructions", "cid_smiles", "iupac"):
            if name not in paths:
                continue
            stream = raw_rows(name, paths[name])
            ingest(name, pool.imap(convert, stream, chunksize=96))
    # Keep every paired graph, every M7 survivor and all long graphs, then fill by shuffled shard order.
    required = {r["inchikey"] for r in pairs}
    extra = [r for k, r in mols.items() if k not in required and r["origin"] == "iupac" and r["length"] <= 200]
    keep = min(len(extra), max(0, 1050000 - (len(mols)-len(extra))))
    for r in extra[keep:]:
        del mols[r["inchikey"]]
    counts["iupac"]["pool_cap"] = len(extra) - keep
    del seen, required, extra, base
    report = dict(sources=sources, filtering=counts, input_sha256=refs, seed=42,
                  versions={name: version(name) for name in ("pyarrow", "rdkit", "selfies")})
    result = export(root, panels, deny, pairs, list(mols.values()), report)
    emit(phase="sealed", seconds=round(time.monotonic()-start), **result)
    return result


def smoke():
    r = convert(("CCO", "ethanol", "123", "iupac"))
    d = Deny(val=[r])
    if d.hit(r) != "inchikeys" or d.hit(dict(r, inchikey="A"*14+"-"+"B"*10+"-C")) != "cids":
        raise ValueError("Firewall self-test")
    assert r["text"] == IUPAC+"ethanol" and convert(("*", None, None, "x")) == "invalid"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    if args.smoke_test:
        smoke()
    else:
        root = Path(os.environ["WORK_ROOT"])
        sys.path.insert(0, str(root / "cache/m9_packages"))
        prepare(root, args.workers)
