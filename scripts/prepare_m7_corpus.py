"""M7-1 corpus firewall. Test and PCDes contribute deny identities only."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from multiprocessing import get_context
from pathlib import Path
import random
import re
import tempfile
from zipfile import ZipFile

from rdkit import Chem
import selfies as sf

from m6_splits import LOCK, hash_list, load_splits, normalize_text, pcdes_keys
from m7_sources import SOURCES, emit, fetch, metadata, workspace
from prepare_unlabeled_smiles import check_keys, convert, smiles_column
from prepare_views import MoleculeTokenizer, digest, read_rows


SPLITS_SHA = "6d2bcf74069cac98a45261e3a2965a3b75a4e6943bc100a3354b2fa667280fdc"
MOL_MEMBER = "Molecule-oriented_Instructions/description_guided_molecule_design.json"
PAIRS = "m7_paired_clean.jsonl"
UNLABELED = "m7_unlabeled_clean.jsonl"
VOCAB = "vocab_selfies_m7.json"
OUTPUTS = (PAIRS, UNLABELED, VOCAB, "retention.jsonl", "deny_keys.json")
BASE = "pubchemstm"
BAD_TEXT = re.compile(r"\b(no (?:further )?(?:data|description|information) (?:is |was )?"
                      r"(?:available|provided|found)|description (?:is )?(?:unknown|unavailable))\b", re.I)


def identities(root):
    """Reproduce the M6 identity audit, including overlength rows and RDKit-only keys."""
    split, sha = load_splits(root)
    if sha != SPLITS_SHA:
        raise ValueError("Unrecognized retention seal")
    pinned = {p: s for p, s in LOCK.items() if p.startswith(("data/chebi20/", "data/pcdes/",
                                                           "data/pubchemstm/"))}
    for name, expected in pinned.items():
        if digest(root / name) != expected:
            raise ValueError("Source digest changed: " + name)
    pcdes, index_sha = pcdes_keys(root / "data/pcdes")
    chebi = root / "data/chebi20"
    train = list(read_rows(chebi / "train_no_leak.jsonl"))
    val = list(read_rows(chebi / "val.jsonl"))
    denied = dict(val={r["inchikey"] for r in val},
                  test_rdkit={r["inchikey"] for r in read_rows(chebi / "test_rdkit.jsonl")},
                  pcdes=pcdes)
    if sorted(set.union(*denied.values())) != split["deny"] or index_sha != split["audit"]["pcdes_index_sha256"]:
        raise ValueError("M6 identity audit changed")
    path = root / "data/pubchemstm/pubchemstm_clean.jsonl"
    base = list(read_rows(path))
    idx = split["indices"]["retention"]
    retention = [dict(base[i], source="pubchem") for i in idx]
    ordered = [r["inchikey"] for r in retention]
    if (len(base) != 120000 or len(set(ordered)) != 256 or
            hash_list(ordered) != split["audit"]["ordered_keys"]["retention"]):
        raise ValueError("Retention order or membership changed")
    denied["retention"] = set(ordered)
    train_keys = {r["inchikey"] for r in train}
    if train_keys & set.union(*denied.values()) or denied["retention"] & set(split["deny"]):
        raise ValueError("Existing ChEBI training or retention leakage")
    excluded = set(idx)
    base = [r for i, r in enumerate(base) if i not in excluded]
    check_keys(base, dict(denied, train_no_leak=train_keys))
    provenance = dict(source_sha256=pinned, splits_sha256=sha, pcdes_index_sha256=index_sha,
                      retention_keys_sha256=hash_list(ordered),
                      pubchemstm=json.loads(path.with_name("manifest.json").read_bytes())["sources"])
    return train, val, base, retention, denied, provenance


def description(text):
    words = text.split()[:200]
    clean = " ".join(words)
    distinct = {w.casefold() for w in words if any(c.isalpha() for c in w)}
    if len(words) < 6 or len(distinct) < 4 or BAD_TEXT.search(clean):
        return None
    # Same diversity and sentence bonus as M5; prefer the longer caption on ties.
    return len(distinct) + 8 * min(3, len(re.findall(r"[.!?] ", clean))), clean


def captions(name, path, meta):
    if name == "pubchem_sft":
        molecules = json.loads(path.read_bytes())
        meta.update(input_smiles=len(molecules), subset="all_clean.json (unsplit descriptions only)")
        for i, (smi, entries) in enumerate(molecules.items()):
            for j, (prompt, text) in enumerate(entries):
                if prompt != "Please describe this molecule":
                    raise ValueError("Unexpected PubChemSFT task")
                yield f"{i}:{j}", smi, text
    elif name == "mol_instructions":
        with ZipFile(path) as archive:
            records = json.loads(archive.read(MOL_MEMBER))
        splits = Counter(r["metadata"]["split"] for r in records)
        meta.update(member=MOL_MEMBER, split_counts=splits, subset="train")
        for i, r in enumerate(records):
            if r["metadata"]["split"] != "train":
                continue
            if r["metadata"]["task"] != "description-guided molecule design":
                raise ValueError("Unexpected instruction task")
            yield str(i), r["output"], r["input"]
    else:
        raise ValueError("Unknown paired source")


def molecule(smi):
    try:
        row = convert(smi.strip())
        if isinstance(row, dict):
            # Deny filtering must use precisely the graph that training will see.
            if Chem.MolToInchiKey(Chem.MolFromSmiles(row["smiles"])) != row["inchikey"]:
                return "canonical_key_changed"
        return row
    except (RecursionError, TypeError, ValueError, RuntimeError, OverflowError, sf.DecoderError):
        return "conversion_failed"


def pair(record):
    name, (row_id, value, text) = record
    cleaned = description(text)
    if cleaned is None:
        return "trivial_description"
    if name == "mol_instructions":
        try:
            if "".join(sf.split_selfies(value)) != value:
                return "malformed_selfies"
            value = sf.decoder(value)
        except (ValueError, RuntimeError, IndexError, KeyError, OverflowError, RecursionError, sf.DecoderError):
            return "malformed_selfies"
    row = molecule(value)
    if isinstance(row, dict):
        # These sources have no PubChem CID field: use a namespaced row ID, never infer a CID.
        row.update(source="pubchem", origin=name, cid=f"{name}:{row_id}",
                   description=cleaned[1], quality=cleaned[0])
    return row


def richer(r):
    return r["quality"], len(r["description"].split())


def merge(unique, rows, splits, held_texts):
    """Deterministic first-wins quality ties, full-key dedup across *all* origins."""
    before, drops, count, replacements = len(unique), Counter(), 0, 0
    for row in rows:
        count += 1
        if isinstance(row, str):
            drops[row] += 1
            continue
        k = row["inchikey"]
        blocked = next((name for name, keys in splits.items() if k in keys), None)
        if blocked:
            drops["blocked_" + blocked] += 1
        elif normalize_text(row["description"]) in held_texts:
            drops["retention_caption"] += 1
        elif k in unique:
            drops["duplicate_key"] += 1
            if richer(row) > richer(unique[k]):
                unique[k] = row
                replacements += 1
        else:
            unique[k] = row
    gained = len(unique) - before
    if not count or count != sum(drops.values()) + gained:
        raise ValueError("Pair count mismatch")
    return dict(input_rows=count, drops=drops, added_keys=gained, richer_replacements=replacements)


def corpus(paths, base, train, retention, denied, pool, *, paired_cap=280000, cap=400000):
    blocked = dict(denied, train_no_leak={r["inchikey"] for r in train})
    held_texts = {normalize_text(r["description"]) for r in retention}
    unique = {r["inchikey"]: dict(r, source="pubchem", origin=BASE) for r in base}
    if len(unique) != len(base) or any(normalize_text(r["description"]) in held_texts for r in base):
        raise ValueError("Contaminated baseline")
    sources = {name: metadata(name) for name in SOURCES}
    for name in ("pubchem_sft", "mol_instructions"):
        meta = sources[name]
        stream = captions(name, paths[name], meta)
        records = pool.imap(pair, ((name, row) for row in stream), chunksize=96)
        meta.update(merge(unique, records, blocked, held_texts))
        emit(source=name, paired_unique=len(unique), filtering=meta)
    # Preserve every original identity even if another source offered a richer caption.
    paired = list(unique.values())
    initial = len(base)
    if len(paired) > paired_cap:
        paired = paired[:initial] + sorted(paired[initial:], key=richer, reverse=True)[:paired_cap-initial]
    if not len(base) <= len(paired) <= cap:
        raise ValueError("Invalid pair budget")
    summary = dict(base_keys=initial, passing_unique=len(unique), capped_pairs=len(unique)-len(paired),
                   chosen_by_origin=Counter(r["origin"] for r in paired), sources=sources)
    seen = {r["inchikey"] for r in paired}
    unpaired = [{k: r[k] for k in ("smiles", "selfies", "inchikey", "length")} for r in paired]
    rng = random.Random(42)
    for name in ("cid_smiles", "zinc"):
        drops, eligible, count = Counter(), [], 0
        for r in pool.imap(molecule, smiles_column(paths[name]), chunksize=96):
            count += 1
            if isinstance(r, str):
                drops[r] += 1
                continue
            k = r["inchikey"]
            hit = next((label for label, keys in blocked.items() if k in keys), None)
            if hit:
                drops["blocked_" + hit] += 1
            elif k in seen:
                drops["duplicate_key"] += 1
            else:
                seen.add(k)
                eligible.append(r)
        n = min(len(eligible), cap-len(unpaired))
        unpaired.extend(rng.sample(eligible, n))
        drops["cap"] = len(eligible)-n
        if not count or n + sum(drops.values()) != count:
            raise ValueError("Unlabeled count mismatch")
        sources[name].update(input_rows=count, drops=drops, added_keys=n)
        emit(source=name, unlabeled_unique=len(unpaired), filtering=sources[name])
    rng.shuffle(paired)
    rng.shuffle(unpaired)
    return paired, unpaired, summary


def audit(paired, unpaired, train, denied):
    if set(denied) != {"val", "test_rdkit", "pcdes", "retention"} or not all(denied.values()):
        raise ValueError("Incomplete deny blocklist")
    blocked = dict(denied, train_no_leak={r["inchikey"] for r in train})
    counts = dict(paired=check_keys(paired, blocked), unlabeled=check_keys(unpaired, blocked))
    if not {r["inchikey"] for r in paired} <= {r["inchikey"] for r in unpaired}:
        raise ValueError("Paired molecules missing from VAE training")
    return counts


def export(out, paired, unpaired, train, val, retention, denied, report):
    overlaps = audit(paired, unpaired, train, denied)
    deny = sorted(set.union(*denied.values()))
    tok = MoleculeTokenizer().fit(r["selfies"] for rows in (train, unpaired) for r in rows)
    lengths = [tok.tokenize(r["selfies"]) for r in val]
    eligible = [seq for seq in lengths if len(seq) <= 254]
    misses = [sum(t not in tok.token_to_id for t in seq) for seq in eligible]
    oov = dict(val_len256=len(eligible), rows=sum(bool(n) for n in misses), tokens=sum(misses),
               row_rate=sum(bool(n) for n in misses)/len(eligible), token_rate=sum(misses)/sum(map(len, eligible)))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        dest = Path(tmp)
        for filename, rows in ((PAIRS, paired), (UNLABELED, unpaired), ("retention.jsonl", retention)):
            with (dest / filename).open("w", encoding="utf-8") as stream:
                for r in rows:
                    stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        tok.save(dest / VOCAB)
        (dest / "deny_keys.json").write_text(json.dumps(deny) + "\n")
        report.update(sha256={f: digest(dest / f) for f in OUTPUTS}, paired_count=len(paired),
                      unlabeled_count=len(unpaired), overlap=overlaps, vocab_size=tok.vocab_size,
                      vocab_fit=dict(train_no_leak=len(train), unlabeled=len(unpaired)), oov=oov,
                      deny_counts=dict({k: len(v) for k, v in denied.items()}, union=len(deny)),
                      versions={p: version(p) for p in ("rdkit", "selfies")}, seed=42)
        (dest / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for filename in (*OUTPUTS, "manifest.json"):
            (dest / filename).replace(out / filename)
    return report


def smoke():
    from io import BytesIO
    from zipfile import ZIP_DEFLATED
    from multiprocessing.pool import ThreadPool

    def tiny(s):
        return dict(convert(s), description="A small molecule described by " + s, cid=s, quality=6)

    train, val, retention = [tiny("CC")], [tiny("CN")], [tiny("CO")]
    denied = {k: {convert(v)["inchikey"]} for k, v in
              dict(val="CN", test_rdkit="CCO", pcdes="CF", retention="CO").items()}
    desc = "This example contains a small linear chain of three carbon atoms."
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
        out = Path(tmp)
        paths = {name: out / name for name in SOURCES}
        paths["pubchem_sft"].write_text(json.dumps({s: [["Please describe this molecule", desc]]
                                                    for s in ("CCC", "OCC", "CC", "CO", "CF", "CN")}))
        buf = BytesIO()
        with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
            z.writestr(MOL_MEMBER, json.dumps([
                dict(metadata=dict(split=split, task="description-guided molecule design"),
                     output=sf.encoder(smi), input=desc + " It has no rings.")
                for split, smi in (("train", "CCC"), ("test", "CCN"))]))
        paths["mol_instructions"].write_bytes(buf.getvalue())
        paths["cid_smiles"].write_text("SMILES\nCN\nCCC\nCCCl\n")
        paths["zinc"].write_text("smiles\nCF\nCCCC\n")
        with ThreadPool(2) as pool:
            rows, extra, meta = corpus(paths, [tiny("C")], train, retention, denied, pool)
        report = export(out, rows, extra, train, val, retention, denied, meta)
        assert {r["smiles"] for r in rows} == {"C", "CCC"}
        assert {r["smiles"] for r in extra} == {"C", "CCC", "CCCl", "CCCC"}
        assert report["chosen_by_origin"] == {BASE: 1, "mol_instructions": 1}
        assert report["oov"]["rows"] == 1
        assert all(digest(out / k) == sha for k, sha in report["sha256"].items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--fetch-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        return smoke()
    root, out = workspace()
    if (out / "manifest.json").exists():
        old = json.loads((out / "manifest.json").read_bytes())
        if any(old["sha256"][f] != digest(out / f) for f in OUTPUTS):
            raise ValueError("M7 corpus output changed")
        emit(reused=old)
        return
    paths = fetch(out)
    if args.fetch_only:
        return
    train, val, base, retention, denied, provenance = identities(root)
    emit(stage="identity_audit", base=len(base), deny_counts={k: len(v) for k, v in denied.items()})
    with get_context("fork").Pool(args.workers) as pool:
        pairs, extra, report = corpus(paths, base, train, retention, denied, pool)
    report["provenance"] = provenance
    emit(corpus=export(out, pairs, extra, train, val, retention, denied, report))


if __name__ == "__main__":
    main()
