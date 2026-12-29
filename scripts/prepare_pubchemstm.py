"""Join the authors' PubChemSTM structures to contemporary PubChem Record Descriptions.

The authors distribute structures, not descriptions. Reconstruct their raw-text
join via PUG View (preprocessing/PubChemSTM/step_01_description_extraction.py).
This is not claimed to reproduce the exact May 2022 snapshot.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
from importlib.metadata import version
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import tempfile
import time


REVISION = "ff2de71fa6bb0533d5e740db6d88a0442a0d38e8"
STRUCTURES = ("https://huggingface.co/datasets/chao1224/MoleculeSTM/resolve/"
              f"{REVISION}/PubChemSTM_data/raw/CID2SMILES.csv")
CSV_SHA256 = "47fbf2cf60b515baec2a97c689742f79da1d62ca617992ce775cd0d13eb180e3"
DESCRIPTIONS = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/annotations/heading/json"
                "?heading_type=Compound&heading=Record+Description&page=")
CLEAN = "pubchemstm_clean.jsonl"
CAP = 120_000


def page_info(raw, page, total):
    result = json.loads(raw)["Annotations"]
    n = int(result["TotalPages"])
    if (int(result["Page"]) != page or n < page or (total and n != total)
            or not isinstance(result.get("Annotation"), list) or not result["Annotation"]):
        raise ValueError(f"Inconsistent PubChem page {page}; expected {total}, found {n}")
    return n


def fetch(raw):
    """Resume a partial fetch. Validate before publishing each page; never skip failed pages."""
    import requests

    raw.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers.update({"User-Agent": "T2S-PubChemSTM/1.0 (research)"})

        def get(path, url, validate, compressed=False):
            if path.is_file():
                buf = path.read_bytes()
                return validate(gzip.decompress(buf) if compressed else buf)
            for i in range(7):
                # Sequential; even fast responses stay below the PubChem 5 req/s cap.
                time.sleep(.26 if not i else min(60, 2 ** i))
                try:
                    resp = session.get(url, timeout=(15, 100))
                    resp.raise_for_status()
                    info = validate(resp.content)
                except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
                    print(f"retry {path.name} attempt={i+1}: {type(exc).__name__}", flush=True)
                    if i == 6:
                        raise
                    continue
                stage = path.with_suffix(".tmp")
                stage.write_bytes(gzip.compress(resp.content, compresslevel=1, mtime=0)
                                  if compressed else resp.content)
                stage.replace(path)
                return info

        def check_csv(buf):
            if hashlib.sha256(buf).hexdigest() != CSV_SHA256:
                raise ValueError("CID2SMILES.csv SHA-256 mismatch")

        get(raw / "CID2SMILES.csv", STRUCTURES, check_csv)
        print("Verified PubChemSTM CID2SMILES.csv", CSV_SHA256, flush=True)
        page, total = 1, None
        while not total or page <= total:
            total = get(raw / f"{page}.json.gz", DESCRIPTIONS + str(page),
                        lambda data: page_info(data, page, total), compressed=True)
            if page in (1, total) or not page % 10:
                print(f"PubChem Record Description page={page}/{total}", flush=True)
            page += 1
    return total


def description(text):
    """Prefer diverse words and up to four sentences, not repeated boilerplate."""
    text = " ".join(text.split())
    words = text.split()
    if len(words) > 160:
        last = max((i for i in range(80, 161) if words[i-1].endswith((".", "!", "?"))),
                   default=160)
        words = words[:last]
        text = " ".join(words)
    if len(words) < 6 or re.search(
            r"\b(no (?:further )?(?:data|description|information) (?:is |was )?"
            r"(?:available|provided|found)|description (?:is )?(?:unknown|unavailable))\b",
            text, flags=re.I):
        return None
    distinct = len({w.lower() for w in words if any(c.isalpha() for c in w)})
    if distinct < 4:
        return None
    score = distinct + 8 * min(3, len(re.findall(r"[.!?] ", text)))
    return score, text


def pairs(raw, total):
    counts = Counter()
    structures = {}
    with (raw / "CID2SMILES.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            counts["csv_rows"] += 1
            cid, smiles = row["CID"].strip(), row["SMILES"].strip()
            if not cid.isdigit() or (cid in structures and structures[cid] != smiles):
                raise ValueError("Ambiguous PubChemSTM CID")
            structures[cid] = smiles
    counts["csv_cids"] = len(structures)
    best, digest = {}, hashlib.sha256()
    for page in range(1, total + 1):
        with gzip.open(raw / f"{page}.json.gz") as file:
            buf = file.read()
        digest.update(buf)
        for record in json.loads(buf)["Annotations"]["Annotation"]:
            counts["annotations"] += 1
            cids = record.get("LinkedRecords", {}).get("CID", [])
            # As in MoleculeSTM, use the first linked compound, not a name lookup.
            if not cids or str(cids[0]) not in structures:
                continue
            counts["matched_annotations"] += 1
            cid = str(cids[0])
            for item in record.get("Data", []):
                for part in item.get("Value", {}).get("StringWithMarkup", []):
                    counts["text_fragments"] += 1
                    result = description(part.get("String", ""))
                    if result is None:
                        counts["trivial_text"] += 1
                    elif cid not in best or result > best[cid]:
                        best[cid] = result
    counts["paired_cids"] = len(best)
    counts["missing_or_trivial_text"] = len(structures) - len(best)
    print("CID join:", counts, flush=True)
    return [(cid, structures[cid], *score_text) for cid, score_text in best.items()], counts, digest.hexdigest()


def select(candidates, reference, cap):
    """Match the four M1 length bins to eligible train_no_leak, backfill by quality."""
    def bucket(n):
        return min(3, (n - 1) // 40)

    counts = Counter(map(bucket, reference))
    limit = min(cap, len(candidates))
    quotas = [limit * counts[k] // len(reference) for k in range(4)]
    ranked = sorted(candidates, key=lambda r: (-r["quality"], int(r["cid"])))
    chosen, reserve = [], []
    for row in ranked:
        k = bucket(row["length"])
        if quotas[k] > 0:
            chosen.append(row)
            quotas[k] -= 1
        else:
            reserve.append(row)
    chosen.extend(reserve[:limit-len(chosen)])
    return chosen, dict(train_bins=counts, selected_bins=Counter(bucket(r["length"]) for r in chosen),
                        bin_upper_bounds=[40, 80, 120, 254])


def clean(data, splits, joined, workers, cap=CAP):
    from prepare_unlabeled_smiles import check_keys, convert

    keys = {n: {r["inchikey"] for r in rows} for n, rows in splits.items()}
    cids = {n: {r["cid"] for r in rows} for n, rows in splits.items()}
    blocked, excluded = set.union(*keys.values()), set.union(*cids.values())
    unique, drops = {}, Counter()
    matches = Counter(dict.fromkeys(keys, 0))
    smiles = (row[1] for row in joined)
    with get_context("spawn").Pool(workers) as pool:
        converted = pool.imap(convert, smiles, chunksize=64)
        for i, ((cid, _, quality, text), row) in enumerate(zip(joined, converted, strict=True), 1):
            if i % 10000 == 0:
                print(f"filtered={i}/{len(joined)} distinct={len(unique)}", flush=True)
            if isinstance(row, str):
                drops[row] += 1
                continue
            key = row["inchikey"]
            if key in blocked:
                drops["chebi_inchikey"] += 1
                matches.update(n for n in keys if key in keys[n])
                continue
            if cid in excluded:  # CSV can omit stereochemical detail.
                drops["chebi_cid_only"] += 1
                continue
            tokens = data.tok.tokenize(row["selfies"])
            if len(tokens) + 2 > data.limit:
                drops["overflow"] += 1
                continue
            if "".join(tokens) != row["selfies"] or any(t not in data.tok.token_to_id for t in tokens):
                drops["oov"] += 1
                continue
            if key in unique:
                drops["duplicate_key"] += 1
                old = unique[key]
                if (quality, -int(cid)) <= (old["quality"], -int(old["cid"])):
                    continue
            unique[key] = dict(row, cid=cid, description=text, quality=quality, length=len(tokens))
    if not unique or len(unique) + sum(drops.values()) != len(joined):
        raise ValueError(f"Invalid PubChemSTM counts: {len(unique)}, {drops}")
    reference = [len(r["ids"]) - 2 for r in data.train]
    kept, lengths = select(unique.values(), reference, cap)
    overlap = check_keys(kept, keys)
    cid_overlap = check_keys([dict(inchikey=r["cid"]) for r in kept], cids)
    report = dict(count=len(kept), eligible=len(unique), drops=drops, capped=len(unique)-len(kept),
                  matching_rows=matches, overlap=overlap, cid_overlap=cid_overlap, lengths=lengths,
                  multisentence=sum(bool(re.search(r"[.!?] ", r["description"])) for r in kept))
    print("PubChemSTM filters:", json.dumps(report), flush=True)
    return kept, report


def export(data, out, stats, rows, report):
    import torch
    from stage2_data import atomic_save, encode, normalize, read_pt, vae

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        corpus = Path(tmp) / CLEAN
        latents = Path(tmp) / "z_norm.pt"
        with corpus.open("w", encoding="utf8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        ids, _ = vae.encode_rows(data.tok, rows, [], data.limit)
        if len(ids) != len(rows):
            raise ValueError("Truncation detected")
        mu = encode(data.model(), [t for t, _ in ids], data.device, data.amp)
        z = normalize(mu, stats).half()
        cfg = data.cfg["chem_vae"]
        if z.shape != (len(rows), cfg["num_latents"], cfg["latent_dim"]) or not torch.isfinite(z).all():
            raise ValueError("Invalid standardized latent tensor")
        atomic_save(z, latents)
        if not torch.equal(read_pt(latents), z):
            raise ValueError("Latent disk mismatch")
        report.update(sha256=vae.digest(corpus), z_norm_sha256=vae.digest(latents),
                      shape=list(z.shape), dtype="float16", stage1_sha256=data.lock["sha256"])
        corpus.replace(out / corpus.name)
        latents.replace(out / latents.name)
        vae.write_json(out / "manifest.json", report)
    print("PubChemSTM:", json.dumps(report), flush=True)


def prepare(root, out, total, workers):
    from stage2_data import ChemicalData, read_pt, vae, verified

    m2 = json.loads((root / "runs/stage2_align/metrics.json").read_text())
    data = ChemicalData(root, m2["config"], False, export_only=True)
    path = root / "latent_cache/latent_stats.pt"
    if (data.lock["name"] != "best_a.pt" or data.limit != 256
            or vae.digest(path) != m2["cache"]["stats_sha256"]):
        raise ValueError("Expected locked Phase A EMA and M2 statistics")
    stats = read_pt(path)
    if stats["stage1_sha256"] != data.lock["sha256"] or stats["stage2_sha256"] != m2["best_sha256"]:
        raise ValueError("M2 statistics provenance mismatch")
    # Use the full splits, not data.train/data.val which exclude overlength rows.
    splits = {name: verified(data.folder, name) for name in vae.SPLITS}
    joined, counts, digest = pairs(out / "raw", total)
    rows, report = clean(data, splits, joined, workers)
    report.update(sources=dict(structures=STRUCTURES, structures_sha256=CSV_SHA256,
                               annotations=DESCRIPTIONS, pages=total, annotations_sha256=digest),
                  join=counts, stats_sha256=m2["cache"]["stats_sha256"],
                  vocab_sha256=vae.digest(root / "data/stage1_unlabeled" / vae.VOCAB),
                  split_sha256={n: vae.digest(data.folder / n) for n in splits},
                  versions={p: version(p) for p in ("rdkit", "selfies")})
    export(data, out, stats, rows, report)


def smoke():
    import torch
    from stage2_data import ChemicalData, read_pt, vae
    from prepare_unlabeled_smiles import convert

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
        out = Path(tmp)
        cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
        data = ChemicalData(out, cfg, True)
        stats = data.prepare()["stats"]
        lines = ["CO", "CN", "CC", "CCC", "CCCC", "CCl", "OCC", "CCO", "C" * 31, "N"]
        (out / "CID2SMILES.csv").write_text("CID,SMILES\n" + "".join(
            f"{i},{s}\n" for i, s in enumerate(lines, 1)))
        text = ["This is a synthetic example of a molecule."] * 10
        text[7] += " It also has another sentence."
        text[-1] = "No information is available on this molecule."
        records = [dict(LinkedRecords=dict(CID=[i]), Data=[dict(Value=dict(StringWithMarkup=[
            dict(String=t)]))]) for i, t in enumerate(text, 1)]
        buf = json.dumps(dict(Annotations=dict(Page=1, TotalPages=1, Annotation=records))).encode()
        (out / "1.json.gz").write_bytes(gzip.compress(buf))
        joined, counts, _ = pairs(out, page_info(buf, 1, None))
        assert counts["paired_cids"] == 9
        splits = {n: [dict(cid=str(20+i), inchikey=convert(lines[i])["inchikey"])]
                  for i, n in enumerate(vae.SPLITS)}
        splits[vae.TRAIN].append(dict(cid="5", inchikey=convert("C")["inchikey"]))
        rows, report = clean(data, splits, joined, 1)
        assert {r["cid"] for r in rows} == {"4", "8"}
        assert report["drops"] == dict(chebi_inchikey=3, chebi_cid_only=1, oov=1,
                                       duplicate_key=1, overflow=1)
        export(data, out, stats, rows, report)
        assert read_pt(out / "z_norm.pt").shape == (2, 4, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--fetch-only", action="store_true")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.smoke_test:
        smoke()
        return
    root = Path(os.environ["WORK_ROOT"]).resolve()
    out = (root / "data/pubchemstm").resolve()
    if not Path("/content").is_dir() or Path("/content") not in out.parents:
        parser.error("Run full preparation on Colab /content; use --smoke-test locally")
    total = fetch(out / "raw")
    if not args.fetch_only:
        prepare(root, out, total, args.workers)


if __name__ == "__main__":
    main()
