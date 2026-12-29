"""PCDes: sealed ChEBI rules, independent frozen retrieval, one paired test slice."""
import argparse
from collections import Counter
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import tempfile
import time

import torch

import prepare_unlabeled_smiles as m1
from eval_hybrid import choose, decode
from eval_onmanifold_rerank import metrics
from m5_beams import FIXED, M4_REPORT
from prepare_pubchemstm import CLEAN, STRUCTURES
from select_stage1 import encoder
from stage2_data import encode
from stage3 import Stage3, emit, read_pt, vae
from train_align import Alignment, features, retrieval
from train_hybrid_decoder import Hybrid


# KV-PLM's SciBERT preprocessing indexes the same lines in these files.
# Use the whole released paragraph per molecule, NOT the sentence-choice task.
REVISION = "83f6292f559fef4a17e179c9611c8e84a9d31905"
BASE = f"https://raw.githubusercontent.com/thunlp/KV-PLM/{REVISION}/Ret/"
SMILES, TEXT = "align_smiles.txt", "align_des_filt3.txt"
START, STOP = 12000, 15000
# Content-Length of the pinned raw GitHub objects; ETags are NOT SHA-256.
SOURCE_BYTES = {SMILES: 862113, TEXT: 8895026}
SOURCE_SHA256 = {
    SMILES: "d3005854be3543e6f5ffa6c746edb8c3d70ee9c5b808f20eafd663430fb92c96",
    TEXT: "657ec6a31c06222e426c8d601160a97d27636189f72fa4c10d78b15ee6bdbdca",
}
M1_UNLABELED_SHA = "296d46b05add8909b9d6a2cbe57dfba45e8ec8f36284201cbda365af7bf120b7"


def download(url, path, expected=None):
    """Fetch atomically; refuse to adopt a partial or changed source."""
    import requests

    if not path.exists() or not expected:
        for attempt in range(4):
            try:
                response = requests.get(url, timeout=(15, 90))
                response.raise_for_status()
                if (response.content.count(b"\n") < STOP - 1 or
                        (path.name in SOURCE_BYTES and len(response.content) != SOURCE_BYTES[path.name])):
                    raise ValueError("Truncated source: " + url)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(response.content)
                if expected and vae.digest(tmp) != expected:
                    raise ValueError("Unexpected source SHA-256: " + url)
                tmp.replace(path)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    sha = vae.digest(path)
    if expected and sha != expected:
        raise ValueError("Changed source: " + str(path))
    return sha


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != value:
            raise ValueError(f"Changed locked PCDes protocol: {path.name}")
    else:
        vae.write_json(path, value)
    return vae.digest(path)


def fetch(folder):
    lock = folder / "sources.json"
    sources = {}
    for name in (SMILES, TEXT):
        url = BASE + name
        sha = download(url, folder / name, SOURCE_SHA256[name])
        sources[name] = dict(url=url, sha256=sha)
    freeze(lock, sources)
    emit(pcdes_sources=sources)
    return sources


def test_pairs(folder):
    # readlines(), not splitlines() or filtering blanks: removing even a single
    # empty row would shift every subsequent pair and the official test boundary.
    def lines(name):
        with (folder / name).open(encoding="utf-8-sig") as stream:
            return stream.readlines()

    smiles, text = lines(SMILES), lines(TEXT)
    if min(len(smiles), len(text)) < STOP:
        raise ValueError("Missing official PCDes test rows")
    return [(i, smiles[i].strip(), text[i].strip()) for i in range(START, STOP)]


def replay_union(root, path, union, excluded, workers):
    """restore_m4.sh restores M1 metadata, not molecules. Rebuild in isolation."""
    rng = random.Random(union["seed"])
    seen, chosen = set(), []
    with get_context("spawn").Pool(workers) as pool:
        for name in ("pubchemstm", "zinc"):
            meta = union["sources"][name]
            source = root / "data/pubchemstm/raw/CID2SMILES.csv"
            if name != "pubchemstm" or not source.is_file():
                source = path.parent / (name + ".csv")
                url = STRUCTURES if name == "pubchemstm" else m1.SOURCES[name]
                download(url, source, meta["sha256"])
            if vae.digest(source) != meta["sha256"]:
                raise ValueError(f"Changed M1 source: {name}")
            counts = Counter()
            rows = pool.imap(m1.convert, m1.smiles_column(source), chunksize=64)
            groups = m1.collect(rows, excluded, seen, counts)
            if counts != meta["counts"]:
                raise ValueError(f"M1 filtering drift: {name} {counts}")
            chosen.extend(m1.select(groups, meta["selected"], rng))
            del groups
    rng.shuffle(chosen)
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        for row in chosen:
            f.write(json.dumps(row) + "\n")
    if vae.digest(tmp) != union["sha256"]:
        raise ValueError("Replayed Stage-1 union does not match the training bytes")
    tmp.replace(path)


def reference_sets(root, folder, workers):
    runs = root / "runs"
    report = json.loads((runs / "stage1_vae_v2/metrics.json").read_text())
    union = report["data"]["cache"]["union"]
    if (union["sha256"] != M1_UNLABELED_SHA
            or report["bests"]["A"]["sha256"] != vae.digest(root / "checkpoints/stage1_vae_v2/best_a.pt")):
        raise ValueError("Expected frozen M1 Phase A")
    vocab = root / "data/stage1_unlabeled" / vae.VOCAB
    if vae.digest(vocab) != union["vocab_sha256"]:
        raise ValueError("Changed Stage-1 vocabulary")
    hashes = dict(union["split_sha256"], vocab=union["vocab_sha256"])
    keys = {}
    for name in vae.SPLITS:
        path = root / "data/chebi20" / name
        if vae.digest(path) != hashes[name]:
            raise ValueError(f"Changed ChEBI split: {name}")
        keys[name] = {r["inchikey"] for r in vae.read_rows(path)}
    extra = vocab.parent / vae.UNLABELED
    if not extra.exists():
        extra = folder / vae.UNLABELED
        if not extra.exists():
            replay_union(root, extra, union, set.union(*keys.values()), workers)
    if vae.digest(extra) != union["sha256"]:
        raise ValueError("Changed M1 unlabeled structures")
    unlabeled = {r["inchikey"] for r in vae.read_rows(extra)}
    # The first M1 epoch used the complete pool before the throughput cap.
    if len(unlabeled) != union["rows"] or report["history"][0]["samples"] != union["rows"] + 2*26015:
        raise ValueError("Unexpected Stage-1 exposure")
    pub = root / "data/pubchemstm" / CLEAN
    meta = json.loads((runs / "stage5_align_v2/metrics.json").read_text())["pubchemstm"]
    if vae.digest(pub) != meta["sha256"]:
        raise ValueError("Changed PubChemSTM structures")
    keys[CLEAN] = {r["inchikey"] for r in vae.read_rows(pub)}
    if len(keys[CLEAN]) != meta["count"] or any(not k or not all(k) for k in keys.values()):
        raise ValueError("Invalid reference InChIKeys")
    hashes.update(pubchemstm=meta["sha256"], unlabeled=union["sha256"])
    emit(reference_counts={k: len(v) for k, v in keys.items()}, stage1=len(unlabeled),
         stage1_sha256=union["sha256"])
    return keys, unlabeled, hashes


def select_rows(pairs, tok, limit, keys, unlabeled):
    """Count source overlaps independently, then apply ordered exclusion filters."""
    rows, seen = [], set()
    drops, overlaps = Counter(), Counter(dict.fromkeys(keys, 0))
    for i, smiles, text in pairs:
        row = m1.convert(smiles)
        if isinstance(row, str):
            drops[row] += 1
            continue
        key = row["inchikey"]
        matches = [name for name, existing in keys.items() if key in existing]
        overlaps.update(matches)
        if matches:
            drops["overlap"] += 1
            continue
        if not text.strip():
            drops["empty_text"] += 1
            continue
        tokens = tok.tokenize(row["selfies"])
        if len(tokens) + 2 > limit:
            drops["overflow"] += 1
            continue
        if "".join(tokens) != row["selfies"] or any(t not in tok.token_to_id for t in tokens):
            drops["oov"] += 1
            continue
        if key in seen:
            drops["duplicate_key"] += 1
            continue
        seen.add(key)
        rows.append(dict(row, index=i, description=text, seen_m1=key in unlabeled))
    if not rows or len(rows) + sum(drops.values()) != len(pairs):
        raise ValueError(f"No eligible PCDes test slice or inconsistent counts: {drops}")
    eligible = len(rows)
    exposed = sum(r["seen_m1"] for r in rows)
    if eligible > 1500:
        rows = rows[:1000]
    strict = [r for r in rows if not r["seen_m1"]]
    overlap = m1.check_keys(rows, keys)
    strict_overlap = m1.check_keys(strict, dict(keys, stage1=unlabeled))
    audit = dict(input=len(pairs), drops=dict(drops), matching_rows=dict(overlaps), eligible=eligible,
                 capped=eligible-len(rows), selected=len(rows), overlap=overlap,
                 eligible_stage1_overlap=exposed, stage1_overlap=len(rows)-len(strict), all_disjoint=len(strict),
                 strict_overlap=strict_overlap, duplicate_texts=len(rows)-len({r["description"] for r in rows}))
    return rows, audit


def load_m4(data):
    h = Hybrid(data)
    if not data.smoke:
        path = data.root / "runs/stage4_eval/metrics.json"
        if vae.digest(path) != M4_REPORT:
            raise ValueError("Changed M4-B validation archive")
        report = json.loads(path.read_text())
        best, lock = h.save / "best.pt", report["val_512"]
        if (not vae.digest(best) == report["best_sha256"] == lock["best_sha256"]
                or lock["weights"] != FIXED or report["source"] != h.source):
            raise ValueError("Changed M4-B hybrid or validation lock")
        state = read_pt(best)
        if (state["extra"]["source"] != h.source or state["epoch"] != report["best_epoch"]
                or state["config"] != data.cfg):
            raise ValueError("Wrong M4-B state")
        h.net.load_state_dict(state["model"])
    h.net.eval().requires_grad_(False)
    return h


def predict(h, version, prompts, weights):
    # h.align.text shares the *adapted* hybrid tower. Only a separate frozen
    # aligner may provide e_text for retrieval, MLP priors and beam scoring.
    data = h.data
    align = Alignment(data).eval().requires_grad_(False)
    if not data.smoke:
        align.load_state_dict(read_pt(data.stage2)["model"])
    tokens = align.tokenize([dict(description=p) for p in prompts])
    n = len(tokens)
    dummy = torch.zeros(n, data.cfg["alignment"]["chem_in_dim"])
    text = torch.cat([f["e_text"] for f in features(align, data, tokens, dummy)])
    device_text = text.to(data.device)
    ds = dict(tokens=tokens, text=device_text, prior=h.predict(device_text))
    if version == "v1":
        results = dict(m4b=choose(decode(h, ds, n, 8), weights))
    else:
        greedy = choose(decode(h, ds, n, 1))
        beams = decode(h, ds, n, 10)
        results = dict(greedy=greedy, beam10_raw=choose(beams), beam10_weighted=choose(beams, weights))
    return results, text, align.project


def evaluate(rows, v1, v2, weights):
    prompts = [r["description"] for r in rows]
    predictions, towers = {}, {}
    for name, hybrid, rule in (("v1", v1, FIXED), ("v2", v2, weights)):
        selected, text, project = predict(hybrid, name, prompts, rule)
        predictions.update(selected)
        towers[name] = text, project
        emit(pcdes_decoded=name, count=len(rows))

    # Gold structures are encoded only now, after all four predictions are fixed.
    data = v1.data
    ids, _ = vae.encode_rows(data.tok, rows, [], data.cfg["data"]["max_mol_len"])
    if len(ids) != len(rows):
        raise ValueError("PCDes retrieval truncation")
    model = encoder(data.tok, data.cfg, data.device, data.vae_path)
    mu = encode(model, [t for t, _ in ids], data.device, data.amp)
    z = ((mu.to(data.device) - data.mean) / data.std).half().cpu()
    del model
    vectors = {k: (text, torch.cat([f["e_mol"] for f in features(project, data, None, z)]))
               for k, (text, project) in towers.items()}

    def score(index):
        if not index:
            return dict(count=0, generation={}, retrieval={})
        refs = [rows[i]["smiles"] for i in index]
        scores = {k: metrics(data, [pred[i] for i in index], refs, cos[index], full=True)
                  for k, (pred, cos) in predictions.items()}
        recalls = {k: retrieval(t[index], m[index]) for k, (t, m) in vectors.items()} if len(index) > 1 else {}
        return dict(count=len(index), generation=scores, retrieval=recalls)

    paired = score(list(range(len(rows))))
    strict = [i for i, row in enumerate(rows) if not row["seen_m1"]]
    return dict(paired_disjoint=paired, all_disjoint=paired if len(strict) == len(rows) else score(strict))


def prepare(root, workers):
    folder = root / "data/pcdes"
    folder.mkdir(parents=True, exist_ok=True)
    sources = fetch(folder)
    keys, unlabeled, hashes = reference_sets(root, folder, workers)
    return sources, keys, unlabeled, hashes


def run(root, workers=2, *, smoke=False):
    from train_hybrid_v2 import RUN

    out = root / "runs" / RUN / "pcdes_zeroshot.json"
    guard = out.with_suffix(".lock")
    guard.touch(exist_ok=False)
    try:
        return _run(root, out, workers, smoke)
    finally:
        guard.unlink()


@torch.no_grad()
def _run(root, out, workers, smoke):
    from eval_hybrid_v2 import load_locked
    from train_hybrid_v2 import DataV2

    if out.exists():
        raise FileExistsError("PCDes already evaluated; read pcdes_zeroshot.json")
    v2, report, weights = load_locked(DataV2(root, smoke))
    v1 = load_m4(Stage3(root, smoke))
    folder = root / "data/pcdes"
    if smoke:
        sources, hashes, keys = {}, {}, {"train": set()}
        pairs = [(i, s, "synthetic " + s) for i, s in enumerate(("C", "N", "CCC", "CCCC"))]
        unlabeled = {m1.convert("C")["inchikey"]}
    else:
        sources, keys, unlabeled, hashes = prepare(root, workers)
        pairs = test_pairs(folder)
    rows, audit = select_rows(pairs, v1.data.tok, v1.c["max_mol_len"], keys, unlabeled)
    protocol = dict(sources=sources, split_definition=BASE + "sci_preprocess.py", test_range=[START, STOP],
                    unit="whole released paragraph", selection="source order; first 1000 if eligible > 1500",
                    exclusions_sha256=hashes, audit=audit, m4_report_sha256=M4_REPORT if not smoke else None,
                    best_sha256=report["best_sha256"], metrics_sha256=vae.digest(v2.report),
                    weights_sha256=report["weights_sha256"], weights=dict(v1=FIXED, v2=weights),
                    novelty_reference="ChEBI-20 train_no_leak", retuned=False, smoke=smoke)
    manifest = dict(protocol, selected_indices=[r["index"] for r in rows],
                    all_disjoint_indices=[r["index"] for r in rows if not r["seen_m1"]])
    manifest_path = folder / "manifest.json"
    digest = freeze(manifest_path, manifest)
    emit(pcdes_audit=audit, manifest_sha256=digest)
    results = evaluate(rows, v1, v2, weights)
    if (vae.digest(v2.report) != protocol["metrics_sha256"] or vae.digest(manifest_path) != digest
            or vae.digest(v2.report.with_name("weights.json")) != protocol["weights_sha256"]):
        raise ValueError("Changed PCDes inputs during scoring")
    if out.exists():
        raise FileExistsError(out)
    result = dict(protocol, manifest_sha256=digest, **results)
    vae.write_json(out, result)
    emit(**results, pcdes_sha256=vae.digest(out))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--smoke-test", action="store_true")
    flags.add_argument("--prepare-stage1", action="store_true",
                       help="Stage source bytes and verify/recreate the M1 exclusion set only")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        from eval_hybrid_v2 import run as score_chebi
        from train_hybrid_v2 import DataV2, train

        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            root = Path(tmp)
            data = DataV2(root, True)
            train(data)
            score_chebi(data)
            result = run(root, smoke=True)
            assert result["paired_disjoint"]["count"] == 4 and result["all_disjoint"]["count"] == 3
            assert result["paired_disjoint"]["generation"]["m4b"]["count"] == 4
            assert set(result["all_disjoint"]["retrieval"]) == {"v1", "v2"}
            try:
                run(root, smoke=True)
            except FileExistsError:
                return
            raise AssertionError("Repeated PCDes test allowed")
    root = Path(os.environ["WORK_ROOT"]).resolve()
    if (not Path("/content").is_dir() or Path("/content") not in root.parents
            or not (root / "data/pcdes").resolve().is_relative_to(root)):
        parser.error("Run PCDes only on Colab /content; use --smoke-test locally")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.prepare_stage1:
        prepare(root, args.workers)
    else:
        run(root, args.workers)


if __name__ == "__main__":
    main()
