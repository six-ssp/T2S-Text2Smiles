"""Two fixed Deep reruns and one sealed Beam-10 bank. Not end-to-end OOF."""
import argparse
from collections import Counter
from copy import deepcopy
import gc
import json
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile

import torch

from m6_fold_bank import _check, digest_json, generate_bank
from m7_groups import eligible_oof, RUN
from stage2_data import atomic_save
from stage3 import emit, read_pt, vae
from train_hybrid_v4_clean import Clean, SCOPE, data_v4, fit, fold_of
from t2s.models.verifier import TinyTokenizer


def sample(rows, eligible, n):
    folds = {f: [] for f in "AB"}
    for i in eligible:
        folds[fold_of(rows[i]["inchikey"])].append(i)
    for label, indices in folds.items():
        indices.sort(key=lambda i: digest_json(["M7-2", 42, rows[i]["inchikey"]]))
        if len(indices) < n:
            raise ValueError("Insufficient eligible anchors in " + label)
        del indices[n:]
    if len({rows[i]["inchikey"] for ids in folds.values() for i in ids}) != 2*n:
        raise ValueError("Duplicate sampled identity")
    return folds


def one(data, held, indices, workers, auto):
    h = Clean(data, held)
    update = {data.train[i]["inchikey"] for i in h.train_ids}
    rows = [data.train[i] for i in indices]
    if update & {r["inchikey"] for r in rows} or any(fold_of(r["inchikey"]) != held for r in rows):
        raise ValueError("Deep-stage fold overlap")
    ema, progress = fit(h, auto=auto)
    tok = h.align.tokenize([dict(description=r["description"]) for r in rows])
    folder = data.root / RUN
    meta = dict(held=held, source=h.source, width=10, alpha=.6, config_sha256=digest_json(data.cfg),
                epoch=progress["epoch"], slots=1280, global_step=progress["global_step"],
                latest_sha256=vae.digest(h.save/"latest.pt"), tokens_sha256=digest_json(tok),
                indices_sha256=digest_json(indices), overlap=0)
    with torch.no_grad():
        bank = generate_bank(h, ema, dict(tokens=tok), len(rows), beam=10, drop=True,
                             progress=folder/f"progress_{held}.json", identity=meta,
                             workers=workers, slots=meta["slots"])
    # These outcomes are descriptive; no threshold or sample replacement.
    meta.update(count=len(rows), seconds=bank["decode_seconds"],
                top1=sum(r["smiles"] == g[0] for r, g in zip(rows, bank["groups"], strict=True)),
                natural_hits=sum(r["smiles"] in g for r, g in zip(rows, bank["groups"], strict=True)))
    emit(run=h.run, held=held, top1=meta["top1"], natural_hits=meta["natural_hits"], count=len(rows))
    return bank, meta


def mine(root, workers=None, *, auto=False, smoke=False):
    folder = root/RUN
    folder.mkdir(parents=True, exist_ok=True)
    path, seal = folder/"deep_oof_beams.pt", folder/"deep_oof_seal.json"
    if seal.exists():
        report = json.loads(seal.read_bytes())
        if not auto or report["bank_sha256"] != vae.digest(path) or report["scope"] != SCOPE:
            raise ValueError("Unexpected existing Deep-stage OOF bank")
        return report
    data = data_v4(root, smoke)
    cfg = deepcopy(data.cfg)
    if smoke:
        data.train[0], data.rows["external"][0] = data.rows["external"][0], data.train[0]
    eligible = eligible_oof(root, data.train, data.rows["external"], TinyTokenizer() if smoke else None,
                            workers=workers)
    quota = 1 if smoke else 3072
    chosen = sample(data.train, eligible, quota)
    counts = Counter(fold_of(r["inchikey"]) for r in data.train)
    emit(run="stage7_verifier_v2", fold_counts=counts, eligible=len(eligible), sample_each=quota, scope=SCOPE)
    pieces, sources = [], {}
    for held, indices in chosen.items():
        data.cfg = deepcopy(cfg)
        vae.set_seed(data.cfg["project"]["seed"])
        part, sources[held] = one(data, held, indices, workers, auto)
        pieces.append(part)
        gc.collect()
        if not smoke:
            torch.cuda.empty_cache()
    ids = chosen["A"] + chosen["B"]
    bank = {key: torch.cat([part[key] for part in pieces]) for key, x in pieces[0].items()
            if isinstance(x, torch.Tensor)}
    bank.update(groups=[g for part in pieces for g in part["groups"]],
                folds=["A"]*quota+["B"]*quota, indices=ids, cids=[data.train[i]["cid"] for i in ids],
                identity=dict(scope=SCOPE, teachers=sources, alpha=.6, width=10))
    _check(bank, len(ids), 10, .6)
    atomic_save(bank, path)
    _check(read_pt(path), len(ids), 10, .6)
    report = dict(scope=SCOPE, bank_sha256=vae.digest(path), teachers=sources, fold_counts=counts,
                  count=len(ids), eligible=len(eligible), width=10, valid=int(bank["valid"].sum()),
                  unique_valid=sum(len(set(g)-{""}) for g in bank["groups"]),
                  top1=sum(t["top1"] for t in sources.values()),
                  natural_hits=sum(t["natural_hits"] for t in sources.values()))
    vae.write_json(seal, report)
    emit(run="stage7_verifier_v2", bank_sha256=report["bank_sha256"], count=len(ids),
         natural_hits=report["natural_hits"], top1=report["top1"])
    return report


def smoke(root):
    from train_hybrid_v4 import train
    train(data_v4(root, True))
    report = mine(root, smoke=True)
    assert report["count"] == 2 and report == mine(root, smoke=True, auto=True)
    assert all(x["global_step"] == 2 for x in report["teachers"].values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--workers", type=int, default=32, choices=range(1, 49))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke(Path(tmp))
    else:
        import fcntl
        os.environ["HF_HUB_OFFLINE"] = "1"
        root = Path(os.environ["WORK_ROOT"])
        (root/RUN).mkdir(parents=True, exist_ok=True)
        with (root/RUN/"mine.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with get_context("fork").Pool(args.workers) as pool:
                mine(root, pool, auto=args.auto_resume)
