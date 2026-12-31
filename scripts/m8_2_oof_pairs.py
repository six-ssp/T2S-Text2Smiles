"""M8-2 Deep-stage OOF preferences. Broad already saw the ChEBI train pairs.

No held-out prompts: the only exclusion input is the pinned M7 deny-key union.
Beam progress stores original token sequences, not canonical re-encodings, so
the exact spelling the OOF policy got wrong receives the preference gradient.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import gc
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import random
import tempfile

import torch
from torch.nn import functional as F

from cache_latents_v3 import features
from m6_fold_bank import digest_json, generate_bank
from m6_verifier_data import INVALID, identity, variants
from stage2_data import atomic_save
from stage3 import emit, read_pt, vae
from train_hybrid_v4_clean import fold_of
from train_m8_grpo import space_cosines
from t2s.utils.chemistry import smiles_to_selfies
from t2s.utils.rl_rewards import WEIGHTS, canonical_candidate, score_canonical

RUN = "stage8_2_oof_pairs"
SFT = "stage8_2_dualspace_aug"
SCOPE = "Deep-stage OOF only; all ChEBI training prompts were eligible in Broad."


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


class TokenTrace:
    """Add actual spellings to M6's hashed Beam-K shards without changing M6."""
    def __init__(self, ema, limit, pad):
        self.ema, self.limit, self.pad = ema, limit, pad
        self.training = ema.training

    def decode_beam(self, *args, **kwargs):
        seq, lp, trace = self.ema.decode_beam(*args, **kwargs)
        trace["seq"] = F.pad(seq.short(), (0, self.limit - seq.size(-1)), value=self.pad)
        return seq, lp, trace


def select(item, *, tok, limit, denied, seed):
    """Take two highest-scoring admissible unique errors, then at most one edit."""
    index, row, group, sequences = item
    if row["inchikey"] in denied:
        raise ValueError("Invalid positive identity")
    gold, own, mol = identity(row["smiles"], row["inchikey"])
    # M0 admitted rows by SELFIES *encoding* success. Never give the gold
    # reward to a target whose decoded graph is not actually the audited one.
    if gold != row["smiles"] or canonical_candidate(tok.decode(row["ids"]), selfies=True) != gold:
        return [], Counter(non_roundtrip_gold=1)
    seen, chosen, stats = {gold}, [], Counter()

    def add(smi, ids, origin, rank=None):
        if not smi or smi in seen:
            return False
        try:
            name, key, _ = identity(smi)
        except INVALID:
            stats["invalid"] += 1
            return False
        if key in denied:
            stats["protected"] += 1
            return False
        if name in seen or key == own:
            stats["duplicate_or_gold"] += 1
            return False
        if (not 3 <= len(ids) <= limit or ids[0] != tok.bos_id or ids[-1] != tok.eos_id
                or tok.unk_id in ids or canonical_candidate(tok.decode(ids), selfies=True) != name):
            stats["invalid_sequence"] += 1
            return False
        seen.add(name)
        chosen.append(dict(index=index, gold_key=own, negative=ids, smiles=name, inchikey=key,
                           origin=origin, rank=rank))
        return True

    # generate_bank validates descending length-penalized LM order.
    for rank, (name, seq) in enumerate(zip(group, sequences, strict=True), 1):
        if name and name not in seen:
            if tok.eos_id not in seq:
                stats["unfinished"] += 1
                continue
            add(name, seq[:seq.index(tok.eos_id)+1], "oof", rank)
        if len(chosen) == 2:
            break
    if len(chosen) < 2:
        rng = random.Random(digest_json(["m8_2_edit", seed, own]))
        for family, name, edit in variants(mol, rng, stats, cue=True):
            if not (family == "chain" and abs(edit[0]) == 1
                    or family == "element" and edit[1] in (9, 17, 35)
                    or family == "stereo" and len(edit) == 1):
                continue
            sf = smiles_to_selfies(name)
            if sf and len(tok.tokenize(sf))+2 <= limit:
                if add(name, tok.encode(sf, max_len=limit), family):
                    break
    return chosen, stats


def reward(pair, gold, pos_cos, neg_cos):
    positive = score_canonical(gold, gold, pos_cos)["reward_total"]
    negative = score_canonical(pair["smiles"], gold, neg_cos)["reward_total"]
    return dict(pair, r_pos=positive, r_neg=negative, delta_r=max(positive-negative, .05),
                cos_pos=pos_cos, cos_neg=neg_cos)


def score_batch(h, text, rows, groups):
    # Run one frozen cosine call per chunk; a zero slot is also the historical
    # M8-1 convention for a graph the 256-token frozen VAE cannot reencode.
    graphs = [[r["smiles"], *(p["smiles"] for p in g), *([None]*(2-len(g)))]
              for r, g in zip(rows, groups, strict=True)]
    cos = space_cosines(h.data, h.teacher, graphs, text).tolist()
    return [reward(p, r["smiles"], c[0], c[j+1])
            for r, g, c in zip(rows, groups, cos, strict=True) for j, p in enumerate(g)]


def verify_fold(root, held, h, ema, progress):
    path = root/"checkpoints"/("stage8_2_oof_"+held)/"latest.pt"
    report = read(h.report)
    if (not report["training_complete"] or report["source"] != h.source
            or report["epoch"] != progress["epoch"] or report["global_step"] != progress["global_step"]
            or h.save/"latest.pt" != path or not h.data.smoke and progress["epoch"] != 18):
        raise ValueError("Incomplete fold or changed source")
    sha = digest(path)
    # Decode the verified persisted EMA, not potentially stale in-memory state.
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if (state["epoch"] != progress["epoch"] or state["global_step"] != progress["global_step"]
            or state["config"] != h.c or report["config"] != h.c
            or state["extra"]["source"] != h.source or sha != report.get("latest_sha256", sha)):
        raise ValueError("Fold checkpoint/metrics mismatch")
    ema.load_state_dict(state["ema"])
    ema.eval().requires_grad_(False)
    return sha


def one(root, held, smoke, workers, auto):
    from train_m8_2 import space, train

    folder = root/"runs"/RUN
    h, ema, progress = train(root, smoke=smoke, auto=auto, fold=held)
    sha = verify_fold(root, held, h, ema, progress)
    d, spec = h.data, h.c["oof"]
    indices, update = [], []
    for i, row in enumerate(d.train):
        (indices if fold_of(row["inchikey"]) == held else update).append(i)
    rows = [d.train[i] for i in indices]
    if (not rows or not update or update != list(h.train_ids)
            or {r["inchikey"] for r in rows} & {d.train[i]["inchikey"] for i in update}
            or any(r["inchikey"] in d.deny for r in d.train)):
        raise ValueError("Deep fold overlap or incomplete training complement")
    if not smoke:
        space(root, reserve_gib=2)
    n, limit, width = len(rows), h.c["max_mol_len"], spec["beam"]
    if spec["max_pairs"] != 2 or not smoke and (width != 16 or limit != 384 or d.limit != 256):
        raise ValueError("Wrong OOF mining configuration")
    ds = dict(tokens=h.dataset(rows)["tokens"])
    cursor = folder/f"fold_{held}.progress.json"
    meta = dict(held=held, count=n, update_rows=len(update), width=width, overlap=0,
                report_sha256=digest(h.report),
                epoch=progress["epoch"], global_step=progress["global_step"], latest_sha256=sha,
                alpha=h.c["length_penalty"], slots=spec["slots"], indices_sha256=digest_json(indices),
                tokens_sha256=digest_json(ds["tokens"]), update_sha256=digest_json(update),
                order_sha256=digest_json([(r["cid"], r["inchikey"]) for r in d.train]),
                deny_sha256=digest_json(sorted(d.deny)), source=h.source, config_sha256=digest_json(h.c))
    bank = generate_bank(h, TokenTrace(ema, limit, d.tok.pad_id), ds, n, beam=width,
                         progress=cursor, identity=meta, workers=workers, slots=spec["slots"])
    meta.update(cursor_sha256=digest(cursor), seconds=bank["decode_seconds"],
                natural_hits=sum(r["smiles"] in g for r, g in zip(rows, bank["groups"], strict=True)))
    # Frozen v4 tower, distinct from the co-trained generator's text encoder.
    if h.align.training or h.teacher.training:
        raise ValueError("OOF reward encoders must be in eval mode")
    text = torch.cat([chunk["e_text"] for chunk in features(h.align, d, ds["tokens"])])
    choose = partial(select, tok=d.tok, limit=limit, seed=h.c["seed"], denied=d.deny)
    pairs, stats, dist = [], Counter(), Counter()
    for start in range(0, n, 512):
        end = min(n, start+512)
        jobs = [(indices[j], rows[j], bank["groups"][j], bank["seq"][j].tolist())
                for j in range(start, end)]
        selected = workers.map(choose, jobs, 32) if workers else map(choose, jobs)
        groups = []
        for group, log in selected:
            stats.update(log)
            dist[str(len(group))] += 1
            groups.append(group)
        for i in range(0, len(groups), 64):
            j = min(i+64, len(groups))
            sl = slice(start+i, start+j)
            pairs.extend(score_batch(h, text[sl], rows[sl], groups[i:j]))
    protected = {p[field] for p in pairs for field in ("inchikey", "gold_key")} & d.deny
    if protected:
        raise ValueError("Protected key in OOF preferences")
    meta.update(pairs=len(pairs), by_count=dist, audit=stats, protected_overlap=len(protected))
    emit(run=RUN, held=held, prompts=n, total_pairs=len(pairs), by_count=dist)
    return pairs, meta


def check_pairs(pairs, report):
    folds = report["folds"]
    if (set(folds) != {"A", "B"} or folds["A"]["order_sha256"] != folds["B"]["order_sha256"]
            or folds["A"]["deny_sha256"] != folds["B"]["deny_sha256"]):
        raise ValueError("Changed OOF training universe")
    count = sum(f["count"] for f in folds.values())
    seen, origins = set(), Counter()
    for p in pairs:
        key = (p["index"], p["smiles"])
        if (key in seen or p["gold_key"] == p["inchikey"] or not 0 <= p["index"] < count
                or not 0 <= p["r_neg"] <= 1 or not 0 <= p["r_pos"] <= 1
                or p["delta_r"] != max(p["r_pos"]-p["r_neg"], .05)):
            raise ValueError("Corrupt OOF pair")
        seen.add(key)
        origins[p["origin"]] += 1
    if not pairs or max(Counter(p["index"] for p in pairs).values()) > 2:
        raise ValueError("Unexpected preference multiplicity")
    n = len(pairs)
    return dict(total_pairs=n, total_prompts=count, prompts_with_pairs=len({p["index"] for p in pairs}),
                origins=origins, oof_wrong_frac=origins["oof"]/n,
                mean_r_neg=math.fsum(p["r_neg"] for p in pairs)/n,
                mean_delta_r=math.fsum(p["delta_r"] for p in pairs)/n)


def load_pairs(root, smoke=False):
    folder = root/"runs"/RUN
    path, seal, bank = folder/"metrics.json", folder/"metrics.sha256", folder/"pairs.pt"
    if digest(path) != seal.read_text().strip():
        raise ValueError("OOF metrics seal changed")
    report = read(path)
    ckpt = root/"checkpoints"/SFT
    if (report["smoke"] != smoke or report["scope"] != SCOPE or not report["complete"]
            or report["zero_val_test_overlap"] != 0 or report["weights"] != WEIGHTS["tiered"]
            or digest(ckpt/"best.pt") != report["sft_sha256"]
            or digest(ckpt/"broad_best.pt") != report["broad_sha256"]
            or digest(bank) != report["pairs_sha256"]):
        raise ValueError("OOF pairs or SFT parent changed")
    pairs = read_pt(bank)
    if any(report[k] != v for k, v in check_pairs(pairs, report).items()):
        raise ValueError("OOF pair statistics changed")
    for held, fold in report["folds"].items():
        cursor = folder/f"fold_{held}.progress.json"
        if (fold["held"] != held or fold["overlap"] or digest(cursor) != fold["cursor_sha256"]
                or fold["protected_overlap"] or fold["report_sha256"] != digest(
                    root/"runs"/("stage8_2_oof_"+held)/"metrics.json")
                or any(fold["source"][k] != report[k] for k in ("sft_sha256", "broad_sha256"))):
            raise ValueError("Fold provenance changed")
        for i, part in enumerate(read(cursor)["parts"]):
            if digest(cursor.with_name(f"{cursor.stem}_{i}.pt")) != part["sha256"]:
                raise ValueError("Fold beam shard changed")
    return pairs, report


def prune(root, report):
    """Only exact, verified OOF rolling states; never walk or delete a directory."""
    targets = []
    for held in "AB":
        rel = Path("checkpoints")/("stage8_2_oof_"+held)/"latest.pt"
        path = root/rel
        if path.resolve() != root.resolve()/rel:
            raise ValueError("Unsafe fold path")
        if path.exists():
            if digest(path) != report["folds"][held]["latest_sha256"]:
                raise ValueError("Refusing to prune changed fold checkpoint")
            targets.append(path)
    for path in targets:
        path.unlink()
        emit(run=RUN, pruned=str(path))


def mine(root, smoke=False, auto=False, workers=None):
    folder = root/"runs"/RUN
    folder.mkdir(parents=True, exist_ok=True)
    path, seal, bank = folder/"metrics.json", folder/"metrics.sha256", folder/"pairs.pt"
    if path.exists() and not auto:
        raise FileExistsError("Existing OOF run; use --auto-resume")
    if not seal.exists():
        folds, pairs = {}, []
        for held in "AB":
            part, folds[held] = one(root, held, smoke, workers, auto)
            pairs.extend(part)
            gc.collect()
            if not smoke:
                torch.cuda.empty_cache()
        pairs.sort(key=lambda p: p["index"])
        source = folds["A"]["source"]
        report = dict(scope=SCOPE, smoke=smoke, folds=folds, weights=WEIGHTS["tiered"],
                      zero_val_test_overlap=sum(f["protected_overlap"] for f in folds.values()),
                      sft_sha256=source["sft_sha256"],
                      broad_sha256=source["broad_sha256"], complete=True)
        report.update(check_pairs(pairs, report))
        atomic_save(pairs, bank)
        report["pairs_sha256"] = digest(bank)
        vae.write_json(path, report)
        tmp = seal.with_suffix(".tmp")
        tmp.write_text(digest(path)+"\n", encoding="ascii")
        tmp.replace(seal)
    _, verified = load_pairs(root, smoke)
    prune(root, verified)
    emit(run=RUN, total_pairs=verified["total_pairs"], pairs_sha256=verified["pairs_sha256"])
    return verified


def smoke_run(root):
    from train_m8_2 import train
    train(root, smoke=True)
    report = mine(root, smoke=True)
    assert report == mine(root, smoke=True, auto=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--workers", type=int, default=32, choices=range(1, 65))
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke_run(Path(tmp))
    else:
        import fcntl
        os.environ["HF_HUB_OFFLINE"] = "1"
        root = Path(os.environ["WORK_ROOT"])
        (root/"runs"/RUN).mkdir(parents=True, exist_ok=True)
        with (root/"runs"/RUN/"mine.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with get_context("fork").Pool(args.workers) as workers:
                mine(root, auto=args.auto_resume, workers=workers)
