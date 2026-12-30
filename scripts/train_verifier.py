"""M6-2: fixed-epoch listwise training on sealed, pre-encoded candidate groups."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import torch

import train_chem_vae as vae
from stage3 import emit
from train_hybrid_v3 import _rng, _restore
from m6_verifier_data import BANK, REQUESTED as COUNTS, SPLITS
from t2s.models.verifier import (ARMS, TinyTokenizer, build_verifier, collate_pairs,
                                 group_loss, load_tokenizer, load_verifier, token_hash)
from t2s.utils.config import enable_tf32
from t2s.utils.symbolic import SCHEMA_HASH

RUN = "stage6_verifier"
INTERVAL = 500


def config(arm, smoke):
    c = vae.load_config(vae.ROOT / "configs/m6_2.yaml")["verifier"]
    c["arm"] = arm
    if arm not in ARMS:
        raise ValueError("Unknown verifier arm")
    if smoke:
        cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
        tiny = cfg["chem_vae"]
        c.update(batch_size=2, epochs=1, freeze_layers=1, precision="fp32",
                 tiny=dict(width=tiny["d_model"], heads=tiny["n_heads"], layers=tiny["n_enc_layers"]))
    return c


def groups(root, smoke):
    if smoke:
        rows = [dict(source=list(COUNTS)[i % 3], positive=i, prompt_ids=[10+i]*i,
                     smiles_ids=[[10+j, 4] for j in range(8)],
                     symbol_ids=[[50, 100+j] for j in range(8)]) for i in range(8)]
        return rows, dict(synthetic=True)

    path = root / "data/m6/verifier_groups.jsonl"
    audit = json.loads(path.with_suffix(".json").read_bytes())
    if (audit["requested"] != COUNTS or audit["groups"] != 12288 or audit["pairs"] != 98304
            or not {"deny", "retention", "edit_vs_all_positives"} <= audit["overlap"].keys()
            or any(audit["overlap"].values()) or audit["sha256"] != vae.digest(path)
            or audit["schema_sha256"] != SCHEMA_HASH or audit["distinct_prompts"] != 12288
            or audit["splits_sha256"] != SPLITS or audit["bank_sha256"] != BANK):
        raise ValueError("Unexpected verifier group provenance, overlap or digest")
    # No chemistry, gold SMILES, or source/beam metadata in the model input.
    rows = []
    for item in vae.read_rows(path):
        row = {k: item[k] for k in ("source", "positive", "prompt_ids", "smiles_ids", "symbol_ids")}
        if (len(row["smiles_ids"]) != 8 or len(row["symbol_ids"]) != 8 or not 0 <= row["positive"] < 8
                or len(set(map(tuple, row["smiles_ids"]))) != 8 or not all(row["symbol_ids"])
                or len(row["prompt_ids"]) > 222 or joint_length(row) > 512):
            raise ValueError("Incomplete, duplicate or overflowing group")
        rows.append(row)
    counts = Counter(row["source"] for row in rows)
    if (len(rows) != 12288 or counts != audit["counts"] or set(counts) != set(COUNTS)
            or counts["fold_d"] > 3072 or counts["chebi"] < 5120 or counts["pubchem"] < 4096
            or (counts["fold_d"] < 3072 and not audit["fold_d_omitted"])):
        raise ValueError("Inconsistent held-out and additional training group counts")
    return rows, {k: audit[k] for k in (
        "counts", "overlap", "sha256", "schema_sha256", "splits_sha256", "bank_sha256", "groups", "pairs")}


def joint_length(row):
    """Identical length buckets in both arms, independent of the positive index."""
    return 4 + len(row["prompt_ids"]) + max(len(x)+len(y) for x, y in
                                           zip(row["smiles_ids"], row["symbol_ids"], strict=True))


def epoch_order(rows, epoch, c):
    rng = random.Random(c["seed"]+epoch)
    order = list(range(len(rows)))
    rng.shuffle(order)
    order.sort(key=lambda i: joint_length(rows[i]) // 16)
    batch = c["batch_size"]
    chunks = [order[start:start+batch] for start in range(0, len(order), batch)]
    rng.shuffle(chunks)
    return [(idx, rng.sample(range(8), 8)) for chunk in chunks for idx in chunk]


def optimizer_for(model, c, steps, cuda):
    params = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [dict(params=params, lr=c["lr_backbone"]),
              dict(params=[*model.head.parameters(), *model.chemical.parameters()], lr=c["lr_added"])]
    opt = torch.optim.AdamW(groups, weight_decay=c["weight_decay"], fused=cuda)
    warmup = math.ceil(steps*c["warmup_fraction"])

    def schedule(key):
        floor = c["min_lr_"+key] / c["lr_"+key]

        def factor(i):
            if i < warmup:
                return (i+1)/warmup
            t = min(1., (i+1-warmup)/(steps-warmup))
            return floor + .5*(1-floor)*(1+math.cos(math.pi*t))

        return factor

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, [schedule("backbone"), schedule("added")])


def batch_stats(rows, order, tokenizer, c, model, scaler, dtype, device, divisor):
    pairs, positive = [], []
    for idx, perm in order:
        row = rows[idx]
        positive.append(perm.index(row["positive"]))
        pairs.extend((row["prompt_ids"], row["smiles_ids"][i], row["symbol_ids"][i]) for i in perm)
    batch = collate_pairs(pairs, tokenizer, c["arm"], device)
    expected = torch.tensor(positive, device=device)
    with torch.amp.autocast(device.type, enabled=device.type == "cuda", dtype=dtype):
        logits = model(**batch).view(-1, 8)
    scores = group_loss(logits, expected, c["margin"], c["pair_weight"])
    scaler.scale(scores["loss"].sum()/divisor).backward()
    return torch.stack(list(scores.values()), 1).detach(), batch["ids"].size(1)


def _model_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().contiguous().numpy())
    return h.hexdigest()


def _update(rows, order, tok, model, opt, scaler, dtype, device, c, progress):
    """Retry the entire unstepped listwise update on FP16 overflow."""
    rng = _rng(True) if scaler.is_enabled() else None
    for _ in range(16):
        opt.zero_grad(set_to_none=True)
        micro = progress["micro_batch"]
        chunks = [batch_stats(rows, order[i:i+micro], tok, c, model, scaler, dtype, device, len(order))
                  for i in range(0, len(order), micro)]
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"],
                                       error_if_nonfinite=not scaler.is_enabled())
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= before:
            return torch.cat([stats for stats, _ in chunks]).tolist(), [width for _, width in chunks]
        progress["amp_retries"] += 1
        _restore(rng)
    raise FloatingPointError("Repeated AMP overflow")


def _resume(path, model, opt, schedule, scaler, c, source, per_epoch, smoke):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=not smoke)
    p = state["extra"]
    if (state["config"] != c or p["source"] != source or state["epoch"] != len(p["history"])
            or state["epoch"] != p["epoch"] or state["global_step"] != p["global_step"]
            or not (0 <= p["epoch"] <= c["epochs"] and 0 <= p["cursor"] < per_epoch)
            or p["global_step"] != p["epoch"]*per_epoch+p["cursor"]
            or p["global_step"] > c["epochs"]*per_epoch
            or state["scheduler"]["last_epoch"] != p["global_step"]):
        raise ValueError("Incompatible verifier resume")
    for obj, name in ((model, "model"), (opt, "optimizer"), (schedule, "scheduler"), (scaler, "scaler")):
        obj.load_state_dict(state[name])
    _restore(p.pop("rng"))
    return p


def train(root, arm, resume=None, auto=False, smoke=False):
    return train_fixed(root, RUN, config(arm, smoke), groups, resume, auto, smoke)


def train_fixed(root, run, c, group_loader, resume=None, auto=False, smoke=False):
    """Matched M6/M7 protocol: immutable train inputs, no held-out model selection."""
    start = time.monotonic()
    device = torch.device("cpu" if smoke else "cuda")
    arm = c["arm"]
    vae.set_seed(c["seed"])
    dtype, scale = vae.resolve_amp_dtype(c["precision"], device)
    tf32 = enable_tf32(device)
    save_dir = root / "checkpoints" / run / arm
    latest, best = save_dir / "latest.pt", save_dir / "best.pt"
    report = root / "runs" / run / arm / "metrics.json"
    if auto and latest.exists():
        resume = latest
    if not resume and any(path.exists() for path in (latest, best, report)):
        raise FileExistsError("Existing verifier run; use --auto-resume")
    rows, source = group_loader(root, smoke)
    tok = TinyTokenizer() if smoke else load_tokenizer(c["text_model_name"])
    model = build_verifier(c, tok)
    source.update(token_sha256=token_hash(c.get("symbolic_schema", "v1")), initial_sha256=_model_hash(model),
                  dtype=str(dtype), scaler=scale, tf32=tf32)
    if report.exists():
        result = json.loads(report.read_bytes())
        if result["training_complete"]:
            if (not auto or result["config"] != c or result["source"] != source
                    or result["best_sha256"] != vae.digest(best)):
                raise ValueError("Completed run with stale or mismatched verifier artifacts")
            return result
    per_update = c["batch_size"] * c["grad_accum"]
    per_epoch, remainder = divmod(len(rows), per_update)
    if remainder:
        raise ValueError("Expected complete gradient accumulation windows")
    if not smoke:
        torch.cuda.reset_peak_memory_stats()
    if scale:
        # Bound activation memory on T4 while keeping 16 whole groups/update.
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = model.to(device).train()
    opt, schedule = optimizer_for(model, c, per_epoch*c["epochs"], not smoke)
    scaler = torch.amp.GradScaler("cuda", enabled=scale)
    if resume:
        p = _resume(resume, model, opt, schedule, scaler, c, source, per_epoch, smoke)
        start -= p["elapsed"]
    else:
        p = dict(source=source, epoch=0, global_step=0, history=[], cursor=0, partial=None,
                 amp_retries=0, peak_vram_mb=0., micro_batch=2 if scale else c["batch_size"])
    emit(run=run, arm=arm, resume_step=p["global_step"], steps_per_epoch=per_epoch, source=source)

    def save():
        if not smoke and shutil.disk_usage(root).free < 4 * 2**30:
            raise OSError("Insufficient checkpoint headroom")
        p["elapsed"] = time.monotonic()-start
        vae.save_checkpoint(latest, model, opt, schedule, scaler, epoch=p["epoch"],
                            global_step=p["global_step"], config=c,
                            extra=dict(p, rng=_rng(not smoke)))
        vae.write_json(report, dict(p, config=c, training_complete=False))

    while p["epoch"] < c["epochs"]:
        epoch = p["epoch"]+1
        order = epoch_order(rows, epoch, c)
        digest = hashlib.sha256(json.dumps(order).encode()).hexdigest()
        names = ("loss", "list_loss", "pair_loss", "rank", "gap")
        if p["cursor"] == 0:
            p["partial"] = dict(order_sha256=digest, seconds=0., padded_widths={}, by_source={})
        partial = p["partial"]
        if partial["order_sha256"] != digest:
            raise ValueError("Changed group or candidate order on resume")
        by_source = partial["by_source"]
        tick = time.monotonic()-partial["seconds"]
        for i in range(p["cursor"], per_epoch):
            batch = order[i*per_update:(i+1)*per_update]
            stats, widths = _update(rows, batch, tok, model, opt, scaler, dtype, device, c, p)
            for width in widths:
                hist = partial["padded_widths"]
                hist[str(width)] = hist.get(str(width), 0)+1
            for (idx, _), scores in zip(batch, stats, strict=True):
                record = by_source.setdefault(rows[idx]["source"], dict(count=0))
                record["count"] += 1
                for name, val in zip(names, scores, strict=True):
                    record[name] = record.get(name, 0.) + val
            p["global_step"] += 1
            p["cursor"] = i+1
            lr_backbone, lr_added = schedule.get_last_lr()
            schedule.step()
            if not smoke:
                p["peak_vram_mb"] = max(p["peak_vram_mb"], torch.cuda.max_memory_allocated()/2**20)
            partial["seconds"] = time.monotonic()-tick
            loss = sum(r["loss"] for r in by_source.values()) / ((i+1)*per_update)
            if i == 9:
                partial["warmup_seconds"] = partial["seconds"]
            if i == 109:
                partial["pilot_pairs_per_second"] = 100*per_update*8/(partial["seconds"]-partial["warmup_seconds"])
            if (i+1) % 100 == 0:
                emit(run=run, arm=arm, epoch=epoch, batch=i+1, steps=per_epoch, global_step=p["global_step"],
                     loss=loss, peak_vram_mb=p["peak_vram_mb"], seconds=partial["seconds"])
            if (i+1) % INTERVAL == 0 and i+1 < per_epoch:
                save()

        for record in by_source.values():
            for name in names:
                record[name] /= record["count"]
        partial.update(epoch=epoch, global_step=p["global_step"], lr_backbone=lr_backbone,
                       lr_added=lr_added, amp_scale=scaler.get_scale(), loss=loss,
                       peak_vram_mb=p["peak_vram_mb"], pairs_per_second=8*len(rows)/partial["seconds"])
        p["history"].append(partial)
        p.update(epoch=epoch, partial=None, cursor=0)
        emit(run=run, arm=arm, **partial)
        save()

    # "best" is the fixed last epoch; no validation or selection step exists.
    bert = None if smoke else json.loads(model.backbone.config.to_json_string(use_diff=False))
    vae.save_checkpoint(best, model, epoch=p["epoch"], global_step=p["global_step"], config=c,
                        extra=dict(source=source, token_sha256=source["token_sha256"], bert=bert))
    result = dict(p, config=c, training_complete=True, best_epoch=p["epoch"],
                  best_sha256=vae.digest(best), elapsed=time.monotonic()-start)
    vae.write_json(report, result)
    emit(run=run, arm=arm, elapsed=result["elapsed"], peak_vram_mb=p["peak_vram_mb"],
         completed_steps=p["global_step"], best_sha256=result["best_sha256"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            for arm in ([args.arm] if args.arm else ARMS):
                result = train(Path(tmp), arm, smoke=True)
                assert result["global_step"] == 2
                load_verifier(Path(tmp) / "checkpoints" / RUN / arm / "best.pt", "cpu", arm=arm)
        return
    if not args.arm:
        parser.error("--arm is required for training")
    import fcntl
    root = Path(os.environ["WORK_ROOT"])
    folder = root / "runs" / RUN
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "train.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(root, args.arm, args.resume, args.auto_resume)


if __name__ == "__main__":
    main()
