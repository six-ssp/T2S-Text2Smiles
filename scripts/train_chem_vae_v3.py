"""M7-1 Stage 1. A single train-only VAE fit, validation EMA selection and frozen stats."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import time

import torch

from m7_common import CORPUS, M7Data, VAE_RUN, headroom
from select_stage1 import encoder
from stage2_data import atomic_save, encode, fit_stats, read_pt, vae


def training_data(data):
    if data.smoke:
        extra = data.rows["external"]
    else:
        base = data.root/CORPUS
        extra = list(vae.read_rows(base/"m7_unlabeled_clean.jsonl"))
        keys = {r["inchikey"] for r in extra}
        if (len(keys) != len(extra) or keys & data.deny
                or len(keys) != json.loads((base/"manifest.json").read_bytes())["unlabeled_count"]
                or not {r["inchikey"] for r in data.rows["external"]} <= keys):
            raise ValueError("Unlabeled union coverage, uniqueness or leakage")
    unlab, _ = vae.encode_rows(data.tok, extra, [], data.limit)
    chebi, _ = vae.encode_rows(data.tok, data.train, [], data.limit)
    if len(unlab) != len(extra) or len(chebi) != len(data.train):
        raise ValueError("Unexpectedly ineligible training rows")
    samples = unlab + chebi * data.cfg["chem_vae"]["chebi_repeats"]
    return samples, data.train_smiles | {r["smiles"] for r in extra}


def run(root, smoke=False, *, auto_resume=False, resume=None):
    start = time.monotonic()
    data = M7Data(root, smoke, stage1=True)
    cfg, tok, device = data.cfg, data.tok, data.device
    c, seed = cfg["chem_vae"], cfg["project"]["seed"]
    dest, report = root/"checkpoints"/VAE_RUN, root/"runs"/VAE_RUN/"metrics.json"
    latest, candidate, best = (dest/f for f in ("latest.pt", "candidate.pt", "best.pt"))
    stats_path = root/"latent_cache"/VAE_RUN/"latent_stats.pt"
    if auto_resume and report.exists():
        old = json.loads(report.read_bytes())
        if old.get("training_complete"):
            if (old["source"] != data.source or old["config"] != cfg
                    or vae.digest(best) != old["best_sha256"] or vae.digest(stats_path) != old["stats_sha256"]):
                raise ValueError("Completed M7 VAE changed")
            return old
    if auto_resume and latest.exists():
        resume = latest
    if not resume and any(p.exists() for p in (latest, best, report)):
        raise FileExistsError("Existing VAE, use --auto-resume")
    samples, union = training_data(data)
    model = encoder(tok, cfg, device).train().requires_grad_(True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    steps = math.ceil(len(samples)/c["batch_size"]) * c["epochs"]
    warm, floor = c["warmup_steps"], c["min_lr"]/c["lr"]

    def schedule(i):
        if i < warm:
            return (i+1)/warm
        t = min(1., (i-warm)/max(1, steps-warm-1))
        return floor + (1-floor) * (1+math.cos(math.pi*t))/2

    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"],
                                  fused=data.enabled)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=data.scale, init_scale=4096)
    step, history, winner = 0, [], {}

    def promote():
        if not best.exists() or vae.digest(best) != winner["sha256"]:
            if not candidate.exists() or vae.digest(candidate) != winner["sha256"]:
                raise ValueError("Missing winning VAE")
            candidate.replace(best)

    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        extra = state["extra"]
        if state["config"] != cfg or extra["source"] != data.source:
            raise ValueError("Changed config or corpus")
        history, winner, step = extra["history"], extra["winner"], state["global_step"]
        if len(history) != state["epoch"] or history[-1]["global_step"] != step:
            raise ValueError("Broken training history")
        for obj, k in zip((model, ema, optimizer, scheduler, scaler),
                          ("model", "ema", "optimizer", "scheduler", "scaler"), strict=True):
            obj.load_state_dict(state[k])
        start -= extra["elapsed"]
        del state
        if winner:
            promote()

    def summary():
        return dict(config=cfg, source=data.source, history=history, winner=winner, global_step=step,
                    elapsed=time.monotonic()-start, training_complete=False,
                    parameters=sum(p.numel() for p in model.parameters()),
                    peak_vram_mb=max(r["peak_vram_mb"] for r in history))

    print(json.dumps(dict(run=VAE_RUN, n=len(samples), vocab=tok.vocab_size, planned_steps=steps,
                          source=data.source, scaler=data.scale, resume_step=step)), flush=True)
    for epoch in range(len(history)+1, c["epochs"]+1):
        vae.set_seed(seed+epoch)
        loader = vae.loader(samples, c["batch_size"], cfg["data"]["smiles_aug_prob"], seed+epoch,
                            c["paired_fraction"] if vae.weights(epoch, c)[1] else 0., data.enabled)
        step, row = vae.train_epoch(model, ema, optimizer, scheduler, scaler, data.amp, loader, epoch,
                                    step, dict(c, offset=0), device)
        del loader
        row.update(run=VAE_RUN, phase="vae", planned_epochs=c["epochs"])
        if not smoke:
            headroom(root, 2)
        if epoch in c["validate"]:
            with data.amp():
                results, stats = vae.reconstruct(ema, tok, data.val[:512], device)
            row.update(vae.quick_scores(results), active_dims=stats["active_dims"])
            score = [row["val_exact_512"], row["val_morgan_512"]]
            if not winner or score > winner["score"]:
                vae.save_checkpoint(candidate, ema, ema_model=ema, epoch=epoch, global_step=step,
                                    best_metric=score[0], config=cfg,
                                    extra=dict(vocab=tok.token_to_id, source=data.source, score=score))
                winner = dict(score=score, epoch=epoch, sha256=vae.digest(candidate))
        row["peak_vram_mb"] = torch.cuda.max_memory_allocated()/2**20 if data.enabled else 0.
        print(json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
        vae.save_checkpoint(latest, model, optimizer, scheduler, scaler, ema, epoch, step,
                            winner.get("score", [None])[0], cfg, extra=dict(source=data.source,
                            history=history, winner=winner, elapsed=time.monotonic()-start))
        if winner:
            promote()
        vae.write_json(report, summary())

    ema = encoder(tok, cfg, device, best)
    mu = encode(ema, [r["ids"] for r in data.train], device, data.amp)
    stats = fit_stats(mu)
    stats.update(count=len(mu), split=vae.TRAIN, source=data.source, stage1_sha256=winner["sha256"],
                 mean=stats["z_mean"][0], std=stats["z_std"][0])
    atomic_save(stats, stats_path)
    loaded = read_pt(stats_path)
    if not all(torch.equal(stats[k], loaded[k]) for k in ("mean", "std")):
        raise ValueError("Changed latent stats on disk")
    with data.amp():
        results, latent = vae.reconstruct(ema, tok, data.val, device)
    pred = [r["pred"] for r in results]
    metrics = vae.evaluate_smiles_predictions(pred, [r["ref"] for r in results], compute_fcd=not smoke)
    unique = set(pred) - {""}
    metrics.update(count=len(results), novelty=len(unique-union)/max(1, len(unique)))
    final = summary()
    final.update(training_complete=True, val_len256=metrics, latent=latent,
                 best_epoch=winner["epoch"], best_sha256=winner["sha256"], stats_sha256=vae.digest(stats_path))
    vae.write_json(report, final)
    print(json.dumps(dict(run=VAE_RUN, best_epoch=winner["epoch"], val_len256=metrics,
                          latent=latent, elapsed=final["elapsed"])), flush=True)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--auto-resume", action="store_true")
    group.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.smoke_test:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            assert run(Path(tmp), True)["global_step"] == 2
    else:
        run(Path(os.environ["WORK_ROOT"]), auto_resume=args.auto_resume, resume=args.resume)
