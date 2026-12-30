"""M5-1: broad PubChemSTM alignment, then structural hard-negative ChEBI tuning."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import torch
from torch import nn

from cache_latents_v2 import ALIGN_RUN, locked_targets
import m5_beams
import m5_negatives
from stage2_data import (ChemicalData, atomic_save, check_standardized, encode, normalize,
                         read_pt, vae, verified)
from train_align import Alignment, features, retrieval


def epoch_batches(rows, tokens, size):
    """Shuffle within eight-token bands, swapping duplicate keys into nearby batches."""
    order = list(range(len(rows)))
    random.shuffle(order)
    # Drop a random remainder before sorting, rather than always losing long texts.
    order = order[:len(order)//size*size]
    order.sort(key=lambda i: (len(tokens[i]) - 1) // 8)
    batches = list(vae.batches(order, size))
    keys = [row["inchikey"] for row in rows]
    grouped = [set(keys[i] for i in b) for b in batches]
    for i, b in enumerate(batches):
        seen = set()
        for j, k in enumerate(b):
            if keys[k] in seen:
                for distance in range(1, len(batches)):
                    other = (i + distance) % len(batches)
                    if keys[k] in grouped[other]:
                        continue
                    pos = next((p for p, alt in enumerate(batches[other])
                                if keys[alt] not in grouped[i]), None)
                    if pos is not None:
                        b[j], batches[other][pos] = batches[other][pos], k
                        grouped[i].add(keys[b[j]])
                        grouped[other] = {keys[t] for t in batches[other]}
                        break
                else:
                    raise ValueError("Insufficient distinct InChIKeys for contrastive batches")
            seen.add(keys[b[j]])
    random.shuffle(batches)
    return batches


def configuration(smoke):
    folder = vae.ROOT / "configs"
    cfg = vae.load_config(folder / ("smoke_cpu.yaml" if smoke else "default_t4.yaml"))
    c = cfg["alignment"]
    c.update(vae.load_config(folder / "m5_align.yaml"))
    c.update(gradient_checkpointing=False)
    if smoke:
        for p in c["phases"].values():
            p["epochs"] = 1
    c["epochs"] = sum(p["epochs"] for p in c["phases"].values())
    return cfg


def chebi_cache(data):
    """Read M2 targets without ever refitting or rewriting its normalization."""
    if data.smoke:
        return data.prepare()
    root = data.root
    folder = root / "latent_cache"
    lock = json.loads((root / "runs/stage3_eval/lock.json").read_text())["lock"]["provenance"]
    meta = json.loads((folder / "manifest.json").read_text())
    sha = vae.digest(folder / "latent_stats.pt")
    stats = read_pt(folder / "latent_stats.pt")
    if (data.lock["name"] != "best_a.pt" or lock["manifest"] != vae.digest(folder / "manifest.json")
            or sha != meta["summary"]["stats_sha256"]
            or lock["stage1_sha256"] != data.lock["sha256"]
            or any(meta[k] != lock[k] or stats[k] != lock[k] for k in ("stage1_sha256", "stage2_sha256"))):
        raise ValueError("M2 lock mismatch")
    source = dict(m2=lock, stats_sha256=sha, sources=data.sources)
    train = locked_targets(root, "train_no_leak", data.train, meta["shards"]["train_no_leak"])
    val = locked_targets(root, "val_len256", data.val, meta["shards"]["val_len256"])
    check_standardized(train)
    path = data.folder / "m5_views.pt"
    if not path.exists():
        samples, _ = vae.encode_rows(data.tok, data.train, [], data.limit)
        counts = torch.tensor([len(v) for _, v in samples])
        flat = [ids for _, group in samples for ids in group]
        augment = normalize(encode(data.model(), flat, data.device, data.amp), stats).half()
        views = torch.zeros(len(train), 4, *train.shape[1:], dtype=torch.float16)
        views[torch.arange(4) < counts[:, None]] = augment
        atomic_save(dict(counts=counts, views=views, provenance=source), path)
    bundle = read_pt(path)
    if bundle["provenance"] != source or not torch.isfinite(bundle["views"]).all():
        raise ValueError("Stale ChEBI views")
    source["view_sha256"] = vae.digest(path)
    return dict(bundle, train=train, val=val, stats=stats, provenance=source)


def supplement(data, cache):
    if data.smoke:
        tiny = [dict(description="other molecule " + str(i), inchikey=f"pc{i}") for i in range(4)]
        return tiny, torch.randn_like(cache["train"][:4]), dict(count=4)
    folder = data.root / "data/pubchemstm"
    meta = json.loads((folder / "manifest.json").read_text())
    path = folder / "pubchemstm_clean.jsonl"
    if (vae.digest(path) != meta["sha256"] or vae.digest(folder / "z_norm.pt") != meta["z_norm_sha256"]
            or any(meta["overlap"].values()) or any(meta["cid_overlap"].values())
            or meta["stage1_sha256"] != data.lock["sha256"]
            or meta["stats_sha256"] != cache["provenance"]["stats_sha256"]
            or any(vae.digest(data.folder / n) != meta["split_sha256"][n] for n in vae.SPLITS)):
        raise ValueError("Changed PubChemSTM inputs")
    rows = [dict(description=r["description"], inchikey=r["inchikey"]) for r in vae.read_rows(path)]
    vae.check_keys(rows, {n: {r["inchikey"] for r in verified(data.folder, n)} for n in vae.SPLITS})
    z = read_pt(folder / "z_norm.pt")
    if (not 0 < len(rows) == meta["count"] <= 120000 or z.dtype != torch.float16
            or z.shape != (len(rows), *cache["train"].shape[1:]) or not torch.isfinite(z).all()):
        raise ValueError("Invalid PubChemSTM latent shape or values")
    return rows, z, meta


def optimizer_for(model, data, phase, batches):
    c = data.cfg["alignment"]
    p = c["phases"][phase]
    total = batches * p["epochs"]
    warm = round(total * p["warmup_fraction"])

    def schedule(tower):
        floor = p[f"min_lr_{tower}"] / p[f"lr_{tower}"]

        def factor(step):
            if step < warm:
                return (step + 1) / warm
            t = min(1., (step - warm) / max(1, total - warm - 1))
            return floor + (1 - floor) * (1 + math.cos(math.pi*t)) / 2
        return factor

    groups = [dict(params=[w for w in getattr(model, k).parameters() if w.requires_grad], lr=lr)
              for k, lr in (("text", p["lr_text"]), ("project", p["lr_proj"]))]
    opt = torch.optim.AdamW(groups, weight_decay=c["weight_decay"], fused=data.enabled)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [schedule("text"), schedule("proj")])
    scaler = torch.amp.GradScaler("cuda", enabled=getattr(data, "scale", data.enabled), init_scale=1024)
    return opt, sched, scaler


def augmented(cache, idx, prob):
    z = cache["all"][idx]
    # The first N rows are ChEBI. PubChem has no views and never indexes the view array.
    mask = (idx < len(cache["train"])) & (torch.rand(len(idx)) < prob)
    pos = mask.nonzero().flatten()
    counts = cache["counts"][idx[pos]]
    view = (torch.rand(len(pos)) * counts).long()
    use = counts > 0
    z[pos[use]] = cache["views"][idx[pos[use]], view[use]]
    return z


def train_epoch(data, model, cache, batches, tokens, phase, epoch, step, optim, checkpointed):
    c = data.cfg["alignment"]
    opt, sched, scaler = optim
    model.train()
    start = time.monotonic()
    skips, totals = 0, {}
    if data.enabled:
        torch.cuda.reset_peak_memory_stats()
    last_len = 0

    def update(idx):
        nonlocal last_len
        ids, mask = model.inputs(tokens, idx)
        last_len = ids.size(1)
        ids_cpu = torch.as_tensor(idx)
        z = augmented(cache, ids_cpu, data.cfg["data"]["smiles_aug_prob"]).to(data.device).float()
        hard = cache["hard"][ids_cpu].to(data.device).float() if phase == "hard" else None
        z.add_(torch.randn_like(z), alpha=c["noise_std"])
        if hard is not None:
            hard.add_(torch.randn_like(hard), alpha=c["noise_std"])
        opt.zero_grad(set_to_none=True)
        with data.amp():
            pooled, _ = model.text(ids, mask)
            out = model.project.compute_loss(z, pooled, hard, margin=c["margin"],
                                             rank_weight=c["rank_weight"])
        if not torch.isfinite(out["loss"]):
            raise FloatingPointError("Nonfinite contrastive loss")
        scaler.scale(out["loss"]).backward()
        return out

    def peak():
        return torch.cuda.max_memory_allocated() / 2**20 if data.enabled else 0.

    def checkpoint():
        model.text.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        print(f"Activation checkpointing enabled at {peak():.0f} MiB, length={last_len}", flush=True)

    for i, batch in enumerate(batches, 1):
        try:
            out = update(batch)
        except torch.cuda.OutOfMemoryError:
            if not data.enabled or checkpointed or peak() <= c["checkpoint_threshold_mib"]:
                raise
            out = None
        if out is None:  # Retry only before an optimizer update.
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            checkpoint()
            checkpointed = True
            out = update(batch)
        for k, value in out.items():
            if k.startswith("loss") or k == "mean_gap":
                totals[k] = totals.get(k, 0.) + value.detach()
        scaler.unscale_(opt)
        norm = nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        if torch.isnan(norm):
            raise FloatingPointError("NaN gradient norm")
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < scale:
            skips += 1
            if skips > 10:
                raise FloatingPointError("Repeated FP16 overflow")
            continue
        with torch.no_grad():
            model.project.logit_scale.clamp_(max=math.log(100.))
        step += 1
        sched.step()
        if not checkpointed and peak() > c["checkpoint_threshold_mib"]:
            checkpoint()
            checkpointed = True
        if i == 1 or i % 50 == 0 or i == len(batches):
            print(f"phase={phase} epoch={epoch} batch={i}/{len(batches)} "
                  f"loss={totals['loss'].item()/i:.5f} peak_mib={peak():.0f} "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
    if skips == len(batches):
        raise FloatingPointError("No successful updates")
    return dict(phase=phase, epoch=epoch, planned_epochs=c["epochs"], global_step=step,
                examples=sum(map(len, batches)), amp_skips=skips, peak_vram_mb=peak(),
                gradient_checkpointing=checkpointed, seconds=time.monotonic()-start,
                lr=sched.get_last_lr()[0], lr_proj=sched.get_last_lr()[1],
                logit_scale=model.project.logit_scale.exp().item(),
                **{k: v.item()/len(batches) for k, v in totals.items()})


def validate(data, model, tokens, z, bank):
    chunks = list(features(model, data, tokens, z))
    text, mol = (torch.cat([x[k] for x in chunks]) for k in ("e_text", "e_mol"))
    result = retrieval(text, mol)
    beam = m5_beams.quick(bank, model.project, text) if bank else None
    score = (result["t2m_r@1"] + result["m2t_r@1"]) / 2
    if beam:
        score += .5 * (beam["exact_match"] + beam["morgan_fts"])
    return result, beam, score, text


def run(data, resume=None, auto_resume=False, prepare_only=False, stop_after_broad=False):
    root, cfg = data.root, data.cfg
    c = cfg["alignment"]
    seed = cfg["project"]["seed"]
    vae.set_seed(seed)
    save = root / "checkpoints" / ALIGN_RUN
    metrics = root / "runs" / ALIGN_RUN / "metrics.json"
    latest, best = save / "latest.pt", save / "best.pt"
    if auto_resume and latest.exists():
        resume = latest
    if not prepare_only and not resume and (latest.exists() or best.exists()):
        raise FileExistsError("Use --auto-resume to continue")
    cache = chebi_cache(data)
    cache["hard"], negatives = m5_negatives.prepare(data, cache["train"], cache["stats"])
    print(json.dumps(dict(negatives=negatives, views=int(cache["counts"].sum()))), flush=True)
    if prepare_only:
        return
    pub, z, meta = supplement(data, cache)
    n = len(data.train)
    bank = None if data.smoke else m5_beams.load_bank(root)
    if bank and bank["cids"] != [r["cid"] for r in data.val[:512]]:
        raise ValueError("Validation bank order mismatch")
    provenance = dict(chebi=cache["provenance"], negatives=negatives["sha256"],
                      pubchemstm=meta.get("sha256"), pubchemstm_z=meta.get("z_norm_sha256"),
                      beam=bank and bank["sha256"])
    cache["all"] = torch.cat((cache["train"], z))
    del z
    if data.enabled:
        torch.cuda.empty_cache()
    model = Alignment(data)
    if not data.smoke:
        layers = model.text.backbone.encoder.layer
        trainable = [i for i, layer in enumerate(layers) if any(p.requires_grad for p in layer.parameters())]
        if trainable != list(range(2, 12)) or any(p.requires_grad for p in model.text.backbone.embeddings.parameters()):
            raise ValueError("Expected frozen embeddings and only SciBERT layers 2–11 trainable")
        print("Trainable SciBERT layers:", trainable, flush=True)
    rows = data.train + pub
    tokens = model.tokenize(rows)
    val_tokens = model.tokenize(data.val)
    # Repeat ChEBI by index, not by duplicating the tensors/views.
    broad_rows = rows + data.train
    broad_tokens = tokens + tokens[:n]
    size = c["batch_size"]
    phases = c["phases"]
    history, leaders, step, completed = [], {}, 0, 0
    state = read_pt(resume) if resume else None
    if state:
        extra = state["extra"]
        if state["config"] != cfg or extra["provenance"] != provenance:
            raise ValueError("Resume configuration or data changed")
        step, completed = state["global_step"], state["epoch"]
        history, leaders = extra["history"], extra["leaders"]
        if len(history) != completed or history[-1]["global_step"] != step:
            raise ValueError("Broken resume history")
        print(f"Resuming after epoch {completed}, step {step}", flush=True)

    def best_path(phase):
        return best if phase == "hard" else save / "broad_best.pt"

    def verify(phase):
        path, sha = best_path(phase), leaders[phase]["sha256"]
        if not path.exists() or vae.digest(path) != sha:
            candidate = save / "candidate.pt"
            if not candidate.exists() or vae.digest(candidate) != sha:
                raise ValueError("Missing or changed phase checkpoint")
            candidate.replace(path)
        return path

    def report():
        return dict(history=history, config=cfg, provenance=provenance, pubchemstm=meta,
                    negatives=negatives, leaders=leaders, best_epoch=leaders[history[-1]["phase"]]["epoch"])

    for phase in leaders:
        verify(phase)
    checkpointed = bool(history and history[-1]["gradient_checkpointing"])
    if checkpointed:
        model.text.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    first = 1
    for phase, params in phases.items():
        end = first + params["epochs"] - 1
        if completed >= end:
            first = end + 1
            continue
        broad = phase == "broad"
        selected, lengths = (broad_rows, broad_tokens) if broad else (data.train, tokens[:n])
        num_batches = 1 if data.smoke else len(selected) // size
        optim = optimizer_for(model, data, phase, num_batches)
        if state and state["extra"]["phase"] == phase:
            model.load_state_dict(state["model"])
            for obj, key in zip(optim, ("optimizer", "scheduler", "scaler")):
                obj.load_state_dict(state[key])
        elif not broad:
            model.load_state_dict(read_pt(verify("broad"))["model"])
            print("Starting structural tuning from", leaders["broad"], flush=True)
        state = None
        for epoch in range(max(first, completed + 1), end + 1):
            vae.set_seed(seed + epoch)
            batches = epoch_batches(selected, lengths, size)[:num_batches]
            if broad:
                batches = [[i % len(rows) for i in b] for b in batches]
            row = train_epoch(data, model, cache, batches, tokens, phase, epoch, step, optim, checkpointed)
            step, checkpointed = row["global_step"], row["gradient_checkpointing"]
            full, beam, score, _ = validate(data, model, val_tokens, cache["val"], bank)
            row.update(full, beam=beam, selection_score=score, phase_epoch=epoch-first+1)
            history.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            improved = phase not in leaders or score > leaders[phase]["score"]
            if improved:
                # Publish latest first. A disconnect before rename is recoverable via verify().
                candidate = save / "candidate.pt"
                vae.save_checkpoint(candidate, model, epoch=epoch, global_step=step,
                                    best_metric=score, config=cfg,
                                    extra=dict(provenance=provenance, phase=phase))
                leaders[phase] = dict(score=score, epoch=epoch, sha256=vae.digest(candidate))
            vae.save_checkpoint(latest, model, *optim, epoch=epoch, global_step=step,
                                best_metric=leaders[phase]["score"], config=cfg,
                                extra=dict(provenance=provenance, phase=phase,
                                           history=history, leaders=leaders))
            if improved:
                candidate.replace(best_path(phase))
            vae.write_json(metrics, report())
        del optim
        if broad and stop_after_broad:
            return step
        first = end + 1
    del state
    model.load_state_dict(read_pt(verify("hard"))["model"])
    full, beam, _, text = validate(data, model, val_tokens, cache["val"], bank)
    old = history[leaders["hard"]["epoch"]-1]
    if any(old[k] != v for k, v in full.items()) or old["beam"] != beam:
        raise ValueError("Best validation replay mismatch")
    digest = leaders["hard"]["sha256"]
    result = dict(report(), best_sha256=digest, val_len256=full)
    if bank:
        result["val_512"] = m5_beams.final(root, bank, model.project, text, digest)
    if metrics.exists() and completed == c["epochs"]:
        existing = json.loads(metrics.read_text())
        if "mlp_v2" in existing and existing["best_sha256"] == digest:
            return step  # Never discard an already finalized comparison.
    vae.write_json(metrics, result)
    print(json.dumps(dict(best_sha256=digest, best_epoch=result["best_epoch"],
                          val_len256=full, beam=beam)), flush=True)
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Cache views and hard negatives")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    cfg = configuration(args.smoke_test)
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = ChemicalData(Path(tmp), cfg, True)
            assert run(data, stop_after_broad=True) == 1
            assert run(data, auto_resume=True) == 2
            latest = data.root / "checkpoints" / ALIGN_RUN / "latest.pt"
            assert run(data, resume=latest) == 2
            state = read_pt(latest)
            assert {"model", "optimizer", "scaler", "scheduler", "best_metric"} <= state.keys()
            assert state["extra"]["history"][-1]["loss_hard"] > 0
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        data = ChemicalData(Path(os.environ["WORK_ROOT"]), cfg, False)
        run(data, args.resume, args.auto_resume, args.prepare_only)


if __name__ == "__main__":
    main()
