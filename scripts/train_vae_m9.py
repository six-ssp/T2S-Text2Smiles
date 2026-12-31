"""M9-1: train a native 384-token PerceiverChemVAE-XL; select only on ChEBI val.

Every training molecule has a canonical reconstruction target. One optional,
round-trip-verified enumeration per molecule is shared with Stage 2. Sampling
weights affect optimization only, not the population statistics of the EMA.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from m9_data import CORPUS, VOCAB, read_rows, sha as _sha, space as _space, verify
from select_stage1 import encoder
from stage2_data import atomic_save, read_pt, vae
from t2s.utils.chemistry import smiles_to_selfies
from t2s.utils.config import enable_tf32

RUN = "stage9_vae_xl"
CACHE = Path("latent_cache") / RUN
MANIFEST = Path("runs/stage9_corpus/manifest.json")
CONFIG = vae.ROOT / "configs/m9_1.yaml"


class PerceiverChemVAEXL(vae.PerceiverChemVAE):
    """Checkpoint-compatible XL with a right-padded teacher-forcing fast path.

    Keep the shared Perceiver source in the M7/M8 evaluation seal unchanged.
    The ordinary frozen EMA loader uses exactly the same parameter names.
    """

    def __init__(self, tok, cfg):
        params = inspect.signature(vae.PerceiverChemVAE).parameters
        super().__init__(tok.vocab_size, tok.pad_id, cfg["data"]["max_mol_len"],
                         **{k: v for k, v in cfg["chem_vae"].items() if k in params})

    def decode_logits(self, z, dec_input_ids):
        if not self.training:
            return super().decode_logits(z, dec_input_ids)
        # Targets are padded exclusively on the right. No scored query can
        # see a padding key. A causal hint avoids both a host mask check and
        # an expanded (batch, heads, length, length) padding mask.
        n = dec_input_ids.size(1)
        causal = torch.ones(n, n, dtype=torch.bool, device=dec_input_ids.device).triu_(1)
        out = self.decoder(self._embed_tokens(dec_input_ids), self.from_latent(z) + self.latent_pos_emb,
                           tgt_mask=causal, tgt_is_causal=True)
        return self.lm_head(self.dec_norm(out))


def _emit(**fields):
    print(json.dumps(dict(run=RUN, **fields), allow_nan=False), flush=True)


def _view_init(tok, limit, seed):
    global _view_settings
    _view_settings = tok, limit, seed


def _view(item):
    i, row = item
    tok, limit, seed = _view_settings
    found = vae.enumerate_views(row, tok, limit, seed + i, count=1)
    return row["inchikey"], tok.encode(found[0], max_len=limit) if found else None


def _prepare_views(root, tok, cfg, workers):
    folder = root / CACHE
    folder.mkdir(parents=True, exist_ok=True)
    meta, path = folder / "views.json", folder / "views.jsonl.gz"
    seed, limit = cfg["project"]["seed"], cfg["data"]["max_mol_len"]
    source = dict(corpus_sha256=_sha(root / MANIFEST), max_len=limit, seed=seed)
    if meta.exists():
        old = json.loads(meta.read_bytes())
        if old["source"] != source or _sha(path) != old["sha256"]:
            raise ValueError("Changed M9 view cache or corpus")
        return old
    _space(root, 1)
    # Keep this compact cache on WORK_ROOT, outside the immutable corpus.
    tmp = path.with_suffix(".gz.tmp")
    count = found = 0
    start = time.monotonic()
    ctx = mp.get_context("spawn" if os.name == "nt" else "forkserver")
    with ctx.Pool(workers, _view_init, (tok, limit, seed)) as pool, \
            gzip.GzipFile(tmp, "wb", compresslevel=1, mtime=0) as out:
        jobs = enumerate(read_rows(root, "unlabeled"), 1)
        for count, (key, ids) in enumerate(pool.imap(_view, jobs, chunksize=128), 1):
            if ids:
                out.write((json.dumps([key, ids], separators=(",", ":")) + "\n").encode())
                found += 1
            if count % 50000 == 0:
                _space(root, 1)
                _emit(phase="views", count=count, found=found, elapsed=time.monotonic()-start)
    if not found:
        raise ValueError("No valid randomized SELFIES views")
    tmp.replace(path)
    info = dict(sha256=_sha(path), source=source, count=count, found=found)
    vae.write_json(meta, info)
    return info


def views(root):
    """Yield only validated (full InChIKey, randomized SELFIES IDs) pairs for v5."""
    folder = root / CACHE
    info = json.loads((folder / "views.json").read_bytes())
    path = folder / "views.jsonl.gz"
    if info["source"]["corpus_sha256"] != _sha(root / MANIFEST) or _sha(path) != info["sha256"]:
        raise ValueError("M9 view provenance mismatch")
    with gzip.open(path, "rb") as f:
        for line in f:
            key, ids = json.loads(line)
            yield key, torch.tensor(ids, dtype=torch.long)


def repeats(chebi, length, c):
    """Factors multiply for long ChEBI rows. Length includes BOS and EOS."""
    return (c["chebi_repeats"] if chebi else 1) * (c["long_repeats"] if length > 200 else 1)


def _training_data(root, tok, cfg, smoke):
    c, limit = cfg["chem_vae"], cfg["data"]["max_mol_len"]
    if smoke:
        _, train, val, _ = vae.tiny_data()
        samples, _ = vae.encode_rows(tok, train, val, limit)
        return samples, [x for x, _ in samples], val, {r["smiles"] for r in train}

    deny = json.loads((root / MANIFEST.parent / "deny_keys.json").read_bytes())
    keys, blocks, cids = (set(deny[k]) for k in ("inchikeys", "connectivity", "cids"))
    by_key = dict(views(root))
    samples, canonical, union, seen = [], [], set(), set()
    for row in read_rows(root, "unlabeled"):
        key = row["inchikey"]
        if (len(key) != 27 or key in seen or key in keys or key[:14] in blocks
                or str(row.get("cid")) in cids):
            raise ValueError(f"Non-unique or denied M9 training identity: {key}")
        seen.add(key)
        union.add(row["smiles"])
        ids = tok.encode(row["selfies"], max_len=limit+1)
        if len(ids) != row["length"] or len(ids) > limit or tok.unk_id in ids or tok.pad_id in ids:
            raise ValueError("Overflow, OOV or length mismatch in M9 training")
        target = torch.tensor(ids)
        canonical.append(target)
        view = by_key.pop(key, None)
        sample = (target, [] if view is None else [view])
        samples.extend([sample] * repeats(row["source"] == "chebi", len(ids), c))
    if not samples or by_key or len(union) != len(canonical):
        raise ValueError("Invalid unique training pool or augmentation cache")
    val = list(read_rows(root, "val_len384"))
    _, eligible = vae.encode_rows(tok, [], val, limit)
    short = [(r.get("cid"), r["smiles"]) for r in val if len(r["ids"]) <= 256]
    expected = [(r.get("cid"), r["smiles"]) for r in read_rows(root, "val_len256")]
    if (len(eligible) != len(val) or len(short) != 3274 or short != expected
            or not all(r["inchikey"] in keys for r in val)):
        raise ValueError("Validation panels differ from the M9 deny-list or canonical splits")
    return samples, canonical, val, union


def _scores(results, train_smiles, compute_fcd):
    pred = [r["pred"] for r in results]
    scores = vae.evaluate_smiles_predictions(pred, [r["ref"] for r in results], compute_fcd=compute_fcd)
    unique = set(pred) - {""}
    scores.update(count=len(pred), novelty=len(unique.difference(train_smiles))/max(1, len(unique)))
    return scores


def evaluate(model, tok, rows, device, amp, train_smiles, *, compute_fcd=True):
    """Score every row, including ineligible rows as failures. Never truncate."""
    inputs, results = [], []
    for r in rows:
        ids = r.get("ids")
        if ids is None:
            text = r.get("selfies") or smiles_to_selfies(r["smiles"])
            ids = tok.encode(text, max_len=model.max_len+1) if text else []
        if not len(ids) or max(len(ids), r.get("length", 0)) > model.max_len:
            results.append(dict(ref=r["smiles"], pred=""))
        else:
            inputs.append(dict(smiles=r["smiles"], ids=torch.as_tensor(ids, dtype=torch.long)))
    overflow, latent = len(results), {}
    if inputs:
        with amp():
            decoded, latent = vae.reconstruct(model.eval(), tok, inputs, device)
        results.extend(decoded)
    return dict(_scores(results, train_smiles, compute_fcd), latent=latent, overflow_as_failures=overflow)


def _validate(model, tok, val, device, amp, *, full=False, train_smiles=None, smoke=False):
    # val_len256 is checked against the <=256 subset before training. Decode
    # once so the same row always has exactly the same prediction in both panels.
    with amp():
        results, latent = vae.reconstruct(model, tok, val, device)
    short = [r for r in results if r["ref_len"] + 2 <= 256]
    if full:
        def score(rows):
            return _scores(rows, train_smiles, not smoke)
    else:
        score = vae.diagnostic_scores
    return dict(val_len256=score(short), val_len384=score(results), latent=latent)


@torch.inference_mode()
def latent_stats(model, canonical, device, amp):
    """Population moments over the full, *unweighted* canonical training pool."""
    total = torch.zeros((1, model.num_latents, model.latent_dim), device=device, dtype=torch.float64)
    squares = torch.zeros_like(total)
    with amp():
        for batch in vae.batches(sorted(canonical, key=len)):
            src = pad_sequence(batch, batch_first=True).to(device)
            mu = model.encode(src)[0].double()
            total += mu.sum(0)
            squares += mu.square().sum(0)
    mean = total / len(canonical)
    var = (squares / len(canonical) - mean.square()).clamp_min(0)
    if not (torch.isfinite(mean).all() and torch.isfinite(var).all()):
        raise FloatingPointError("Nonfinite EMA posterior moments")
    return dict(z_mean=mean.float().cpu(), z_std=var.sqrt().float().cpu(),
                active_dims=int((var > 0.01).sum()), count=len(canonical), split="unlabeled")


def microbatches(batch, token_budget=32768):
    """Bound activation memory at long lengths without changing the B=256 objective.

    CE is normalized by non-padding tokens; KL by molecules; invariance by pairs.
    Return independent weights since they need not be equal for a given slice.
    """
    target = batch["dec_target_ids"]
    n = len(target)
    width = max(target.size(1), batch["enc_input_ids"].size(1))
    indices = batch.get("pair_indices")
    if indices is not None:
        width += batch["aug_input_ids"].size(1) // 2
    size = max(1, token_budget // width)
    if n <= size:
        yield batch, 1., 1., 1.
        return
    tokens = target[:, 1:].count_nonzero().item()
    for i in range(0, n, size):
        end = min(n, i + size)
        part = {k: batch[k][i:end] for k in ("enc_input_ids", "dec_target_ids")}
        inv = 0.
        if indices is not None:
            mask = (indices >= i) & (indices < end)
            if mask.any():
                part["pair_indices"] = indices[mask] - i
                part["aug_input_ids"] = batch["aug_input_ids"][mask]
                inv = len(part["pair_indices"]) / len(indices)
        ce = part["dec_target_ids"][:, 1:].count_nonzero().item() / tokens
        yield part, ce, (end-i)/n, inv


def _epoch(model, ema, optimizer, scheduler, scaler, device, amp, loader, c, epoch, step, progress):
    start = time.monotonic()
    beta, inv = vae.weights(epoch, c)
    totals = {}
    pairs = skips = micro_steps = 0
    params, avg_params = list(model.parameters()), list(ema.parameters())
    # BF16 uses no loss scaler. Check the norm on-device before fused AdamW,
    # so non-finite gradients abort the run without a sync every iteration.
    async_guard = device.type == "cuda" and not scaler.is_enabled() and hasattr(torch, "_assert_async")
    for i, batch in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        pairs += len(batch.get("pair_indices", ()))
        for part, ce, kl, aug in microbatches(batch):
            micro_steps += 1
            inputs = {k: v.to(device, non_blocking=True) for k, v in part.items()}
            with amp():
                losses = model.compute_loss(**inputs, kl_beta=beta*kl/ce, inv_weight=inv*aug/ce)
            scaler.scale(losses["loss"] * ce).backward()
            weights = dict(loss=ce, recon_loss=ce, kl_loss=kl, kl_raw=kl, inv_loss=aug)
            for k, value in losses.items():
                totals[k] = totals.get(k, 0.) + value.detach() * weights[k]
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, c["grad_clip"],
                                              error_if_nonfinite=not (scaler.is_enabled() or async_guard))
        if async_guard:
            torch._assert_async(torch.isfinite(norm), "Nonfinite VAE gradient norm")
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            skips += 1
            if skips > 10:
                raise FloatingPointError("Repeated AMP overflows")
            continue
        scheduler.step()
        step += 1
        with torch.no_grad():
            torch._foreach_lerp_(avg_params, params, 1-c["ema_decay"])
        if i == 1 or i % 100 == 0 or i == len(loader):
            progress(dict(phase="vae", epoch=epoch, batch=i, batches=len(loader), global_step=step,
                          planned_epochs=c["epochs"], loss=totals["loss"].item()/i, grad=norm.item(),
                          elapsed=time.monotonic()-start, lr=scheduler.get_last_lr()[0]))
    row = {k: v.item()/len(loader) for k, v in totals.items()}
    row.update(epoch=epoch, phase="vae", global_step=step, seconds=time.monotonic()-start,
               planned_epochs=c["epochs"], samples=len(loader.dataset), pairs=pairs, micro_steps=micro_steps,
               lr=scheduler.get_last_lr()[0], kl_beta=beta, inv_weight=inv, amp_skips=skips)
    return step, row


def _config(config, smoke):
    raw = copy.deepcopy(config) if isinstance(config, dict) else vae.load_config(config or CONFIG)
    # Alignment and the backbone revision do not participate in the VAE fit.
    cfg = {k: raw[k] for k in ("project", "data", "chem_vae")}
    if smoke:
        small = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
        for section in cfg:
            cfg[section].update(small[section])
        cfg["chem_vae"].update(validate=[1], warmup_steps=0, paired_fraction=1.,
                               chebi_repeats=1, long_repeats=1)
    c = cfg["chem_vae"]
    if (cfg["data"]["representation"] != "selfies" or c.get("grad_accum", 1) != 1
            or not smoke and cfg["data"]["max_mol_len"] != 384):
        raise ValueError("Expected native SELFIES-384 and one optimizer step per effective batch")
    return cfg


def run(root, smoke=False, *, config=None, auto_resume=False, resume=None, workers=12):
    root = Path(root)
    report = root / "runs" / RUN / "metrics.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    with (report.parent / "train.lock").open("a") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _fit(root, report, smoke, _config(config, smoke), auto_resume, resume, workers)


def _fit(root, report, smoke, cfg, auto_resume, resume, workers):
    start = time.monotonic()
    c, seed = cfg["chem_vae"], cfg["project"]["seed"]
    dest = root / "checkpoints" / RUN
    latest, candidate, best = (dest / name for name in ("latest.pt", "candidate.pt", "best.pt"))
    stats_path = root / CACHE / "latent_stats.pt"
    if auto_resume and latest.exists():
        resume = latest
    if not auto_resume and not resume and any(p.exists() for p in (latest, best, report)):
        raise FileExistsError("An M9 VAE run exists; use --auto-resume")

    device = torch.device("cpu" if smoke else "cuda")
    if smoke:
        torch.set_num_threads(1)
        tok = vae.tiny_data()[0]
        source = dict(synthetic=True)
    else:
        _space(root, 0)
        verify(root)
        vocab = root / CORPUS / VOCAB
        tok = vae.MoleculeTokenizer.load(vocab)
        views_info = _prepare_views(root, tok, cfg, workers)
        source = dict(corpus_sha256=_sha(root / MANIFEST), vocab_sha256=_sha(vocab),
                      views_sha256=views_info["sha256"], views=views_info["found"])
    dtype, scale = vae.resolve_amp_dtype(cfg["project"]["precision"], device)
    source.update(amp=str(dtype), tf32=enable_tf32(device))
    if auto_resume and report.exists():
        old = json.loads(report.read_bytes())
        if old["source"] != source or old["config"] != cfg:
            raise ValueError("Changed M9 VAE source or configuration")
        if old["training_complete"]:
            if _sha(best) != old["best_sha256"] or _sha(stats_path) != old["stats_sha256"]:
                raise ValueError("Completed VAE checkpoint or stats changed")
            return old
        if not resume and old["history"]:
            raise ValueError("Incomplete VAE without rolling checkpoint")
    if not resume and (best.exists() or stats_path.exists()):
        raise ValueError("Refusing to overwrite orphaned M9 EMA or latent statistics")

    def amp():
        return torch.amp.autocast(device.type, dtype=dtype, enabled=not smoke)

    if not smoke:
        _space(root, 3)
    vae.set_seed(seed)
    samples, canonical, val, union = _training_data(root, tok, cfg, smoke)
    if not smoke and len(canonical) != views_info["count"]:
        raise ValueError("View cache and unlabeled pool differ")
    model = PerceiverChemVAEXL(tok, cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    parameters = sum(p.numel() for p in model.parameters())
    sample_count = len(samples)
    steps = math.ceil(sample_count/c["batch_size"]) * c["epochs"]
    warm, floor = c["warmup_steps"], c["min_lr"]/c["lr"]

    def schedule(i):
        if i < warm:
            return (i+1)/warm
        t = min(1., (i-warm)/max(1, steps-warm-1))
        return floor + (1-floor) * (1+math.cos(math.pi*t))/2

    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"],
                                  fused=not smoke)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=scale, init_scale=4096)
    step, history, winner = 0, [], {}

    def promote():
        # Commit latest first. A crash before the best rename can then be
        # repaired from the candidate, while the previous best remains intact.
        if not best.exists() or _sha(best) != winner["sha256"]:
            if not candidate.exists() or _sha(candidate) != winner["sha256"]:
                raise ValueError("Missing winning M9 VAE")
            candidate.replace(best)

    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        extra = state["extra"]
        if state["config"] != cfg or extra["source"] != source:
            raise ValueError("Changed VAE config or corpus")
        history, winner, step = extra["history"], extra["winner"], state["global_step"]
        if len(history) != state["epoch"] or history[-1]["global_step"] != step:
            raise ValueError("Broken VAE training history")
        for obj, name in zip((model, ema, optimizer, scheduler, scaler),
                             ("model", "ema", "optimizer", "scheduler", "scaler"), strict=True):
            obj.load_state_dict(state[name])
        start -= extra["elapsed"]
        del state
        if winner:
            promote()

    def peak():
        return 0. if smoke else torch.cuda.max_memory_allocated()/2**20

    def summary():
        return dict(run=RUN, config=cfg, source=source, history=history, winner=winner, global_step=step,
                    elapsed=time.monotonic()-start, training_complete=False, parameters=parameters,
                    peak_vram_mb=max([peak()] + [r["peak_vram_mb"] for r in history]),
                    unique_molecules=len(canonical), samples=sample_count, planned_steps=steps)

    def progress(row):
        if not smoke:
            _space(root, 3)
        row["peak_vram_mb"] = peak()
        _emit(**row)
        live = summary()
        live.update(progress=row, global_step=row["global_step"])
        vae.write_json(report, live)

    _emit(phase="ready", samples=len(samples), unique_molecules=len(canonical), vocab=tok.vocab_size,
          planned_steps=steps, source=source, parameters=parameters, resume_step=step)
    for epoch in range(len(history)+1, c["epochs"]+1):
        vae.set_seed(seed+epoch)
        paired = c["paired_fraction"] if vae.weights(epoch, c)[1] else 0.
        loader = vae.loader(samples, c["batch_size"], cfg["data"]["smiles_aug_prob"],
                            seed+epoch, paired, not smoke)
        step, row = _epoch(model, ema, optimizer, scheduler, scaler, device, amp, loader,
                           c, epoch, step, progress)
        del loader
        if not smoke:
            _space(root, 3)
        if epoch in c["validate"]:
            row.update(_validate(ema, tok, val, device, amp))
            scores = row["val_len384"]
            score = [scores["exact_match"], scores["morgan_fts"]]
            if not winner or score > winner["score"]:
                vae.save_checkpoint(candidate, ema, ema_model=ema, epoch=epoch, global_step=step,
                                    best_metric=score[0], config=cfg,
                                    extra=dict(vocab=tok.token_to_id, source=source, score=score))
                winner = dict(score=score, epoch=epoch, sha256=_sha(candidate))
        row["peak_vram_mb"] = peak()
        history.append(row)
        _emit(**row)
        vae.save_checkpoint(latest, model, optimizer, scheduler, scaler, ema, epoch, step,
                            winner.get("score", [None])[0], cfg,
                            extra=dict(source=source, history=history, winner=winner,
                                       elapsed=time.monotonic()-start))
        if winner:
            promote()
        vae.write_json(report, summary())

    del optimizer, scheduler, model, ema, samples
    ema = encoder(tok, cfg, device, best)
    _emit(phase="latent_stats", best_epoch=winner["epoch"], count=len(canonical))
    stats = latent_stats(ema, canonical, device, amp)
    stats.update(source=source, stage1_sha256=winner["sha256"])
    if not smoke:
        _space(root, 1)
    atomic_save(stats, stats_path)
    saved = read_pt(stats_path)
    if any(not torch.equal(stats[k], saved[k]) for k in ("z_mean", "z_std")):
        raise ValueError("M9 latent statistics changed on disk")
    final = summary()
    final.update(_validate(ema, tok, val, device, amp, full=True, train_smiles=union, smoke=smoke))
    final.update(training_complete=True, active_dims=stats["active_dims"], elapsed=time.monotonic()-start,
                 best_epoch=winner["epoch"], best_sha256=winner["sha256"], stats_sha256=_sha(stats_path))
    vae.write_json(report, final)
    _emit(phase="complete", global_step=step, best_epoch=winner["epoch"], val_len256=final["val_len256"],
          val_len384=final["val_len384"], active_dims=stats["active_dims"], elapsed=final["elapsed"])
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--auto-resume", action="store_true")
    group.add_argument("--resume", type=Path)
    args = parser.parse_args()
    options = dict(auto_resume=args.auto_resume, resume=args.resume, workers=args.workers, config=args.config)
    if args.smoke_test and args.work_root is None:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            result = run(Path(tmp), True, **options)
    else:
        result = run(args.work_root or Path(os.environ["WORK_ROOT"]), args.smoke_test, **options)
    if args.smoke_test and result["global_step"] != 2:
        raise RuntimeError("Expected two CPU optimizer steps")
