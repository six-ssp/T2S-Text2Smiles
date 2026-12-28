"""Train Stage 1 with paired SELFIES and evaluate the best EMA reconstruction."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t2s.data.tokenizer import MoleculeTokenizer
from t2s.models.chem_vae import PerceiverChemVAE
from t2s.utils.checkpoint import load_checkpoint, save_checkpoint
from t2s.utils.config import load_config, resolve_amp_dtype, set_seed
from t2s.utils.chemistry import evaluate_smiles_predictions, selfies_to_canonical_smiles
from prepare_views import TRAIN, VIEWS, digest, enumerate_views, read_rows


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def load_data(folder, limit):
    stats = json.loads((folder / "data_stats.json").read_text())
    cache = json.loads((folder / "aug_manifest.json").read_text())
    vocab = folder / "vocab_selfies.json"
    params = cache["params"]
    if (params["limit"] != limit or params["vocab_sha256"] != digest(vocab)
            or params["train_sha256"] != stats["manifest"][TRAIN]["sha256"]
            or digest(folder / VIEWS) != cache["sha256"]):
        raise ValueError("View cache mismatch; rerun prepare_views.py")

    def verified(name):
        if digest(folder / name) != stats["manifest"][name]["sha256"]:
            raise ValueError(f"M0 manifest mismatch: {name}")
        return list(read_rows(folder / name))

    train = verified(TRAIN)
    val = verified("val.jsonl")
    heldout = {r["inchikey"] for r in val}
    test = "test_rdkit.jsonl" if "test_rdkit.jsonl" in stats["manifest"] else "test.jsonl"
    heldout.update(r["inchikey"] for r in verified(test))
    if heldout.intersection(r["inchikey"] for r in train):
        raise ValueError("InChIKey leakage")
    for row, entry in zip(train, read_rows(folder / VIEWS), strict=True):
        if row["cid"] != entry["cid"]:
            raise ValueError("Misaligned view cache")
        row["views"] = entry["views"]
    return MoleculeTokenizer.load(vocab), train, val, cache


def tiny_data():
    from selfies import encoder

    train = [dict(smiles=s, selfies=encoder(s), views=[encoder(s[::-1])])
             for s in ("CCO", "CCN", "CCCO", "CCCN", "CCCCO", "CCCCN", "CO", "CN")]
    val = [dict(smiles=s, selfies=encoder(s)) for s in ("CCOC", "CCNC", "CCCCCO")]
    return MoleculeTokenizer().fit(r["selfies"] for r in train), train, val, {}


def encode_rows(tok, train, val, limit):
    def ids(text):
        tokens = tok.tokenize(text)
        if len(tokens) + 2 > limit:
            return None
        return torch.tensor([tok.bos_id, *(tok.token_to_id.get(t, tok.unk_id) for t in tokens), tok.eos_id])

    samples = []
    for row in train:
        canonical = ids(row["selfies"])
        if canonical is None:
            continue
        views = [ids(v) for v in row["views"]]
        if any(v is None or tok.unk_id in v for v in [canonical, *views]):
            raise ValueError("Unexpected overflow or OOV in cached training inputs")
        samples.append((canonical, views))
    for row in val:
        row["ids"] = ids(row["selfies"])
    return samples, [r for r in val if r["ids"] is not None]


def loader(samples, batch_size, probability, seed, paired, cuda):
    """Shuffle within 8-token buckets, then mix batches across all lengths."""
    rng = random.Random(seed)
    buckets = {}
    for target, views in samples:
        other = rng.choice(views) if views else target
        src, pair = (other, target) if rng.random() < probability else (target, other)
        length = max(len(target), len(other))
        buckets.setdefault((length - 1) // 8, []).append((src, target, pair, bool(views)))
    ordered = []
    for key in sorted(buckets):
        rng.shuffle(buckets[key])
        ordered.extend(buckets[key])
    batches = [range(i, min(i + batch_size, len(ordered))) for i in range(0, len(ordered), batch_size)]
    rng.shuffle(batches)

    def collate(rows):
        src, target, other, mask = zip(*rows)
        result = dict(enc_input_ids=pad_sequence(src, batch_first=True),
                      dec_target_ids=pad_sequence(target, batch_first=True))
        if paired:
            result.update(aug_input_ids=pad_sequence(other, batch_first=True), pair_mask=torch.tensor(mask))
        return result

    return DataLoader(ordered, batch_sampler=batches, collate_fn=collate, pin_memory=cuda)


def weights(epoch, c):
    ramp = min(1., max(0., (epoch - c["kl_warmup_start_epoch"]) / c["kl_warmup_epochs"]))
    return ramp * c["kl_beta_max"], ramp * c["inv_loss_weight"]


def batches(rows, size=256):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


@torch.inference_mode()
def reconstruct(model, tok, rows, device):
    means, kls, results = [], [], []
    for batch in batches(sorted(rows, key=lambda r: len(r["ids"]))):
        src = pad_sequence([r["ids"] for r in batch], batch_first=True).to(device)
        mu, lv = model.encode(src)
        means.append(mu.float().flatten(1).cpu())
        kls.append(model.kl_per_dim(mu, lv).mean((1, 2)).cpu())
        z = model.reparameterize(mu, lv, deterministic=True)
        decoded = model.decode_greedy(z, tok.bos_id, tok.eos_id).tolist()
        for row, seq in zip(batch, decoded):
            text = tok.decode(seq)
            pred = selfies_to_canonical_smiles(text) if "<unk>" not in text else None
            results.append(dict(ref=row["smiles"], pred=pred or "", ref_len=len(row["ids"]) - 2,
                                pred_len=len(tok.tokenize(text))))
    mu = torch.cat(means)
    stats = dict(mu_mean=mu.mean().item(), mu_std=mu.std(unbiased=False).item(),
                 active_dims=int((mu.var(0, unbiased=False) > 0.01).sum()),
                 kl_raw=torch.cat(kls).mean().item())
    return results, stats


def quick_scores(results):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    valid = exact = 0
    total = 0.
    for row in results:
        if row["pred"]:
            valid += 1
            exact += row["pred"] == row["ref"]
            a, b = (morgan.GetFingerprint(Chem.MolFromSmiles(row[k])) for k in ("ref", "pred"))
            total += DataStructs.TanimotoSimilarity(a, b)
    return dict(val_exact_512=exact / len(results), val_morgan_512=total / max(1, valid),
                val_valid_512=valid / len(results), quick_count=len(results))


@torch.inference_mode()
def probe(model, tok, val, seed, device, smoke):
    pairs = []
    seen = set()
    for i, row in enumerate(random.Random(seed).sample(val, len(val))):
        if row["smiles"] in seen or tok.unk_id in row["ids"]:
            continue
        views = enumerate_views(row, tok, model.max_len, seed + i, count=1)
        if views:
            seen.add(row["smiles"])
            pairs.append((row["ids"], torch.tensor(tok.encode(views[0], max_len=model.max_len))))
        if len(pairs) == 500:
            break
    if not smoke and len(pairs) != 500:
        raise ValueError(f"Only found {len(pairs)} eligible validation pairs")

    def encode(items):
        return model.encode(pad_sequence(items, batch_first=True).to(device))[0].flatten(1).float()

    cosine, distance = [], []
    for batch in batches(pairs, 64):
        a, b = map(encode, zip(*batch))
        cosine.append(torch.cosine_similarity(a, b))
        distance.append((a - b).norm(dim=1))
    return dict(count=len(pairs), mean_cosine=torch.cat(cosine).mean().item(),
                mean_l2=torch.cat(distance).mean().item())


def full_eval(model, tok, train, val, kept, seed, device, amp, smoke):
    with amp():
        results, stats = reconstruct(model, tok, kept, device)
        invariance = probe(model, tok, kept, seed, device, smoke)
    failures = [r for r in results if r["pred"] != r["ref"]]
    random.Random(seed).shuffle(failures)
    overflow = [dict(ref=row["smiles"], pred="") for row in val if row["ids"] is None]

    def score(rows):
        metrics = evaluate_smiles_predictions([r["pred"] for r in rows], [r["ref"] for r in rows],
                                              compute_fcd=not smoke)
        unique = {r["pred"] for r in rows if r["pred"]}
        metrics["novelty"] = len(unique.difference(r["smiles"] for r in train)) / max(1, len(unique))
        return dict(count=len(rows), **metrics)

    return dict(val_len256=score(results), val_all=score(results + overflow),
                overflow_as_failures=len(overflow), invariance=invariance,
                latent=stats, failures=failures[:5])


def train_epoch(model, ema, optimizer, scheduler, scaler, amp, data, epoch, step, c, device):
    beta, inv = weights(epoch, c)
    start = time.monotonic()
    accum = c["grad_accum"]
    totals = {}
    skipped = 0
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(data):
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with amp():
            losses = model.compute_loss(**inputs, kl_beta=beta, inv_weight=inv)
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.) + value.detach()
        group = min(accum, len(data) - (i // accum) * accum)
        scaler.scale(losses["loss"] / group).backward()
        if (i + 1) % accum and i + 1 < len(data):
            continue
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scaler.get_scale() < scale:
            skipped += 1
            print(f"AMP skipped batch {i}, new scale={scaler.get_scale()}", flush=True)
            if skipped > 10:
                raise FloatingPointError("Repeated FP16 overflow")
            continue
        scheduler.step()
        step += 1
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - c["ema_decay"])
        if i % 100 == 0 or i + 1 == len(data):
            avg = totals["loss"].item() / (i + 1)
            if not math.isfinite(avg):
                raise FloatingPointError("Nonfinite training objective")
            print(f"epoch={epoch} batch={i+1}/{len(data)} loss={avg:.5f} grad={norm.item():.3g} "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
    report = {k: v.item() / len(data) for k, v in totals.items()}
    report.update(epoch=epoch, global_step=step, seconds=time.monotonic()-start,
                  lr=scheduler.get_last_lr()[0], kl_beta=beta, inv_weight=inv, amp_skips=skipped)
    return step, report


def run(cfg, root, args):
    smoke = args.smoke_test
    device = torch.device("cpu" if smoke else "cuda")
    seed = cfg["project"]["seed"]
    set_seed(seed)
    c, d = cfg["chem_vae"], cfg["data"]
    if d["representation"] != "selfies" or d.get("train_split", TRAIN) != TRAIN:
        raise ValueError("Stage 1 requires SELFIES and train_no_leak")
    limit = d["max_mol_len"]
    dtype, enabled = resolve_amp_dtype(cfg["project"]["precision"], device)
    if not smoke and (not torch.cuda.is_available() or dtype != torch.float16):
        raise RuntimeError("Expected CUDA FP16 training")

    def amp():
        return torch.amp.autocast(device.type, dtype=dtype, enabled=enabled)

    save = root / "checkpoints/stage1_vae"
    latest, best = save / "latest.pt", save / "best.pt"
    metrics = root / "runs/stage1_vae/metrics.json"
    tok, train, val, cache = tiny_data() if smoke else load_data(root / "data/chebi20", limit)
    samples, kept = encode_rows(tok, train, val, limit)
    summary = dict(train_total=len(train), train_kept=len(samples), train_filtered=len(train)-len(samples),
                   train_with_views=sum(bool(v) for _, v in samples), val_total=len(val), val_kept=len(kept),
                   val_unk=sum(tok.unk_id in r["ids"] for r in kept), cache=cache)
    print(summary, flush=True)
    quick = random.Random(seed).sample(kept, min(512, len(kept)))
    keys = ("d_model", "n_heads", "n_enc_layers", "n_dec_layers", "d_ff", "dropout",
            "num_latents", "latent_dim", "num_bottleneck_layers", "kl_free_bits")
    model = PerceiverChemVAE(tok.vocab_size, tok.pad_id, limit, **{k: c[k] for k in keys}).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"], fused=enabled)
    updates = math.ceil(len(samples) / (c["batch_size"] * c["grad_accum"]))
    total = updates * c["epochs"]
    warm = 0 if smoke else updates
    floor = c["min_lr"] / c["lr"]

    def schedule(t):
        if t < warm:
            return (t + 1) / warm
        return floor + (1-floor) * (1 + math.cos(math.pi * (t-warm) / (total-warm))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=enabled, init_scale=4096)
    first, step, high, best_epoch = 1, 0, -1., 0
    history = []
    resume = args.resume or (latest if args.auto_resume and latest.exists() else None)
    if resume:
        meta = load_checkpoint(resume, model, optimizer, scheduler, scaler, ema)
        if meta["config"] != cfg or meta["extra"]["data"] != summary:
            raise ValueError("Resume configuration or dataset changed")
        first, step, high = meta["epoch"] + 1, meta["global_step"], meta["best_metric"]
        history, best_epoch = meta["extra"]["history"], meta["extra"]["best_epoch"]
        print("Resumed", resume, first, step, high, flush=True)

    def report():
        return dict(data=summary, history=history, best_epoch=best_epoch, best_metric=high,
                    config=cfg, parameters=sum(p.numel() for p in model.parameters()))

    for epoch in range(first, c["epochs"] + 1):
        set_seed(seed + epoch)
        data = loader(samples, c["batch_size"], d["smiles_aug_prob"], seed + epoch,
                      weights(epoch, c)[1] > 0, enabled)
        step, row = train_epoch(model, ema, optimizer, scheduler, scaler, amp, data, epoch, step, c, device)
        if enabled:
            row["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
        if epoch % 5 == 0 or epoch == c["epochs"]:
            with amp():
                results, stats = reconstruct(ema, tok, quick, device)
            row.update(quick_scores(results), **stats)
            if row["val_exact_512"] > high:
                high, best_epoch = row["val_exact_512"], epoch
                # Deployment weights only. Aliased EMA tensors serialize once.
                save_checkpoint(best, ema, ema_model=ema, epoch=epoch, global_step=step,
                                best_metric=high, config=cfg, extra={"vocab": tok.token_to_id})
        print(json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
        save_checkpoint(latest, model, optimizer, scheduler, scaler, ema, epoch, step, high, cfg,
                        extra=dict(history=history, best_epoch=best_epoch, data=summary))
        write_json(metrics, report())

    meta = load_checkpoint(best, ema)
    if meta["epoch"] != best_epoch or meta["best_metric"] != high:
        raise ValueError("Best checkpoint and training history disagree")
    final = full_eval(ema, tok, train, val, kept, seed, device, amp, smoke)
    write_json(metrics, {**report(), **final, "best_sha256": digest(best)})
    print(json.dumps(final, allow_nan=False), flush=True)
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--config", type=Path)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--auto-resume", action="store_true")
    resume.add_argument("--resume", type=Path)
    args = parser.parse_args()
    name = "smoke_cpu" if args.smoke_test else "default_t4"
    cfg = load_config(args.config or ROOT / f"configs/{name}.yaml")
    if args.smoke_test:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            assert run(cfg, Path(tmp), args) == 2
    else:
        run(cfg, Path(os.environ.get("WORK_ROOT", cfg["project"]["work_root"])), args)


if __name__ == "__main__":
    main()
