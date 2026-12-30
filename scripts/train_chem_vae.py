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
from prepare_unlabeled_smiles import MANIFEST, SPLITS, UNLABELED, VOCAB, check_keys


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
             for s in ("CCO", "CCN", "CCCF", "CCCS", "CCCCO", "CCCCP", "CO", "CN")]
    val = [dict(smiles=s, selfies=encoder(s)) for s in ("CCOC", "CCNC", "CCCCCO")]
    return MoleculeTokenizer().fit(r["selfies"] for r in train), train, val, {}


def load_union(root, limit):
    chebi, folder = root / "data/chebi20", root / "data/stage1_unlabeled"
    _, train, val, cache = load_data(chebi, limit)
    meta = json.loads((folder / MANIFEST).read_text())
    if (meta["sha256"] != digest(folder / UNLABELED)
            or meta["vocab_sha256"] != digest(folder / VOCAB)
            or meta["split_sha256"] != {s: digest(chebi / s) for s in SPLITS}):
        raise ValueError("Unlabeled data or vocabulary mismatch")
    extra = list(read_rows(folder / UNLABELED))
    if len(extra) != meta["rows"]:
        raise ValueError("Unlabeled count mismatch")
    check_keys(extra, {s: {r["inchikey"] for r in read_rows(chebi / s)} for s in SPLITS})
    # Views are SELFIES strings (not M0 token IDs); re-encode with the union vocabulary.
    return MoleculeTokenizer.load(folder / VOCAB), train, val, dict(cache, union=meta), extra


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
        views = [ids(v) for v in row.get("views", [])]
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
    paired_batches = set(rng.sample(range(len(batches)), round(len(batches) * paired)))
    batch_ids = iter(range(len(batches)))

    def collate(rows):
        src, target, other, mask = zip(*rows)
        result = dict(enc_input_ids=pad_sequence(src, batch_first=True),
                      dec_target_ids=pad_sequence(target, batch_first=True))
        if next(batch_ids) in paired_batches and any(mask):
            indices = [i for i, valid in enumerate(mask) if valid]
            result.update(aug_input_ids=pad_sequence([other[i] for i in indices], batch_first=True),
                          pair_indices=torch.tensor(indices))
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
    floor_hits = 0
    for batch in batches(sorted(rows, key=lambda r: len(r["ids"]))):
        src = pad_sequence([r["ids"] for r in batch], batch_first=True).to(device)
        mu, lv = model.encode(src)
        floor_hits += int((lv == model.logvar_min).sum())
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
                 logvar_floor_hits=floor_hits, coordinates=mu.numel(),
                 active_dims=int((mu.var(0, unbiased=False) > 0.01).sum()),
                 kl_raw=torch.cat(kls).mean().item())
    return results, stats


def train_subset(tok, train, limit, seed):
    eligible = [r for r in train if len(tok.tokenize(r["selfies"])) + 2 <= limit]
    return [dict(smiles=r["smiles"], ids=torch.tensor(tok.encode(r["selfies"], max_len=limit)))
            for r in random.Random(seed).sample(eligible, min(512, len(eligible)))]


def diagnostic_scores(rows):
    if not rows:
        return dict(count=0, exact_match=None, morgan_fts=None, validity=None)
    scores = quick_scores(rows)
    return dict(count=len(rows), exact_match=scores["val_exact_512"],
                morgan_fts=scores["val_morgan_512"], validity=scores["val_valid_512"])


def by_length(results):
    return {key: diagnostic_scores([r for r in results if lo <= r["ref_len"] <= hi])
            for key, lo, hi in (("<=40", 1, 40), ("41-80", 41, 80),
                                ("81-120", 81, 120), ("121-254", 121, 254))}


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


def full_eval(model, tok, train, val, kept, seed, device, amp, smoke, extra=()):
    with amp():
        results, stats = reconstruct(model, tok, kept, device)
        sample, _ = reconstruct(model, tok, train_subset(tok, train, model.max_len, seed), device)
        invariance = probe(model, tok, kept, seed, device, smoke)
    failures = [r for r in results if r["pred"] != r["ref"]]
    random.Random(seed).shuffle(failures)
    overflow = [dict(ref=row["smiles"], pred="") for row in val if row["ids"] is None]

    def score(rows):
        metrics = evaluate_smiles_predictions([r["pred"] for r in rows], [r["ref"] for r in rows],
                                              compute_fcd=not smoke)
        unique = {r["pred"] for r in rows if r["pred"]}
        unseen = unique.difference(r["smiles"] for r in train)
        metrics["novelty_vs_chebi"] = len(unseen) / max(1, len(unique))
        metrics["novelty"] = len(unseen.difference(r["smiles"] for r in extra)) / max(1, len(unique))
        return dict(count=len(rows), **metrics)

    return dict(val_len256=score(results), val_all=score(results + overflow),
                train_512=diagnostic_scores(sample), length_buckets=by_length(results),
                overflow_as_failures=len(overflow), invariance=invariance,
                latent=stats, failures=failures[:5])


def train_epoch(model, ema, optimizer, scheduler, scaler, amp, data, epoch, step, c, device):
    beta, inv = weights(c["offset"] + epoch, c)
    start = time.monotonic()
    accum = c["grad_accum"]
    totals = {}
    skipped = 0
    paired_batches = pairs = 0
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(data):
        if "pair_indices" in batch:
            paired_batches += 1
            pairs += len(batch["pair_indices"])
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
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"],
                                              error_if_nonfinite=not scaler.is_enabled())
        if torch.isnan(norm):
            raise FloatingPointError("NaN gradient norm")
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
                  paired_batches=paired_batches, pairs=pairs, samples=len(data.dataset),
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

    two_phase = "phase_a" in c
    name = "stage1_vae_v2" if two_phase else "stage1_vae"
    save = root / "checkpoints" / name
    latest, best = save / "latest.pt", save / "best.pt"
    metrics = root / "runs" / name / "metrics.json"
    if smoke:
        tok, train, val, cache = tiny_data()
        extra = [dict(selfies="[N][C][O]", smiles="NCO")] if two_phase else []
    elif two_phase:
        tok, train, val, cache, extra = load_union(root, limit)
    else:
        raise ValueError("Use the two-phase config; v1 artifacts are read-only")
    samples, kept = encode_rows(tok, train, val, limit)
    broad, _ = encode_rows(tok, extra, [], limit)
    if len(broad) != len(extra):
        raise ValueError("Unexpected overflow in unlabeled corpus")
    summary = dict(train_total=len(train), train_kept=len(samples), train_filtered=len(train)-len(samples),
                   train_with_views=sum(bool(v) for _, v in samples), val_total=len(val), val_kept=len(kept),
                   val_unk=sum(tok.unk_id in r["ids"] for r in kept), cache=cache)
    print(summary, flush=True)
    quick = random.Random(seed).sample(kept, min(512, len(kept)))
    keys = ("d_model", "n_heads", "n_enc_layers", "n_dec_layers", "d_ff", "dropout",
            "num_latents", "latent_dim", "num_bottleneck_layers", "kl_free_bits",
            "logvar_min", "logvar_max")
    model = PerceiverChemVAE(tok.vocab_size, tok.pad_id, limit, **{k: c[k] for k in keys if k in c}).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    history, bests = [], {}
    step = 0
    resume = args.resume or (latest if args.auto_resume and latest.exists() else None)
    phase = "A" if two_phase else "B"
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if "optimizer" not in state or state["config"] != cfg or state["extra"]["data"] != summary:
            raise ValueError("Expected latest.pt with matching configuration and dataset")
        phase = state["extra"]["phase"]
        history, bests = state["extra"]["history"], state["extra"]["bests"]
        del state
    elif latest.exists() or best.exists():
        raise FileExistsError("Refusing to overwrite existing training; use --auto-resume")

    def report():
        leader = bests.get(phase, {})
        return dict(data=summary, history=history, phase=phase, bests=bests,
                    best_epoch=leader.get("epoch"), best_metric=leader.get("exact"),
                    config=cfg, parameters=sum(p.numel() for p in model.parameters()))

    while True:
        pretrain = phase == "A"
        dest = save / "best_a.pt" if pretrain else best
        p = dict(c, smiles_aug_prob=d["smiles_aug_prob"], paired_fraction=1., offset=0)
        if pretrain:
            p.update(c["phase_a"])
        else:
            p["offset"] = sum(row["phase"] == "A" for row in history)
        first_data = broad + samples * p["chebi_repeats"] if pretrain else samples
        # Reconstruct the same budget decision on resume, including the first full epoch.
        def budget():
            slow = pretrain and history and history[0]["seconds"] > p["slow_epoch_seconds"]
            if slow:
                return min(p["epochs"], p["slow_epochs"]), broad[:p["slow_unlabeled"]] + samples * p["chebi_repeats"]
            return p["epochs"], first_data

        def updates(data):
            return math.ceil(len(data) / (p["batch_size"] * p["grad_accum"]))

        epochs, active = budget()
        total = updates(first_data) + (epochs - 1) * updates(active)
        warm = 0 if smoke else p["warmup_steps"]
        floor = p["min_lr"] / p["lr"]

        def schedule(t):
            if t < warm:
                return (t + 1) / warm
            progress = min(1., (t - warm) / max(1, total - warm - 1))
            return floor + (1-floor) * (1 + math.cos(math.pi * progress)) / 2

        optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"],
                                      fused=enabled)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        scaler = torch.amp.GradScaler("cuda", enabled=enabled, init_scale=4096)
        epoch = 1
        if resume:
            meta = load_checkpoint(resume, model, optimizer, scheduler, scaler, ema)
            epoch, step = meta["epoch"] + 1, meta["global_step"]
            print("Resumed", resume, phase, epoch, step, flush=True)
            resume = None
        print(f"Phase {phase}: {epochs} epochs, {len(active)} samples", flush=True)
        while epoch <= epochs:
            epoch_seed = seed + p["offset"] + epoch
            set_seed(epoch_seed)
            paired = p["paired_fraction"] if weights(epoch + p["offset"], p)[1] else 0
            data = loader(active, p["batch_size"], p["smiles_aug_prob"], epoch_seed, paired, enabled)
            step, row = train_epoch(model, ema, optimizer, scheduler, scaler, amp, data, epoch, step, p, device)
            row["phase"] = phase
            if enabled:
                row["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
            history.append(row)
            if pretrain and epoch == 1:
                epochs, active = budget()
                total = updates(first_data) + (epochs - 1) * updates(active)
                row.update(planned_epochs=epochs, next_samples=len(active))
            if epoch % p.get("eval_every", 5) == 0 or epoch == epochs:
                with amp():
                    results, stats = reconstruct(ema, tok, quick, device)
                row["train_kl_raw"] = row.pop("kl_raw")
                row.update(quick_scores(results), **stats)
                score = row["val_exact_512"], row["val_morgan_512"]
                prev = bests.get(phase, {})
                if score > (prev.get("exact", -1.), prev.get("morgan", -1.)):
                    save_checkpoint(dest, ema, ema_model=ema, epoch=epoch, global_step=step,
                                    best_metric=score[0], config=cfg,
                                    extra=dict(vocab=tok.token_to_id, phase=phase, morgan=score[1]))
                    bests[phase] = dict(epoch=epoch, exact=score[0], morgan=score[1], sha256=digest(dest))
            print(json.dumps(row, allow_nan=False), flush=True)
            high = bests.get(phase, {}).get("exact", -1.)
            save_checkpoint(latest, model, optimizer, scheduler, scaler, ema, epoch, step, high, cfg,
                            extra=dict(phase=phase, history=history, bests=bests, data=summary))
            write_json(metrics, report())
            epoch += 1

        if digest(dest) != bests[phase]["sha256"]:
            raise ValueError("Best checkpoint and training history disagree")
        load_checkpoint(dest, ema)
        if not pretrain:
            break
        model.load_state_dict(ema.state_dict())
        phase = "B"

    final = full_eval(ema, tok, train, val, kept, seed, device, amp, smoke, extra)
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
