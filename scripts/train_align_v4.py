"""M7 alignment: frozen 48×32 targets, broad→hard BERT, pooled-only export.

No sequence shards. Only ChEBI training rows have randomized views or local
negatives. Validation, retention and the external pool never enter hard mining.
"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from stage2_data import atomic_save, encode, normalize, read_pt, vae
from stage3 import emit
from cache_latents_v3 import feature_hash, features, order_hash, tokenizer_hash
import m6_negatives
from m6_splits import hash_list, verify_z
from m7_common import M7Data, headroom
from train_align import Alignment, retrieval
from train_align_v3 import Targets, fit

RUN = "stage7_align_v4"
CACHE = f"latent_cache/{RUN}"
SPLITS = ("train_no_leak", "external", "val_len256", "retention")


def chemical_shard(data, meta, name):
    if name not in SPLITS:
        raise ValueError("Reserved chemical split")
    info = meta["splits"][name]
    path = data.root / CACHE / "chem" / f"{name}.pt"
    if vae.digest(path) != info["sha256"] or order_hash(data.rows[name]) != info["order_sha256"]:
        raise ValueError(f"Changed chemical targets: {name}")
    z = read_pt(path)
    verify_z(z, len(data.rows[name]), data.stats["z_mean"].shape[-2:])
    return z


def _prepare(data, blocked, source, workers):
    folder = data.root / CACHE / "chem"
    start = time.monotonic()
    net = data.model()
    meta = dict(source=source, splits={})

    def standardized(ids):
        mu = encode(net, ids, data.device, data.amp)
        z = normalize(mu, data.stats).half()
        verify_z(z, len(ids), data.stats["z_mean"].shape[-2:])
        return z

    for name in SPLITS:
        rows = data.rows[name]
        z = standardized([r["ids"] for r in rows])
        path = folder / f"{name}.pt"
        atomic_save(z, path)
        meta["splits"][name] = dict(sha256=vae.digest(path), order_sha256=order_hash(rows),
                                    count=len(rows), shape=list(z.shape))
        if name == "train_no_leak":
            std, mean = torch.std_mean(z.float(), dim=0, correction=0)
            meta["train_stats"] = dict(max_abs_mean=mean.abs().max().item(),
                                       max_std_error=(std-1).abs().max().item())
        emit(run=RUN, phase="encode", split=name, count=len(rows), elapsed=time.monotonic()-start)
    samples, _ = vae.encode_rows(data.tok, data.train, [], data.limit)
    counts = torch.tensor([len(group) for _, group in samples])
    flat = [item for _, group in samples for item in group]
    if len(counts) != len(data.train) or counts.max() > 4:
        raise ValueError("Invalid ChEBI augmentation pool")
    views = torch.zeros(len(counts), 4, *data.stats["z_mean"].shape[-2:], dtype=torch.float16)
    if flat:
        views[torch.arange(4) < counts[:, None]] = standardized(flat)
    atomic_save(dict(views=views, counts=counts), folder / "views.pt")
    meta["views_sha256"] = vae.digest(folder / "views.pt")
    del net, views
    # The M6 miner validates the edited graph, stereo sites, key, vocabulary
    # and exact SELFIES round trip. It ranks real neighbours on these anchors only.
    keys = [r["inchikey"] for r in data.train]
    if data.smoke:
        # Recreate the same synthetic, frozen VAE inside the miner.
        vae.set_seed(source["seed"])
    edits = m6_negatives._build(data, data.train, keys, blocked, data.stats, source, workers)
    atomic_save(edits, folder / "negatives.pt")
    meta["negatives_sha256"] = vae.digest(folder / "negatives.pt")
    meta["elapsed"] = time.monotonic()-start
    vae.write_json(folder / "manifest.json", meta)


def prepare(data, workers=64):
    """Precompute compact chemical features once; do not retain the VAE for training."""
    folder = data.root / CACHE / "chem"
    path = folder / "manifest.json"
    external = data.rows["external"]
    external_keys = {r["inchikey"] for r in external}
    positives = data.train_keys | external_keys
    if (positives & data.deny or data.train_keys & external_keys or len(external_keys) != len(external)
            or not {r["inchikey"] for r in data.train} <= data.train_keys
            or (not data.smoke and len(data.train) != 26015)):
        raise ValueError("Invalid or leaking M7 alignment pool")
    blocked = positives | data.deny
    source = dict(inputs=data.source, seed=data.cfg["project"]["seed"], dtype=str(data.dtype),
                  rdkit=m6_negatives.rdBase.rdkitVersion, selfies=version("selfies"),
                  blocked_sha256=hash_list(sorted(blocked)))
    if not path.exists():
        if not data.smoke:
            headroom(data.root, 4, verbose=True)
        _prepare(data, blocked, source, 1 if data.smoke else workers)
    meta = json.loads(path.read_bytes())
    if (meta["source"] != source or vae.digest(folder / "views.pt") != meta["views_sha256"]
            or vae.digest(folder / "negatives.pt") != meta["negatives_sha256"]):
        raise ValueError("Changed M7 chemical inputs or negatives")
    cache = read_pt(folder / "views.pt")
    if (cache["counts"].tolist() != [len(r.get("views", [])) for r in data.train]
            or not torch.isfinite(cache["views"]).all()):
        raise ValueError("Invalid ChEBI view cache")
    z = {name: chemical_shard(data, meta, name) for name in SPLITS}
    cache.update(train=z["train_no_leak"], val=z["val_len256"],
                 all=torch.cat([z["train_no_leak"], z["external"]]))
    edits = read_pt(folder / "negatives.pt")
    summary = dict(edits["summary"], sha256=meta["negatives_sha256"])
    verify_z(edits["z_norm"], summary["variants"], data.stats["z_mean"].shape[-2:])
    if (summary["source"] != source or summary["overlap"] or summary["count"] != len(data.train)
            or any(v["inchikey"] in blocked for group in edits["variants"] for v in group)):
        raise ValueError("Leaking or incomplete M7 hard negatives")
    cache["targets"] = Targets(data.train + external, edits, cache["train"])
    emit(run=RUN, phase="prepared", negatives=summary, views=int(cache["counts"].sum()),
         train_stats=meta["train_stats"], elapsed=meta["elapsed"])
    return cache, summary


def pooled(data, meta, name):
    """The hybrid sees FP16 text vectors, never a posterior latent."""
    if name not in SPLITS:
        raise ValueError("Reserved pooled split")
    info = meta["splits"][name]
    path = data.root / CACHE / f"{name}.pt"
    rows = data.rows[name]
    if vae.digest(path) != info["sha256"] or order_hash(rows) != info["order_sha256"]:
        raise ValueError(f"Changed compact shard: {name}")
    x = read_pt(path)
    if set(x) != {"e_text"}:
        raise ValueError("Expected only pooled text")
    verify_z(x["e_text"], len(rows), (data.cfg["alignment"]["align_dim"],))
    return rows, x["e_text"]


def _tokens(model, rows):
    return [t for chunk in vae.batches(rows, 4096) for t in model.tokenize(chunk)]


def export(data, model, report, val_z):
    start = time.monotonic()
    folder = data.root / CACHE
    if not data.smoke:
        headroom(data.root, 1, verbose=True)
    state = read_pt(data.stage2)
    if (state["extra"]["phase"] != "hard" or state["config"] != data.cfg
            or state["extra"]["provenance"] != report["provenance"]):
        raise ValueError("Wrong alignment selection or lineage")
    model.load_state_dict(state["model"])
    del state
    meta = dict(splits={}, stage2_sha256=report["best_sha256"], provenance=report["provenance"])
    for name in SPLITS:
        rows = data.rows[name]
        tokens = _tokens(model, rows)
        text = torch.cat([b["e_text"] for b in features(model, data, tokens)])
        path = folder / f"{name}.pt"
        atomic_save(dict(e_text=text), path)
        info = dict(sha256=vae.digest(path), order_sha256=order_hash(rows),
                    count=len(rows), shape=list(text.shape), bytes=path.stat().st_size)
        meta["splits"][name] = info
        _, restored = pooled(data, meta, name)
        if not torch.equal(restored.view(torch.uint8), text.view(torch.uint8)):
            raise ValueError(f"Disk precision drift: {name}")
        if name == "val_len256":
            live = list(features(model, data, tokens, val_z))
            online, mol = (torch.cat([b[k] for b in live]) for k in ("e_text", "e_mol"))
            replay = dict(retrieval(restored, mol), features_sha256=feature_hash(restored, mol))
            if (not torch.equal(online.view(torch.uint8), restored.view(torch.uint8))
                    or replay != report["val_len256"]):
                raise ValueError("Online/cached full validation retrieval drift")
            meta.update(val_len256=replay, online_bit_exact_rows=len(rows))
        emit(run=RUN, phase="export", split=name, **info)
    vae.write_json(folder / "manifest.json", meta)
    chemistry = json.loads((folder / "chem/manifest.json").read_bytes())
    report.update(compact_sha256=vae.digest(folder / "manifest.json"),
                  compact_bytes=sum(split["bytes"] for split in meta["splits"].values()),
                  preparation_seconds=chemistry["elapsed"], train_stats=chemistry["train_stats"],
                  online_bit_exact_rows=meta["online_bit_exact_rows"], export_seconds=time.monotonic()-start)
    vae.write_json(data.root / "runs" / RUN / "metrics.json", report)
    emit(run=RUN, phase="verified", val_len256=meta["val_len256"],
         best_sha256=report["best_sha256"], compact_sha256=report["compact_sha256"],
         online_bit_exact_rows=meta["online_bit_exact_rows"], export_seconds=report["export_seconds"])


def run(data, resume=None, auto=False, *, workers=64, stop_after_broad=False):
    latest = data.stage2.with_name("latest.pt")
    report_path = data.root / "runs" / RUN / "metrics.json"
    cfg = data.cfg
    if auto and latest.exists():
        resume = latest
    if not (auto or resume) and (latest.exists() or data.stage2.exists()):
        raise FileExistsError("Use --auto-resume to continue")
    vae.set_seed(cfg["project"]["seed"])
    cache, summary = prepare(data, workers)
    if data.enabled:
        torch.cuda.empty_cache()
    vae.set_seed(cfg["project"]["seed"])
    model = Alignment(data)
    c = cfg["alignment"]
    if not data.smoke:
        backbone = model.text.backbone
        if (len(backbone.encoder.layer) != 12 or c["freeze_text_layers"] != 0
                or not all(p.requires_grad for p in backbone.parameters())):
            raise ValueError("Expected 12 unfrozen BERT layers, embeddings and pooler")
    source = dict(inputs=data.source, chem_sha256=vae.digest(data.root / CACHE / "chem/manifest.json"),
                  tokenizer_sha256=tokenizer_hash(model), text_model_name=c["text_model_name"],
                  text_model_revision=c.get("text_model_revision", "synthetic"))
    emit(run=RUN, phase="init", **source)
    report = json.loads(report_path.read_bytes()) if report_path.exists() else {}
    if not (auto and report.get("complete")):
        tokens = _tokens(model, data.train + data.rows["external"])
        step = fit(data, model, cache, tokens, model.tokenize(data.val), summary, source,
                   RUN, resume, keep_tail=True, stop_after_broad=stop_after_broad,
                   guard=None if data.smoke else headroom)
        if stop_after_broad:
            return step
        report = json.loads(report_path.read_bytes())
    if (not report["complete"] or report["config"] != cfg or report["provenance"] != source
            or report["best_sha256"] != vae.digest(data.stage2)):
        raise ValueError("Incomplete or changed M7 alignment")
    if "compact_sha256" in report:
        path = data.root / CACHE / "manifest.json"
        if vae.digest(path) != report["compact_sha256"]:
            raise ValueError("Changed pooled manifest")
        meta = json.loads(path.read_bytes())
        for name in SPLITS:
            pooled(data, meta, name)
    else:
        export(data, model, report, cache["val"])
    return report["global_step"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--workers", type=int, default=64)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = M7Data(Path(tmp), True)
            assert run(data, stop_after_broad=True) == 1
            assert run(data, auto=True) == 2
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        run(M7Data(Path(os.environ["WORK_ROOT"])), args.resume, args.auto_resume, workers=args.workers)


if __name__ == "__main__":
    main()
