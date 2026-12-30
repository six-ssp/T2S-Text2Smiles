"""Validation-only v3 export. Never materialize sequence features for PubChem or Fold D."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from stage2_data import atomic_save, read_pt, vae
from train_align import Alignment, retrieval


ALIGN_RUN = "stage6_align_v3"
CACHE = f"latent_cache/{ALIGN_RUN}"
PAIRED = ("train_no_D", "val_len256")
POOLED = ("pubchem_train_no_D", "fold_d", "retention")


def configuration(smoke=False):
    folder = vae.ROOT / "configs"
    cfg = vae.load_config(folder / ("smoke_cpu.yaml" if smoke else "default_t4.yaml"))
    c = cfg["alignment"]
    c.update(vae.load_config(folder / "m6_1.yaml")["alignment"])
    c["gradient_checkpointing"] = False
    if smoke:
        for p in c["phases"].values():
            p.update(epochs=1, validate=[1])
    c["epochs"] = sum(p["epochs"] for p in c["phases"].values())
    return cfg


def tokenizer_hash(model):
    if model.tokenizer is None:
        return "smoke"
    return hashlib.sha256(json.dumps(model.tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def features(model, data, tokens, z=None, *, sequence=False):
    """Canonical row order and the same batch shape, precision and padding online/offline."""
    if z is not None and len(z) != len(tokens):
        raise ValueError("Mismatched text/chemical features")
    model.eval()
    for idx in vae.batches(range(len(tokens)), data.cfg["alignment"]["batch_size"]):
        # Do not yield inside the autocast region (M5's first-batch-only precision bug).
        with data.amp():
            ids, mask = model.inputs(tokens, idx)
            pooled, seq = model.text(ids, mask)
            out = dict(e_text=model.project.encode_text(pooled).half().cpu())
            if z is not None:
                chem = z[idx.start:idx.stop].to(data.device, dtype=torch.float32)
                out["e_mol"] = model.project.encode_chem(chem).half().cpu()
            if sequence:
                length = data.cfg["data"]["max_cache_text_len"]
                pad = max(0, length - ids.size(1))
                out.update(text_seq=F.pad(seq[:, :length].half(), (0, 0, 0, pad)).cpu(),
                           text_pad_mask=F.pad(~mask[:, :length].bool(), (0, pad), value=True).cpu())
        yield out


def validate(model, data, tokens, z):
    chunks = list(features(model, data, tokens, z))
    text, mol = (torch.cat([b[k] for b in chunks]) for k in ("e_text", "e_mol"))
    return dict(retrieval(text, mol), features_sha256=feature_hash(text, mol))


def feature_hash(text, mol):
    digest = hashlib.sha256(text.contiguous().numpy().tobytes())
    digest.update(mol.contiguous().numpy().tobytes())
    return digest.hexdigest()


def order_hash(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps([row[k] for k in ("cid", "inchikey", "description")],
                            ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    return h.hexdigest()


def checked_split(folder, name, rows, cfg, sha256):
    if name not in PAIRED + POOLED:
        raise ValueError("Reserved v3 split")
    path = folder / f"{name}.pt"
    if vae.digest(path) != sha256:
        raise ValueError(f"Changed compact shard: {name}")
    shard = read_pt(path)
    c = cfg["chem_vae"]
    shapes = {"e_text": (len(rows), cfg["alignment"]["align_dim"])}
    if name in PAIRED:
        shapes["z_norm"] = (len(rows), c["num_latents"], c["latent_dim"])
    if set(shard) != {"cids", *shapes} or shard["cids"] != [r["cid"] for r in rows]:
        raise ValueError(f"Unexpected fields or CID order: {name}")
    for k, shape in shapes.items():
        x = shard[k]
        if x.shape != shape or x.dtype != torch.float16 or not torch.isfinite(x).all():
            raise ValueError(f"Invalid compact tensor: {name}/{k}")
    return shard


def _export_split(folder, name, z, data, model, meta):
    rows = data.rows[name]
    tokens = model.tokenize(rows)
    paired = name in PAIRED
    if paired != (z is not None):
        raise ValueError("Expected chemical targets on train_no_D and validation only")
    cfg = data.cfg
    compact = dict(cids=[r["cid"] for r in rows])
    compact["e_text"] = torch.empty((len(rows), cfg["alignment"]["align_dim"]), dtype=torch.half)
    if paired:
        compact["z_norm"] = z.contiguous().clone()
        meta["shards"][name] = []
    length = cfg["data"]["max_cache_text_len"]
    start = 0
    for i, batch in enumerate(features(model, data, tokens, z, sequence=paired)):
        stop = start + len(batch["e_text"])
        compact["e_text"][start:stop] = batch["e_text"]
        if paired:
            batch.update(cids=compact["cids"][start:stop], z_norm=z[start:stop].clone(),
                         smiles=[r["smiles"] for r in rows[start:stop]])
            mask = torch.arange(length) >= torch.tensor([len(t) for t in tokens[start:stop]])[:, None]
            if not torch.equal(batch["text_pad_mask"], mask):
                raise ValueError(f"Invalid sequence mask: {name}/{i}")
            if (batch["text_seq"].shape != (stop-start, length, cfg["alignment"]["text_in_dim"])
                    or not torch.isfinite(batch["text_seq"]).all()
                    or not torch.isfinite(batch["e_mol"]).all()):
                raise ValueError(f"Bad sequence or molecule tensor: {name}/{i}")
            relative = f"{name}/{i:05d}.pt"
            atomic_save(batch, folder / relative)
            meta["shards"][name].append(relative)
            meta["shard_sha256"][relative] = vae.digest(folder / relative)
        start = stop
        if start % 8192 == 0:
            print(name, start, "/", len(rows), flush=True)
    if start != len(rows):
        raise ValueError("Incomplete v3 cache")
    path = folder / f"{name}.pt"
    atomic_save(compact, path)
    sha = vae.digest(path)
    restored = checked_split(folder, name, rows, cfg, sha)
    shapes = {k: list(v.shape) for k, v in compact.items() if k != "cids"}
    if any(not torch.equal(restored[k], compact[k]) for k in shapes):
        raise ValueError("Compact disk replay mismatch")
    if paired:
        shapes.update(text_seq=[len(rows), length, cfg["alignment"]["text_in_dim"]],
                      text_pad_mask=[len(rows), length])
    info = dict(sha256=sha, count=len(rows), shapes=shapes, order_sha256=order_hash(rows))
    if name == "val_len256":
        # A separate online pass must reproduce every cached FP16 feature, not just top-k.
        mol = []
        replay = features(model, data, tokens, z, sequence=True)
        for path, online in zip(meta["shards"][name], replay, strict=True):
            shard = read_pt(folder / path)
            for key, tensor in online.items():
                if not torch.equal(shard[key].view(torch.uint8), tensor.view(torch.uint8)):
                    raise ValueError(f"Online precision drift: {path}/{key}")
            mol.append(shard["e_mol"])
        mol = torch.cat(mol)
        stats = retrieval(restored["e_text"], mol, rows)
        stats["val_len256"]["features_sha256"] = feature_hash(restored["e_text"], mol)
        info["online_bit_exact_rows"] = len(rows)
        meta["retrieval"][name] = dict(full=stats["val_len256"], retrieval_64=stats["retrieval_64"])
    meta["splits"][name] = info
    print(name, info, flush=True)


def export(root, smoke=False):
    from m6_splits import M6Data

    folder = root / CACHE
    complete = folder / "manifest.json"
    best = root / "checkpoints" / ALIGN_RUN / "best.pt"
    cfg = configuration(smoke)
    vae.set_seed(cfg["project"]["seed"])
    data = M6Data(root, cfg, smoke)
    bundle = data.prepare()
    model = Alignment(data).eval()
    metrics = root / "runs" / ALIGN_RUN / "metrics.json"
    report = None
    if smoke and not metrics.exists():
        vae.save_checkpoint(best, model, config=cfg)
    else:
        report = json.loads(metrics.read_text())
        if (not report["complete"] or report["config"] != cfg
                or vae.digest(best) != report["best_sha256"]):
            raise ValueError("Incomplete or changed v3 alignment")
        state = read_pt(best)
        source = state["extra"]["provenance"]
        if (state["extra"]["phase"] != "hard" or state["config"] != cfg
                or source != report["provenance"] or source["chebi"] != bundle["provenance"]
                or source["tokenizer_sha256"] != tokenizer_hash(model)
                or source["splits_sha256"] != data.splits_sha256):
            raise ValueError("Training/export sources differ")
        model.load_state_dict(state["model"])
        del state
    meta = dict(stage1_sha256=data.lock["sha256"], stage2_sha256=vae.digest(best),
                tokenizer_sha256=tokenizer_hash(model),
                stats_sha256=vae.digest(root / "latent_cache/latent_stats.pt"),
                splits_sha256=data.splits_sha256, splits={}, retrieval={}, shards={}, shard_sha256={})
    complete.unlink(missing_ok=True)
    targets = dict(train_no_D=bundle["train"], val_len256=bundle["val"])
    for name in PAIRED + POOLED:
        _export_split(folder, name, targets.get(name), data, model, meta)
        if name == "val_len256" and report:
            if meta["retrieval"][name]["full"] != report["val_len256"]:
                raise ValueError("Cached retrieval disagrees with best v3 evaluation")
    vae.write_json(complete, meta)
    print(json.dumps(meta["retrieval"], allow_nan=False), flush=True)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            export(Path(tmp), True)
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        export(Path(os.environ["WORK_ROOT"]))
