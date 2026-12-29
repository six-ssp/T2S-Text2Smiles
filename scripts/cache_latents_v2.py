"""Export pooled M5-1 text embeddings only; reuse the locked M2 chemical targets."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch

from stage2_data import ChemicalData, atomic_save, check_standardized, read_pt, vae
from train_align import Alignment, features, retrieval


ALIGN_RUN = "stage5_align_v2"
CACHE = "latent_cache_v2"


def checked_split(folder, name, rows, cfg, sha256):
    path = folder / f"{name}.pt"
    if vae.digest(path) != sha256:
        raise ValueError(f"Changed compact shard: {name}")
    shard = read_pt(path)
    c = cfg["chem_vae"]
    shapes = {"e_text": (len(rows), cfg["alignment"]["align_dim"])}
    if name != "pubchemstm":
        shapes["z_norm"] = (len(rows), c["num_latents"], c["latent_dim"])
    if set(shard) != {"cids", *shapes} or shard["cids"] != [r["cid"] for r in rows]:
        raise ValueError(f"Unexpected fields or CID order: {name}")
    for k, shape in shapes.items():
        x = shard[k]
        if x.shape != shape or x.dtype != torch.float16 or not torch.isfinite(x).all():
            raise ValueError(f"Invalid compact tensor: {name}/{k}")
    return shard


def locked_targets(root, name, rows, paths):
    """Memory map old shards: never materialize their multi-GB sequence tensors."""
    chunks, offset = [], 0
    for p in paths:
        if Path(p).parent != Path(name):
            raise ValueError(f"Unexpected M2 path: {p}")
        src = torch.load(root / "latent_cache" / p, map_location="cpu", weights_only=True, mmap=True)
        z = src["z_norm"]
        group = rows[offset:offset + len(z)]
        for key, col in (("cids", "cid"), ("descriptions", "description"), ("smiles", "smiles")):
            if src[key] != [r[col] for r in group]:
                raise ValueError(f"M2 row mismatch in {p}: {key}")
        chunks.append(z.clone())
        offset += len(z)
    if offset != len(rows):
        raise ValueError(f"Wrong M2 row count: {name}")
    return torch.cat(chunks)


@torch.inference_mode()
def pubchem_text(model, data, rows):
    # Bucket long descriptions in bounded chunks; scatter back to the JSONL order.
    out = torch.empty(len(rows), data.cfg["alignment"]["align_dim"], dtype=torch.float16)
    size = data.cfg["alignment"]["batch_size"]
    with data.amp():
        for start in range(0, len(rows), 8192):
            tokens = model.tokenize(rows[start:start+8192])
            order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
            for idx in vae.batches(order, size):
                pooled, _ = model.text(*model.inputs(tokens, idx))
                out[start + torch.tensor(idx)] = model.project.encode_text(pooled).half().cpu()
            print("PubChemSTM text", start + len(tokens), "/", len(rows), flush=True)
    return out


def export(root, smoke=False):
    folder = root / CACHE
    complete = folder / "manifest.json"
    best = root / "checkpoints" / ALIGN_RUN / "best.pt"
    stats = root / "latent_cache/latent_stats.pt"
    if smoke:
        cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
    else:
        report = json.loads((root / "runs" / ALIGN_RUN / "metrics.json").read_text())
        if vae.digest(best) != report["best_sha256"]:
            raise ValueError("Changed or unfinished M5 alignment")
        state = read_pt(best)
        cfg = state["config"]
    vae.set_seed(cfg["project"]["seed"])
    data = ChemicalData(root, cfg, smoke, export_only=not smoke)
    model = Alignment(data).eval()
    test, _ = data.test_for_export()
    if smoke:
        vae.save_checkpoint(best, model, config=cfg)
        bundle = data.prepare()
        test.append(dict(data.val[1], cid="test2"))
        tiny = dict(train_no_leak=bundle["train"], val_len256=bundle["val"],
                    test_len256=bundle["val"][:len(test)])
        pub = [dict(cid=str(i), description=s) for i, s in enumerate(("a long sentence", "short"))]
    else:
        model.load_state_dict(state["model"])
        del state
        path = root / "latent_cache/manifest.json"
        lock = json.loads((root / "runs/stage3_eval/lock.json").read_text())["lock"]["provenance"]
        m2 = json.loads(path.read_text())
        if (vae.digest(path) != lock["manifest"] or m2["stage1_sha256"] != data.lock["sha256"]
                or vae.digest(stats) != m2["summary"]["stats_sha256"]):
            raise ValueError("M2 cache, VAE or statistics changed")
        source = root / "data/pubchemstm"
        pub_meta = json.loads((source / "manifest.json").read_text())
        clean = source / "pubchemstm_clean.jsonl"
        if (vae.digest(clean) != pub_meta["sha256"] or any(pub_meta["overlap"].values())
                or vae.digest(source / "z_norm.pt") != pub_meta["z_norm_sha256"]
                or pub_meta["stage1_sha256"] != data.lock["sha256"]
                or pub_meta["stats_sha256"] != vae.digest(stats)):
            raise ValueError("PubChemSTM inputs changed")
        pub = [dict(cid=r["cid"], description=r["description"]) for r in vae.read_rows(clean)]
        if not pub or len(pub) != pub_meta["count"]:
            raise ValueError("Unexpected PubChemSTM count")
    meta = dict(stage1_sha256=data.lock["sha256"], stage2_sha256=vae.digest(best),
                stats_sha256=vae.digest(stats), splits={}, retrieval={}, test_evaluation_only=True)
    if not smoke:
        meta.update(pubchemstm_sha256=pub_meta["sha256"], pubchemstm_z_norm_sha256=pub_meta["z_norm_sha256"],
                    m2_manifest_sha256=lock["manifest"])
    complete.unlink(missing_ok=True)
    for name, rows in (("train_no_leak", data.train), ("val_len256", data.val),
                       ("test_len256", test), ("pubchemstm", pub)):
        batch = dict(cids=[r["cid"] for r in rows])
        if name == "pubchemstm":
            batch["e_text"] = pubchem_text(model, data, rows)
        else:
            z = tiny[name] if smoke else locked_targets(root, name, rows, m2["shards"][name])
            if name == "train_no_leak":
                check_standardized(z)
            chunks = list(features(model, data, model.tokenize(rows), z))
            batch.update(z_norm=z, e_text=torch.cat([x["e_text"] for x in chunks]))
        path = folder / f"{name}.pt"
        atomic_save(batch, path)
        sha = vae.digest(path)
        restored = checked_split(folder, name, rows, cfg, sha)
        shapes = {k: list(v.shape) for k, v in batch.items() if k != "cids"}
        if any(not torch.equal(restored[k], batch[k]) for k in shapes):
            raise ValueError(f"Disk replay mismatch: {name}")
        meta["splits"][name] = dict(sha256=sha, count=len(rows), shapes=shapes)
        if name in ("val_len256", "test_len256"):
            scores = retrieval(restored["e_text"], torch.cat([x["e_mol"] for x in chunks]), rows)
            meta["retrieval"][name] = dict(full=scores["val_len256"], retrieval_64=scores["retrieval_64"])
        print(name, meta["splits"][name], flush=True)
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
