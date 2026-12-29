"""Export canonical FP16 Stage 3 shards after final validation; no test retrieval."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import torch

from stage2_data import (ChemicalData, atomic_save, check_standardized, denormalize,
                         encode, normalize, read_pt, vae)
from train_align import Alignment, RUN, features, retrieval, run


@torch.inference_mode()
def decode_check(data, model, mu, z, stats):
    tok = data.tok

    def decode(raw):
        with data.amp():
            ids = model.decode_greedy(raw.to(data.device, dtype=data.dtype), tok.bos_id, tok.eos_id)
        texts = [tok.decode(row) for row in ids.tolist()]
        return [vae.selfies_to_canonical_smiles(s) if "<unk>" not in s else None for s in texts]

    n = min(32, len(z))
    original = decode(mu[:n])
    restored = decode(denormalize(z[:n], stats))
    refs = [r["smiles"] for r in data.val[:n]]
    result = dict(count=n, identical=sum(a == b for a, b in zip(original, restored)),
                  original_exact=sum(a == b for a, b in zip(original, refs)),
                  restored_exact=sum(a == b for a, b in zip(restored, refs)))
    if original != restored:
        raise ValueError(f"FP16 roundtrip changed validation reconstructions: {result}")
    return result


def export_split(folder, name, rows, before, z, model, data):
    tokens = model.tokenize(rows)
    batch_size = data.cfg["alignment"]["batch_size"]
    files, offset = [], 0
    for i, batch in enumerate(features(model, data, tokens, z, cache=True)):
        count = len(batch["e_text"])
        group = rows[offset:offset+count]
        batch.update(z_norm=z[offset:offset+count].clone(), cids=[r["cid"] for r in group],
                     smiles=[r["smiles"] for r in group], descriptions=[r["description"] for r in group])
        path = folder / name / f"{i:05d}.pt"
        atomic_save(batch, path)
        files.append(str(path.relative_to(folder)))
        offset += count
    if offset != len(rows):
        raise ValueError("Shard count mismatch")
    c = data.cfg["alignment"]
    length = data.cfg["data"]["max_cache_text_len"]
    shapes = dict(z_norm=list(z.shape), e_mol=[offset, c["align_dim"]], e_text=[offset, c["align_dim"]],
                  text_seq=[offset, length, c["text_in_dim"]], text_pad_mask=[offset, length])
    summary = dict(before=before, kept=offset, shapes=shapes, shards=len(files),
                   text_truncated=sum(len(t) > length for t in tokens))
    # Independent disk pass. Retain only small tensors, never the whole token cache.
    collect = {key: [] for key in ("z_norm", "e_mol", "e_text")}
    for i, filename in enumerate(files):
        shard = read_pt(folder / filename)
        lo = i*batch_size
        group = rows[lo:lo+batch_size]
        for key, field in [("cids", "cid"), ("smiles", "smiles"), ("descriptions", "description")]:
            if shard[key] != [r[field] for r in group]:
                raise ValueError(f"{name} metadata order mismatch")
        for k, shape in shapes.items():
            tensor = shard[k]
            dtype = torch.bool if k == "text_pad_mask" else torch.float16
            if tensor.dtype != dtype or list(tensor.shape) != [len(group), *shape[1:]]:
                raise ValueError(f"Bad {k} layout")
            if dtype != torch.bool and not torch.isfinite(tensor).all():
                raise FloatingPointError(f"Nonfinite {name}/{k}")
        lengths = torch.tensor([len(t) for t in tokens[lo:lo+batch_size]])
        if not torch.equal(shard["text_pad_mask"], torch.arange(length) >= lengths[:, None]):
            raise ValueError("Pad mask mismatch")
        for k in collect:
            collect[k].append(shard[k])
    tensors = {k: torch.cat(chunks) for k, chunks in collect.items()}
    if not torch.equal(z, tensors["z_norm"]):
        raise ValueError("Latent disk replay mismatch")
    summary["finite"] = True
    print(name, summary, flush=True)
    return summary, files, tensors


def export(data):
    root, cfg = data.root, data.cfg
    metrics = root / "runs" / RUN / "metrics.json"
    report = json.loads(metrics.read_text())
    best = root / "checkpoints" / RUN / "best.pt"
    if report["config"] != cfg or vae.digest(best) != report["best_sha256"]:
        raise ValueError("Stage 2 checkpoint/config changed")
    model = Alignment(data)
    state = read_pt(best)
    if data.export_only:
        # Augmented views were only used for training. Check their recorded digest
        # against the checkpoint, but never regenerate them or refit statistics.
        cache = json.loads((root / "runs/stage1_vae_v2/metrics.json").read_text())["data"]["cache"]
        sources = {**data.sources, vae.VIEWS: cache["sha256"]}
        provenance = dict(stage1_sha256=data.lock["sha256"], sources=sources, limit=data.limit)
    else:
        bundle = data.prepare()
        provenance = bundle["provenance"]
    if state["extra"]["provenance"] != provenance:
        raise ValueError("Checkpoint and chemical data mismatch")
    model.load_state_dict(state["model"])
    del state
    folder = root / "latent_cache"
    hashes = dict(stage1_sha256=data.lock["sha256"], stage2_sha256=report["best_sha256"])
    if data.export_only:
        if vae.digest(folder / "latent_stats.pt") != report["cache"]["stats_sha256"]:
            raise ValueError("Restored latent statistics changed")
    else:
        atomic_save(dict(bundle["stats"], **hashes), folder / "latent_stats.pt")
    stats = read_pt(folder / "latent_stats.pt")
    if any(stats[k] != v for k, v in hashes.items()):
        raise ValueError("Stats provenance mismatch")
    complete = folder / "manifest.json"
    complete.unlink(missing_ok=True)
    ema = data.model()
    summary, files = {}, {}
    for name in ("train_no_leak", "val_len256", "test_len256"):
        if name == "train_no_leak":
            rows, before = data.train, data.train_before
        elif name == "val_len256":
            rows, before = data.val, data.val_before
        else:
            rows, before = data.test_for_export()
        mu = encode(ema, [r["ids"] for r in rows], data.device, data.amp)
        z = normalize(mu, stats).half()
        info, files[name], restored = export_split(folder, name, rows, before, z, model, data)
        if name == "train_no_leak":
            info["stats"] = check_standardized(restored["z_norm"])
        if name == "val_len256":
            actual = retrieval(restored["e_text"], restored["e_mol"], rows)
            if any(actual[k] != report[k] for k in ("val_len256", "retrieval_64")):
                raise ValueError(f"Cached validation retrieval mismatch: {actual['val_len256']}")
            info.update(retrieval_identical=True,
                        decode=decode_check(data, ema, mu, restored["z_norm"], stats))
        summary[name] = info
    summary["stats_sha256"] = vae.digest(folder / "latent_stats.pt")
    vae.write_json(complete, dict(shards=files, summary=summary, stage1_sha256=data.lock["sha256"],
                                  stage2_sha256=report["best_sha256"], test_evaluation_only=True))
    if data.export_only:
        lock = json.loads((root / "runs/stage3_eval/lock.json").read_text())["lock"]
        if vae.digest(complete) != lock["provenance"]["manifest"]:
            raise ValueError("Regenerated manifest differs from M3")
        print("Verified M3 manifest", vae.digest(complete))
    else:
        vae.write_json(metrics, dict(report, cache=summary))
    print("Cache verified:", summary, flush=True)


def restore_metadata(root):
    """Reconstruct only the metadata consumed by the sealed evaluators."""
    runs = root / "runs"
    m2 = json.loads((runs / RUN / "metrics.json").read_text())
    m3 = json.loads((runs / "stage3_eval/metrics.json").read_text())
    source = m3["lock"]["provenance"]
    if (source["stage1_sha256"] != m2["frozen"]["sha256"] or
            source["stage2_sha256"] != m2["best_sha256"]):
        raise ValueError("M2/M3 provenance mismatch")
    outputs = {"stage1_vae_v2/frozen.json": m2["frozen"],
               "stage3_eval/lock.json": {k: m3[k] for k in
                                         ("lock", "sweep", "rerank", "diversity", "val_oracle")}}
    for run in ("stage3a_mlp", "stage3b_flow"):
        outputs[run + "/metrics.json"] = m3["training"][run]
    for name, payload in outputs.items():
        path = runs / name
        if path.exists() and json.loads(path.read_text()) != payload:
            raise ValueError(f"Refusing to replace different metadata: {name}")
        vae.write_json(path, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--restore", action="store_true", help="Use locked M2 statistics, no training views")
    args = parser.parse_args()
    if args.smoke_test:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = ChemicalData(Path(tmp), vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml"), True)
            assert run(data) == 2
            export(data)
    else:
        root = Path(os.environ["WORK_ROOT"])
        if args.restore:
            restore_metadata(root)
        cfg = json.loads((root / "runs" / RUN / "metrics.json").read_text())["config"]
        export(ChemicalData(root, cfg, False, export_only=args.restore))


if __name__ == "__main__":
    main()
