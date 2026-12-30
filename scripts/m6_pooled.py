"""M6-1B: frozen M5-1 pooled FP16 text only, in eligible source-file order."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from cache_latents_v3 import feature_hash, features, order_hash, tokenizer_hash
from m6_splits import COUNTS, LOCK, M6Data, load_splits
from stage2_data import atomic_save, read_pt, vae
from train_align import Alignment, features as legacy_features, retrieval

CACHE = "latent_cache/m6_pooled_v2"
ALIGN = "checkpoints/stage5_align_v2/best.pt"
MLP = "checkpoints/stage3a_mlp_v2/best.pt"
METRICS = "runs/stage5_align_v2/metrics.json"
PINS = {
    ALIGN: "d0ff70e9f7ec740453ad27cfbbde3481b028fcee5a0ef7bd09a3d45adcd7fe32",
    MLP: "06c9d3f851766e25979131daf17634440992842e3ac58c73e533502e7495c66d",
    METRICS: "f164aa9b4293f0d1fa8d63c92d347cb81de377f5f4d79d9beeb8ede9ab20277e",
}
SPLITS_SHA = "6d2bcf74069cac98a45261e3a2965a3b75a4e6943bc100a3354b2fa667280fdc"
VAL = "val_len256"


def locked_report(root):
    for name, sha in PINS.items():
        if vae.digest(root / name) != sha:
            raise ValueError("Changed M5-1 asset: " + name)
    report = json.loads((root / METRICS).read_bytes())
    mlp = report["mlp_v2"]
    pub = report["pubchemstm"]
    if (report["best_sha256"] != PINS[ALIGN] or mlp["best_sha256"] != PINS[MLP]
            or mlp["provenance"]["stage2_sha256"] != PINS[ALIGN]
            or mlp["provenance"]["stage1_sha256"] != LOCK["checkpoints/stage1_vae_v2/best_a.pt"]
            or mlp["provenance"]["stats_sha256"] != LOCK["latent_cache/latent_stats.pt"]
            or pub["sha256"] != LOCK["data/pubchemstm/pubchemstm_clean.jsonl"]
            or pub["split_sha256"][vae.TRAIN] != LOCK["data/chebi20/" + vae.TRAIN]):
        raise ValueError("M5-1 / M6 lineage mismatch")
    return report


def _inputs(root, rows, smoke):
    if set(rows) != set(COUNTS):
        raise ValueError("Expected only the five M6 training/validation partitions")
    if smoke:
        nc, np = len(rows["train_no_D"]), len(rows["pubchem_train_no_D"])
        idx = dict(train_no_D=list(range(1, nc+1)), pubchem_train_no_D=list(range(2, np+2)),
                   fold_chebi=[0], fold_pubchem=[1], retention=[0])
        return idx, dict(splits_sha256="smoke", prior_lineage="synthetic"), None
    splits, sha = load_splits(root)
    if sha != SPLITS_SHA or any(len(rows[k]) != n for k, n in COUNTS.items()):
        raise ValueError("Wrong M6-1B splits")
    report = locked_report(root)
    prov = report["mlp_v2"]["provenance"]
    source = dict(splits_sha256=sha, audit=splits["audit"], prior_lineage="m5_v2",
                  align_sha256=PINS[ALIGN], stage2_sha256=PINS[ALIGN], mlp_sha256=PINS[MLP],
                  metrics_sha256=PINS[METRICS], mlp_provenance=prov, stage1_sha256=prov["stage1_sha256"],
                  stats_sha256=prov["stats_sha256"], align_path=ALIGN, mlp_path=MLP)
    return splits["indices"], source, report


def _sources(rows, idx):
    """Invert the sealed partition; never identify duplicate ChEBI rows by key alone."""
    d = rows["fold_d"]
    n = len(idx["fold_chebi"])

    def restore(indices, parts):
        if sorted(indices) != list(range(len(parts))):
            raise ValueError("Incomplete source permutation")
        out = [None] * len(parts)
        for i, row in zip(indices, parts, strict=True):
            out[i] = row
        return out

    return {VAL: rows[VAL],
            "train_no_leak": restore(idx["train_no_D"] + idx["fold_chebi"], rows["train_no_D"] + d[:n]),
            "pubchemstm": restore(idx["pubchem_train_no_D"] + idx["fold_pubchem"] + idx["retention"],
                                  rows["pubchem_train_no_D"] + d[n:] + rows["retention"])}


def _read(path, info, rows, width):
    if (info["count"] != len(rows) or info["order_sha256"] != order_hash(rows)
            or vae.digest(path) != info["sha256"]):
        raise ValueError("Changed pooled shard or row order: " + path.name)
    batch = read_pt(path)
    if set(batch) != {"e_text"}:
        raise ValueError("Only e_text can enter the pooled cache")
    x = batch["e_text"]
    if x.shape != (len(rows), width) or x.dtype != torch.float16 or not torch.isfinite(x).all():
        raise ValueError("Invalid pooled embedding: " + path.name)
    return x


def load_pooled(root, rows, *, smoke=False):
    """Verify all inputs and gather the three shards back into exact M6 split order."""
    idx, source, report = _inputs(root, rows, smoke)
    folder = root / CACHE
    meta = json.loads((folder / "manifest.json").read_bytes())
    sources = _sources(rows, idx)
    if (any(meta[k] != v for k, v in source.items()) or set(meta["splits"]) != set(sources)
            or meta["splits"][VAL]["online_bit_exact_rows"] != len(rows[VAL])
            or report and not _matches(meta["retrieval"][VAL]["locked_replay"], report[VAL])):
        raise ValueError("Stale or incomplete pooled export")
    width = report["config"]["alignment"]["align_dim"] if report else 64
    tensors = {k: _read(folder / f"{k}.pt", meta["splits"][k], group, width)
               for k, group in sources.items()}
    c, p = tensors["train_no_leak"], tensors["pubchemstm"]
    return meta, dict(train_no_D=c[idx["train_no_D"]], pubchem_train_no_D=p[idx["pubchem_train_no_D"]],
                      fold_d=torch.cat((c[idx["fold_chebi"]], p[idx["fold_pubchem"]])),
                      retention=p[idx["retention"]], val_len256=tensors[VAL])


def _matches(actual, expected):
    return actual.keys() == expected.keys() and all(
        abs(actual[k]-v) <= (1e-6 if k.startswith("mean_") else 0.) for k, v in expected.items())


def _validation(model, data, tokens, z, text, mol, report):
    # Independent per-batch online replay. No archival M5 tensor hashes are available.
    replay = list(features(model, data, tokens, z))
    for name, x in (("e_text", text), ("e_mol", mol)):
        online = torch.cat([b[name] for b in replay])
        if not torch.equal(x.view(torch.uint8), online.view(torch.uint8)):
            raise ValueError("Online/offline FP16 mismatch: " + name)
    scores = retrieval(text, mol, data.val)
    full = scores[VAL]
    out = dict(full=full, retrieval_64=scores["retrieval_64"], features_sha256=feature_hash(text, mol),
               locked_replay=full, locked_replay_mode="per_batch")
    if report and not _matches(full, report[VAL]):
        # M5's generator crossed autocast boundaries. Replay *only* for diagnosis;
        # these vectors are never written or used as hybrid inputs (see RESULTS.md).
        legacy = list(legacy_features(model, data, tokens, z))
        old = retrieval(*(torch.cat([b[k] for b in legacy]) for k in ("e_text", "e_mol")))
        if not _matches(old, report[VAL]):
            raise ValueError(f"Locked M5-1 validation replay failed: {old} vs {report[VAL]}")
        out.update(locked_replay=old, locked_replay_mode="legacy_validation_only",
                   delta_hits={k: round((full[k]-v)*len(text)) for k, v in old.items() if "_r@" in k})
    return out


def export(root, smoke=False):
    start = time.monotonic()
    cfg = (vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml") if smoke
           else locked_report(root)["config"])
    vae.set_seed(cfg["project"]["seed"])
    data = M6Data(root, cfg, smoke)
    folder = root / CACHE
    complete = folder / "manifest.json"
    if complete.exists():
        return load_pooled(root, data.rows, smoke=smoke)[0]
    idx, source, report = _inputs(root, data.rows, smoke)
    model = Alignment(data).eval()
    if not smoke:
        state = read_pt(root / ALIGN)
        if state["config"] != cfg or state["extra"]["provenance"] != report["provenance"]:
            raise ValueError("Stale M5-1 alignment")
        model.load_state_dict(state["model"])
        del state
    meta = dict(source, splits={}, retrieval={}, tokenizer_sha256=tokenizer_hash(model),
                precision="smoke_cpu" if smoke else "per_batch_cuda_fp16")
    # Use only the already prepared validation chemistry for retrieval, never write z/sequence.
    z = data.prepare()["val"] if (root / "data/m6/chem.pt").exists() else data._encode(
        data.model(), [r["ids"] for r in data.val])
    for name, rows in _sources(data.rows, idx).items():
        text = torch.empty(len(rows), cfg["alignment"]["align_dim"], dtype=torch.float16)
        mol = []
        offset = 0
        for part in vae.batches(rows, 8192):
            tokens = model.tokenize(part)
            order = list(range(len(tokens)))
            if name == "pubchemstm":
                order.sort(key=lambda i: len(tokens[i]))
            for batch in features(model, data, [tokens[i] for i in order], z if name == VAL else None):
                count = len(batch["e_text"])
                text[offset:offset+count] = batch["e_text"]
                offset += count
                if name == VAL:
                    mol.append(batch["e_mol"])
            if name == "pubchemstm":
                text[offset-len(part):offset] = text[offset-len(part):offset][torch.tensor(order).argsort()]
            print(name, offset, "/", len(rows), flush=True)
        path = folder / f"{name}.pt"
        atomic_save(dict(e_text=text), path)
        info = dict(sha256=vae.digest(path), count=len(rows), shapes=dict(e_text=list(text.shape)),
                    order_sha256=order_hash(rows), bytes=path.stat().st_size)
        restored = _read(path, info, rows, text.size(1))
        if offset != len(rows) or not torch.equal(restored.view(torch.uint8), text.view(torch.uint8)):
            raise ValueError("Incomplete disk replay: " + name)
        if name == VAL:
            meta["retrieval"][name] = _validation(model, data, tokens, z, restored, torch.cat(mol), report)
            info["online_bit_exact_rows"] = len(rows)
            print(json.dumps(meta["retrieval"]), flush=True)
        meta["splits"][name] = info
    meta["seconds"] = time.monotonic() - start
    vae.write_json(complete, meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            assert export(Path(tmp), True) == export(Path(tmp), True)
    else:
        result = export(Path(os.environ["WORK_ROOT"]))
        print(json.dumps(result, allow_nan=False), flush=True)
