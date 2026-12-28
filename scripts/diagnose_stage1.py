"""Reproduce the v1 EMA diagnostic with the original vocabulary and clamp."""
import argparse
import inspect
import json
import os
from pathlib import Path

import torch

from train_chem_vae import (ROOT, PerceiverChemVAE, by_length, diagnostic_scores, digest,
                            encode_rows, load_config, load_data, reconstruct, resolve_amp_dtype,
                            set_seed, tiny_data, train_subset, write_json)


def main(smoke):
    root = ROOT if smoke else Path(os.environ["WORK_ROOT"])
    report = {}
    if smoke:
        torch.set_num_threads(1)
        cfg = load_config(ROOT / "configs/smoke_cpu.yaml")
        tok, train, val, _ = tiny_data()
    else:
        best = root / "checkpoints/stage1_vae/best.pt"
        original = json.loads((root / "runs/stage1_vae/metrics.json").read_text())
        report["best_sha256"] = digest(best)
        if report["best_sha256"] != original["best_sha256"]:
            raise ValueError("Mismatched v1 checkpoint")
        state = torch.load(best, weights_only=True, map_location="cpu")
        cfg = state["config"]
        tok, train, val, _ = load_data(root / "data/chebi20", cfg["data"]["max_mol_len"])
        if state["extra"]["vocab"] != tok.token_to_id:
            raise ValueError("Mismatched v1 vocabulary")
    seed = cfg["project"]["seed"]
    set_seed(seed)
    limit = cfg["data"]["max_mol_len"]
    device = torch.device("cpu" if smoke else "cuda")
    dtype, enabled = resolve_amp_dtype(cfg["project"]["precision"], device)
    params = dict(cfg["chem_vae"], logvar_min=-6., logvar_max=2.)
    keys = inspect.signature(PerceiverChemVAE).parameters
    model = PerceiverChemVAE(tok.vocab_size, tok.pad_id, limit,
                             **{k: v for k, v in params.items() if k in keys}).to(device).eval()
    if not smoke:
        model.load_state_dict(state["model"])
    _, kept = encode_rows(tok, [], val, limit)
    with torch.amp.autocast(device.type, dtype=dtype, enabled=enabled):
        sample, _ = reconstruct(model, tok, train_subset(tok, train, limit, seed), device)
        results, stats = reconstruct(model, tok, kept, device)
    report.update(seed=seed, latent=stats, train_512=diagnostic_scores(sample),
                  val_len256=diagnostic_scores(results), length_buckets=by_length(results))
    if not smoke:
        write_json(root / "runs/stage1_vae/v1_diag.json", report)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    main(parser.parse_args().smoke_test)
