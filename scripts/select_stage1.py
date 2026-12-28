"""Evaluate the Phase A EMA with M1's protocol and lock the full-validation winner."""
import argparse
import inspect
import json
import os
from pathlib import Path

import torch

import train_chem_vae as vae


def encoder(tok, cfg, device, checkpoint=None):
    keys = inspect.signature(vae.PerceiverChemVAE).parameters
    model = vae.PerceiverChemVAE(tok.vocab_size, tok.pad_id, cfg["data"]["max_mol_len"],
                                  **{k: v for k, v in cfg["chem_vae"].items() if k in keys})
    if checkpoint:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["extra"]["vocab"] != tok.token_to_id or state["config"]["chem_vae"] != cfg["chem_vae"]:
            raise ValueError("EMA architecture or vocab mismatch")
        model.load_state_dict(state["ema"])
    return model.eval().requires_grad_(False).to(device)


def winner(a, b):
    def score(report):
        val = report["val_len256"]
        return val["exact_match"], val["morgan_fts"]
    return "best_a.pt" if score(a) > score(b) else "best.pt"


def main(smoke):
    device = torch.device("cpu" if smoke else "cuda")
    if smoke:
        torch.set_num_threads(1)
        cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
        tok, train, val, _ = vae.tiny_data()
        extra, path = [], None
    else:
        root = Path(os.environ["WORK_ROOT"])
        run = root / "runs/stage1_vae_v2"
        save = root / "checkpoints/stage1_vae_v2"
        b = json.loads((run / "metrics.json").read_text())
        cfg = b["config"]
        path = save / "best_a.pt"
        if (vae.digest(path) != b["bests"]["A"]["sha256"]
                or vae.digest(save / "best.pt") != b["best_sha256"]):
            raise ValueError("M1 SHA mismatch")
        tok, train, val, cache, extra = vae.load_union(root, cfg["data"]["max_mol_len"])
        if cache != b["data"]["cache"]:
            raise ValueError("Dataset changed since M1")
    seed = cfg["project"]["seed"]
    vae.set_seed(seed)
    model = encoder(tok, cfg, device, path)
    _, kept = vae.encode_rows(tok, [], val, model.max_len)
    dtype, enabled = vae.resolve_amp_dtype(cfg["project"]["precision"], device)

    def amp():
        return torch.amp.autocast(device.type, dtype=dtype, enabled=enabled)

    a = vae.full_eval(model, tok, train, val, kept, seed, device, amp, smoke, extra)
    if not smoke:
        if any(a[k]["count"] != b[k]["count"] for k in ("val_len256", "val_all")):
            raise ValueError("M1 validation count mismatch")
        a.update(best_sha256=vae.digest(path), best_epoch=b["bests"]["A"]["epoch"], config=cfg)
        vae.write_json(run / "best_a_metrics.json", a)
        name = winner(a, b)
        lock = dict(name=name, sha256=vae.digest(save / name),
                    comparison={n: {k: r[k] for k in ("best_sha256", "val_len256", "val_all")}
                                for n, r in [("best_a.pt", a), ("best.pt", b)]})
        vae.write_json(run / "frozen.json", lock)
        print(json.dumps(lock))
    else:
        assert winner(a, a) == "best.pt"
        print(a["val_len256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    main(parser.parse_args().smoke_test)
