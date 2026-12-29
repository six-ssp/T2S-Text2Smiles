"""Frozen EMA chemical features. Test data is only opened by the final exporter."""
import argparse
import json
import tempfile
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

import train_chem_vae as vae
from select_stage1 import encoder
from t2s.data.tokenizer import MoleculeTokenizer


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def read_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fit_stats(train_mu):
    if train_mu.ndim != 3 or not torch.isfinite(train_mu).all():
        raise ValueError("Expected finite canonical training means (N,K,D)")
    std, mean = torch.std_mean(train_mu.double(), dim=0, correction=0, keepdim=True)
    return dict(z_mean=mean.float(), z_std=std.float().clamp_min(1e-3))


def normalize(mu, stats):
    return (mu.float() - stats["z_mean"]) / stats["z_std"]


def denormalize(z, stats):
    return z.float() * stats["z_std"] + stats["z_mean"]


def check_standardized(z):
    std, mean = torch.std_mean(z.float(), dim=0, correction=0)
    if not (mean.abs().max() < 1e-3 and (std - 1).abs().max() < 1e-3):
        raise ValueError("FP16 train coordinate statistics outside tolerance")
    return dict(mean=z.float().mean().item(), std=z.float().std(correction=0).item(),
                max_abs_mean=mean.abs().max().item(), max_std_error=(std-1).abs().max().item())


@torch.inference_mode()
def encode(model, ids, device, amp):
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    chunks = []
    with amp():
        for idx in vae.batches(order):
            src = pad_sequence([ids[i] for i in idx], batch_first=True).to(device)
            mu, lv = model.encode(src)
            chunks.append(model.reparameterize(mu, lv, deterministic=True).float().cpu())
    return torch.cat(chunks)[torch.tensor(order).argsort()]


def verified(folder, name):
    meta = json.loads((folder / "data_stats.json").read_text())
    if vae.digest(folder / name) != meta["manifest"][name]["sha256"]:
        raise ValueError(f"M0 split changed: {name}")
    return list(vae.read_rows(folder / name))


class ChemicalData:
    def __init__(self, root, cfg, smoke, *, export_only=False):
        self.root, self.cfg, self.smoke = root, cfg, smoke
        self.export_only = export_only
        self.folder = root / "data/chebi20"
        self.device = torch.device("cpu" if smoke else "cuda")
        self.dtype, self.enabled = vae.resolve_amp_dtype(cfg["project"]["precision"], self.device)
        if not smoke and (self.dtype != torch.float16 or not self.enabled):
            raise ValueError("Expected CUDA FP16")
        self.limit = cfg["data"]["max_mol_len"]
        if cfg["data"].get("train_split", vae.TRAIN) != vae.TRAIN:
            raise ValueError("Only train_no_leak is permitted")
        if smoke:
            self.tok, train, val, _ = vae.tiny_data()
            for i, row in enumerate(train + val):
                row.update(cid=str(i), description="synthetic " + row["smiles"], inchikey=str(i))
            self.path = None
            self.lock = dict(name="synthetic", sha256="smoke")
            self.sources = {}
        else:
            run = root / "runs/stage1_vae_v2"
            self.lock = json.loads((run / "frozen.json").read_text())
            self.path = root / "checkpoints/stage1_vae_v2" / self.lock["name"]
            if vae.digest(self.path) != self.lock["sha256"]:
                raise ValueError("Frozen EMA changed")
            cache = json.loads((run / "metrics.json").read_text())["data"]["cache"]
            union = cache["union"]
            vocab = root / "data/stage1_unlabeled" / vae.VOCAB
            if vae.digest(vocab) != union["vocab_sha256"] or any(union["overlap"].values()):
                raise ValueError("Invalid M1 union manifest")
            self.tok = MoleculeTokenizer.load(vocab)
            train, val = (verified(self.folder, n) for n in [vae.TRAIN, "val.jsonl"])
            names = [vae.TRAIN, "val.jsonl"] + ([] if export_only else [vae.VIEWS])
            self.sources = {n: vae.digest(self.folder / n) for n in names}
            expected = dict(union["split_sha256"], **{vae.VIEWS: cache["sha256"]})
            if any(expected[n] != sha for n, sha in self.sources.items()):
                raise ValueError("Training inputs differ from M1")
            if not export_only:
                for r, v in zip(train, vae.read_rows(self.folder / vae.VIEWS), strict=True):
                    if r["cid"] != v["cid"]:
                        raise ValueError("CID mismatch")
                    r["views"] = v["views"][:4]
        self.keys = {r["inchikey"] for r in train}
        if any(r["inchikey"] in self.keys for r in val):
            raise ValueError("Validation overlap")
        self.train_before, self.val_before = len(train), len(val)
        _, self.train = vae.encode_rows(self.tok, [], train, self.limit)
        _, self.val = vae.encode_rows(self.tok, [], val, self.limit)
        if not smoke and (len(self.train), len(self.val)) != (26015, 3274):
            raise ValueError("Unexpected ChEBI-20 counts")

    def test_for_export(self):
        if self.smoke:
            return [dict(self.val[0], cid="test", description="synthetic test")], 1
        rows = verified(self.folder, "test.jsonl")
        if any(r["inchikey"] in self.keys for r in rows):
            raise ValueError("Test overlap")
        _, kept = vae.encode_rows(self.tok, [], rows, self.limit)
        return kept, len(rows)

    def amp(self):
        return torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=self.enabled)

    def model(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.cfg["project"]["seed"])
            return encoder(self.tok, self.cfg, self.device, self.path)

    def prepare(self):
        if self.export_only:
            raise RuntimeError("Restored canonical data is not a training cache")
        path = self.folder / "stage2_chem_latents.pt"
        provenance = dict(stage1_sha256=self.lock["sha256"], sources=self.sources, limit=self.limit)
        if path.exists():
            bundle = read_pt(path)
            if bundle["provenance"] != provenance:
                raise ValueError("Stale Stage 2 chemical cache")
            return bundle
        model = self.model()
        samples, _ = vae.encode_rows(self.tok, self.train, [], self.limit)
        mu = encode(model, [r["ids"] for r in self.train], self.device, self.amp)
        stats = fit_stats(mu)
        z = normalize(mu, stats).half()
        counts = torch.tensor([len(v) for _, v in samples])
        views = torch.zeros(len(z), 4, *z.shape[1:], dtype=torch.half)
        flat = [item for _, group in samples for item in group]
        if flat:
            aug = encode(model, flat, self.device, self.amp)
            views[torch.arange(4) < counts[:, None]] = normalize(aug, stats).half()
        val = normalize(encode(model, [r["ids"] for r in self.val], self.device, self.amp), stats).half()
        if not torch.isfinite(views).all() or not torch.isfinite(val).all():
            raise FloatingPointError("Non-finite chemical features")
        summary = dict(train_total=self.train_before, train_kept=len(z), val_total=self.val_before,
                       val_kept=len(val), augmented=len(flat), train_stats=check_standardized(z))
        print("Frozen chemistry:", summary, flush=True)
        bundle = dict(train=z, views=views, counts=counts, val=val, stats=stats,
                      summary=summary, provenance=provenance)
        atomic_save(bundle, path)
        atomic_save(dict(stats, stage1_sha256=self.lock["sha256"]), self.root / "latent_cache/latent_stats.pt")
        return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
        ChemicalData(Path(tmp), vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml"), True).prepare()
