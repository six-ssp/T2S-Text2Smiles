"""M7's train/validation-only data interface and architecture-aware precision policy."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from m6_splits import LOCK
from m7_backbone import resolve
from select_stage1 import encoder
from stage2_data import read_pt, vae
from t2s.models import DirectMLPProjector
from t2s.utils.config import enable_tf32

VAE_RUN = "stage7_vae_large"
CORPUS = "data/m7_corpus"


def headroom(root, reserve_gib=0, *, verbose=False):
    """Include temporary checkpoints, raw sources and caches, not only final artifacts."""
    paths = [root/k for k in ("hf_cache", "torch_cache", "tmp", "cache")]
    for parent in ("data", "checkpoints", "runs", "logs", "latent_cache", "."):
        for p in (root/parent).iterdir():
            if p.name.startswith(("m7_", "stage7_", "latent_cache_v4")):
                paths.append(p)
    used = sum(f.stat().st_size for p in paths for f in
               ([p] if p.is_file() else p.rglob("*")) if f.is_file())
    free = shutil.disk_usage(root).free / 2**30
    if verbose:
        subprocess.run(["df", "-h", "/", "/root/autodl-tmp"], check=True)
        print(json.dumps(dict(m7_upper_bound_bytes=used, free_gib=free, reserve_gib=reserve_gib)), flush=True)
    if used + reserve_gib * 2**30 >= 22_000_000_000 or free-reserve_gib < 25:
        raise OSError("M7 workspace or A800 free space limit")
    return free


def config(smoke=False):
    cfg = vae.load_config(vae.ROOT/"configs/m7_1.yaml")
    if smoke:
        small = vae.load_config(vae.ROOT/"configs/smoke_cpu.yaml")
        for name, params in small.items():
            if name in cfg:
                cfg[name].update(params)
        cfg["chem_vae"].update(warmup_steps=0, chebi_repeats=1, validate=[1], paired_fraction=1.)
        cfg["alignment"].update(text_model_revision="synthetic", batch_size=4, epochs=2)
        cfg["mlp_baseline"].update(batch_size=2, epochs=1, validate=[1])
        cfg["hybrid_decoder"].update(batch_size=8, replay_rows=1, cooldown_epoch=1, grad_accum=1)
        for key in ("alignment", "hybrid_decoder"):
            for phase in cfg[key]["phases"].values():
                phase.update(epochs=1, validate=[1])
                if "retention" in phase:
                    phase.update(retention=[1])
    return cfg


def _synthetic():
    from rdkit import Chem
    from selfies import encoder as sf
    tok, train, val, _ = vae.tiny_data()
    tok.fit(["[Cl][Br][I][F][H][P][S][Si][B][=N][=O]"])
    ret = [dict(smiles=s, selfies=sf(s)) for s in ("CCCl", "CCBr")]
    for i, row in enumerate(train + val + ret):
        row.update(cid=str(i), description="synthetic " + row["smiles"],
                   inchikey=Chem.MolToInchiKey(Chem.MolFromSmiles(row["smiles"])))
    return tok, train[:4], val, train[4:], ret


class M7Data:
    """No held-out prompt loader. Stage 1 doesn't need HF or any upstream weights."""

    def __init__(self, root, smoke=False, *, stage1=False):
        self.root, self.smoke = root, smoke
        self.cfg = cfg = config(smoke)
        self.device = torch.device("cpu" if smoke else "cuda")
        self.dtype, self.scale = vae.resolve_amp_dtype(cfg["project"]["precision"], self.device)
        self.enabled = self.device.type == "cuda"
        self.tf32 = enable_tf32(self.device)
        vae.set_seed(cfg["project"]["seed"])
        self.limit = cfg["data"]["max_mol_len"]
        self.folder = root / "data/chebi20"
        self.stage2 = root/"checkpoints/stage7_align_v4/best.pt"
        self.mlp_path = root/"checkpoints/stage7_mlp_v4/best.pt"
        self.vae_path = None if smoke else root/"checkpoints"/VAE_RUN/"best.pt"
        if smoke:
            self.tok, train, val, ext, retention = _synthetic()
            self.deny = {r["inchikey"] for r in val + retention}
            self.source = dict(synthetic=True)
        else:
            headroom(root, 3, verbose=True)
            base = root/CORPUS
            meta = json.loads((base/"manifest.json").read_bytes())
            for name in ("vocab_selfies_m7.json", "m7_paired_clean.jsonl", "m7_unlabeled_clean.jsonl",
                         "retention.jsonl", "deny_keys.json"):
                if vae.digest(base/name) != meta["sha256"][name]:
                    raise ValueError("M7 data changed: " + name)
            for name in (vae.TRAIN, "val.jsonl", vae.VIEWS):
                if vae.digest(self.folder/name) != LOCK["data/chebi20/"+name]:
                    raise ValueError("Changed M0 source: " + name)
            self.source = dict(corpus_sha256=vae.digest(base/"manifest.json"),
                               vocab_sha256=meta["sha256"]["vocab_selfies_m7.json"],
                               train_sha256=LOCK["data/chebi20/"+vae.TRAIN],
                               amp=str(self.dtype), tf32=self.tf32)
            self.tok = vae.MoleculeTokenizer.load(base/"vocab_selfies_m7.json")
            self.deny = set(json.loads((base/"deny_keys.json").read_bytes()))
            train = list(vae.read_rows(self.folder/vae.TRAIN))
            val = list(vae.read_rows(self.folder/"val.jsonl"))
            for row, entry in zip(train, vae.read_rows(self.folder/vae.VIEWS), strict=True):
                if entry["cid"] != row["cid"]:
                    raise ValueError("M0 view order mismatch")
                row["views"] = entry["views"]
            ext = list(vae.read_rows(base/"m7_paired_clean.jsonl"))
            retention = list(vae.read_rows(base/"retention.jsonl"))
            if len(ext) != meta["paired_count"] or not ext or len(retention) != 256:
                raise ValueError("Incorrect M7 source cardinality")

        self.train_keys = {r["inchikey"] for r in train}
        self.train_smiles = {r["smiles"] for r in train}
        self.union = self.train_smiles | {r["smiles"] for r in ext}
        other = {r["inchikey"] for r in ext}
        if ((self.train_keys | other) & self.deny or other & self.train_keys or len(other) != len(ext)
                or not {r["inchikey"] for r in val + retention} <= self.deny):
            raise ValueError("M7 key firewall failed")
        for row in train + val:
            row["source"] = "chebi"
        for row in ext + retention:
            row["source"] = "pubchem"

        def eligible(rows):
            return vae.encode_rows(self.tok, [], rows, self.limit)[1]

        self.train, self.val = eligible(train), eligible(val)
        self.val_rows = self.val
        self.rows = dict(train_no_leak=self.train, external=eligible(ext), val_len256=self.val,
                         retention=eligible(retention))
        if (len(self.rows["external"]) != len(ext) or len(self.rows["retention"]) != len(retention)
                or not smoke and (len(self.train), len(self.val)) != (26015, 3274)):
            raise ValueError("M7 eligibility changed")
        if stage1:
            return
        if smoke:
            shape = (1, cfg["chem_vae"]["num_latents"], cfg["chem_vae"]["latent_dim"])
            self.stats = dict(z_mean=torch.zeros(shape), z_std=torch.ones(shape), stage1_sha256="smoke")
        else:
            report = json.loads((root/"runs"/VAE_RUN/"metrics.json").read_bytes())
            path = root/"latent_cache"/VAE_RUN/"latent_stats.pt"
            self.stats = read_pt(path)
            if (not report["training_complete"] or self.source != report["source"]
                    or vae.digest(self.vae_path) != report["best_sha256"]
                    or self.stats["stage1_sha256"] != report["best_sha256"]
                    or self.stats["count"] != len(self.train) or vae.digest(path) != report["stats_sha256"]):
                raise ValueError("M7 VAE normalization or provenance mismatch")
            os.environ["HF_HUB_OFFLINE"] = "1"
            info = resolve(root)
            cfg["alignment"].update(info)
            self.source.update(stage1_sha256=report["best_sha256"], stats_sha256=report["stats_sha256"],
                               backbone=info)
        self.mean, self.std = (self.stats[k].to(self.device) for k in ("z_mean", "z_std"))

    def model(self, kind=None):
        if kind is None:
            return encoder(self.tok, self.cfg, self.device, self.vae_path)
        if kind != "mlp_baseline":
            raise ValueError(kind)
        c, b = self.cfg["chem_vae"], self.cfg[kind]
        return DirectMLPProjector(self.cfg["alignment"]["align_dim"], c["num_latents"], c["latent_dim"],
                                  b["hidden_dim"], b["num_blocks"], b["dropout"]).to(self.device)

    def amp(self):
        return torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=self.enabled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", required=True, action="store_true")
    parser.parse_args()
    with tempfile.TemporaryDirectory(dir=vae.ROOT) as d:
        assert M7Data(Path(d), True).model().flat_latent_dim == 64
