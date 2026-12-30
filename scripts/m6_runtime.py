"""Read-only M6-1B decoder, frozen-v2 priors and resumable prompt-only banks."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time

import selfies
import torch

from cache_latents_v3 import features, tokenizer_hash
from eval_onmanifold_rerank import reencode
from m6_fold_bank import digest_json, generate_bank
from m6_fusion import ARMS, describe_bank, verify
from m6_pooled import ALIGN, MLP, PINS, SPLITS_SHA, locked_report
from m6_splits import LOCK, load_splits, verify_sources
from m6_verifier_data import BANK
from sample_and_eval import fp, similarity
from select_stage1 import encoder
from stage2_data import atomic_save, encode
from stage3 import Stage3, emit, read_pt, vae
from train_align import Alignment
from train_hybrid_v3 import DataV3, HybridV3
from train_verifier import RUN, config
from t2s.models.verifier import TinyTokenizer, build_verifier, load_verifier
from t2s.utils.symbolic import SCHEMA_HASH

REPORT = "runs/stage6_m6_1/metrics.json"
HYBRID = "checkpoints/stage6_hybrid_v3/best.pt"
VAE = "checkpoints/stage1_vae_v2/best_a.pt"
V6 = {REPORT: "88e8db1daf8cdcc6d1c2d9d1b407090f3601505c67c4262904eb0fdfff8f52d0",
      HYBRID: "96c9048f03e776a2f6be6cb844ad440bef884ae2228fe92bb1ee7c54356becc0",
      "runs/stage6_hybrid_v3/fold_d_beams.pt": BANK, "data/m6/splits.json": SPLITS_SHA}
BASE = "data/m6/verifier_groups"
SOURCE = ("m6_fusion", "m6_runtime", "m6_panels", "m6_metrics", "eval_m6_2", "train_verifier",
          "m6_verifier_data", "m6_fold_bank", "m6_splits", "m6_negatives", "eval_onmanifold_rerank",
          "train_hybrid_v2", "train_hybrid_v3", "train_align", "cache_latents_v3", "sample_and_eval",
          "eval_hybrid_v2", "eval_pcdes_zeroshot")


def read(path):
    return json.loads(path.read_bytes())


def provenance(root, training, audit, tokenizer):
    code = [vae.ROOT/"scripts"/(name+".py") for name in SOURCE]
    code.extend(sorted((vae.ROOT/"src/t2s").rglob("*.py")))
    code.extend([vae.ROOT/"configs/m6_2.yaml", vae.ROOT/"configs/m6_1.yaml"])
    hashes = {p.relative_to(vae.ROOT).as_posix(): vae.digest(p) for p in code}
    if audit["builder_sha256"] != hashes["scripts/m6_verifier_data.py"]:
        raise ValueError("Group builder changed")
    files = dict(PINS, **V6)
    files.update({k: v for k, v in LOCK.items() if "/pcdes/" not in k and "test_" not in k})
    files[BASE+".jsonl"] = audit["sha256"]
    files[BASE+".json"] = vae.digest(root/(BASE+".json"))
    for arm, report in training.items():
        files[f"checkpoints/{RUN}/{arm}/best.pt"] = report["best_sha256"]
        key = f"runs/{RUN}/{arm}/metrics.json"
        files[key] = vae.digest(root/key)
        if (not report["training_complete"] or report["epoch"] != 3 or report["global_step"] != 2304
                or report["config"] != config(arm, False)
                or report["source"]["schema_sha256"] != SCHEMA_HASH
                or report["source"]["sha256"] != audit["sha256"]):
            raise ValueError("Incomplete fixed verifier arm: "+arm)
    a, b = training.values()
    if (a["source"] != b["source"] or
            [v["order_sha256"] for v in a["history"]] != [v["order_sha256"] for v in b["history"]]):
        raise ValueError("Unmatched verifier starts, orders or sources")
    for name, sha in files.items():
        if vae.digest(root/name) != sha:
            raise ValueError("Source changed: "+name)
    return dict(files=files, source=hashes, source_sha256=digest_json(hashes),
                base_revision=os.getenv("T2S_REVISION"), tokenizer_sha256=tokenizer_hash(tokenizer),
                versions={k: version(k) for k in ("torch", "transformers", "rdkit", "selfies", "numpy")},
                semantic_constraints_sha256=digest_json(selfies.get_semantic_constraints()),
                descriptor_sha256=SCHEMA_HASH)


class InferenceData(Stage3):
    """No training cache on this host: only read pinned EMA, vocabulary and normalization."""
    def __init__(self, root):
        report = locked_report(root)
        verify_sources(root, False)
        if load_splits(root)[1] != SPLITS_SHA or any(vae.digest(root/k) != v for k, v in V6.items()):
            raise ValueError("Changed M6-1B archive")
        meta = read(root/REPORT)
        self.root, self.smoke, self.device = root, False, torch.device("cuda")
        self.folder = root/"data/chebi20"
        self.cfg, self.source = (meta["hybrid"][k] for k in ("config", "source"))
        self.provenance = report["mlp_v2"]["provenance"]
        # Keep historical hybrid inference precision, independently of verifier BF16.
        self.dtype, self.enabled = vae.resolve_amp_dtype("fp16", self.device)
        self.vae_path, self.mlp_path, self.stage2 = root/VAE, root/MLP, root/ALIGN
        self.tok = vae.MoleculeTokenizer.load(root/"data/stage1_unlabeled"/vae.VOCAB)
        stats = read_pt(root/"latent_cache/latent_stats.pt")
        self.mean, self.std = (stats[k].to(self.device) for k in ("z_mean", "z_std"))
        if (self.source["prior_lineage"] != "m5_v2" or self.source["align_sha256"] != PINS[ALIGN]
                or self.source["mlp_sha256"] != PINS[MLP] or meta["hybrid"]["best_sha256"] != V6[HYBRID]
                or stats["stage1_sha256"] != LOCK[VAE] or self.cfg["hybrid_decoder"]["length_penalty"] != .6):
            raise ValueError("Wrong v2 prior chain")
        self.train_smiles = {r["smiles"] for r in vae.read_rows(self.folder/vae.TRAIN)}
        self.union = self.train_smiles | {r["smiles"] for r in vae.read_rows(
            root/"data/pubchemstm/pubchemstm_clean.jsonl")}


def _consensus(row):
    vectors = list(map(fp, row))
    return [sum(similarity(x, y) for j, y in enumerate(vectors) if i != j)/max(len(row)-1, 1)
            for i, x in enumerate(vectors)]


class Runtime:
    def __init__(self, root, workers=None, smoke=False):
        self.folder = root/"runs"/RUN
        self.folder.mkdir(parents=True, exist_ok=True)
        self.workers, self.smoke, self.root = workers, smoke, root
        self.data = data = DataV3(root, True, "m5_v2") if smoke else InferenceData(root)
        self.h = HybridV3(data)
        self.align = Alignment(data)
        if smoke:
            self.audit, self.training, self.source = {}, {}, dict(synthetic=True)
            data.train_smiles = data.union = {r["smiles"] for r in data.rows["train_no_D"]}
            self.tokenizer = TinyTokenizer()
            self.models = {arm: build_verifier(config(arm, True), self.tokenizer).eval() for arm in ARMS}
        else:
            self.tokenizer = self.align.tokenizer
            self.training = {arm: read(self.folder/arm/"metrics.json") for arm in ARMS}
            self.audit = read(root/(BASE+".json"))
            self.source = provenance(root, self.training, self.audit, self.align)
            if self.source["tokenizer_sha256"] != read(root/REPORT)["cache"]["tokenizer_sha256"]:
                raise ValueError("SciBERT vocabulary mismatch")
            state = read_pt(root/HYBRID)
            if (state["extra"]["source"] != self.h.source or state["extra"]["phase"] != "deep"
                    or state["extra"]["bank_sha256"] != BANK or state["config"] != data.cfg):
                raise ValueError("Changed M6-1B checkpoint")
            self.h.net.load_state_dict(state["model"])
            self.align.load_state_dict(read_pt(root/ALIGN)["model"])
            self.models = {arm: load_verifier(root/"checkpoints"/RUN/arm/"best.pt", data.device, arm=arm)
                           for arm in ARMS}
        self.h.net.eval().requires_grad_(False)
        self.align.eval().requires_grad_(False)
        data.proj = self.align.project.chem_proj
        self.slots = 1280 if not smoke and torch.cuda.get_device_properties(0).total_memory > 60*2**30 else 320

    def prompts(self, rows):
        tokens = self.align.tokenize([dict(description=r["description"]) for r in rows])
        if not self.smoke:
            for r in rows:
                r["wordpieces"] = len(self.tokenizer.encode(r["description"], add_special_tokens=False))
        else:
            for r, tok in zip(rows, tokens, strict=True):
                r["wordpieces"] = len(tok)
        text = torch.cat([v["e_text"] for v in features(self.align, self.data, tokens)])
        return dict(tokens=tokens, text=text, prior=self.h.predict(text))

    def chemicals(self, rows):
        """Only called after predictions, for paired retrieval."""
        d = self.data
        model = encoder(d.tok, d.cfg, d.device, d.vae_path)
        mu = encode(model, [r["ids"] for r in rows], d.device, d.amp)
        z = ((mu.to(d.device)-d.mean)/d.std).half()
        with d.amp():
            return torch.cat([self.align.project.encode_chem(chunk.float()).half().cpu()
                              for chunk in z.split(d.cfg["alignment"]["batch_size"])])

    def bank(self, name, ds, width, lock=None, *, drop=False):
        """Content-addressed cursor and sealed reference-free bank. No grid on external data."""
        if name != "val" and not lock:
            raise ValueError("Non-validation bank requires a lock")
        start = time.monotonic()
        n = len(ds["tokens"])
        path = self.folder/(f"{name}_{width}" + ("_null" if drop else "") + ".pt")
        seal = path.with_suffix(".json")
        identity = dict(split=name, width=width, alpha=.6, drop=drop, count=n, slots=self.slots,
                        tokens_sha256=digest_json(ds["tokens"]), source_sha256=digest_json(self.source),
                        lock=lock)
        if not seal.exists():
            bank = generate_bank(self.h, self.h.net, ds, n, beam=width, drop=drop,
                                 progress=path.with_suffix(".progress.json"), identity=identity,
                                 workers=self.workers, slots=self.slots)
            rows = bank["groups"]
            if width > 1:
                cos, usable = reencode(self.data, rows, ds["text"].to(self.data.device), workers=self.workers)
                if not torch.equal(usable, bank["scorable"]):
                    raise ValueError("Re-encoding eligibility drift")
                votes = self.workers.map(_consensus, rows, 8) if self.workers else list(map(_consensus, rows))
                bank.update(cos=cos, mbr=torch.tensor(votes))
            # Include the complete decode interval, also when resuming verified chunks.
            elapsed = max(time.monotonic()-start, bank["decode_seconds"])
            bank.update(identity=identity, bank_seconds=elapsed)
            atomic_save(bank, path)
            vae.write_json(seal, dict(identity=identity, sha256=vae.digest(path)))
        sha = vae.digest(path)
        if read(seal) != dict(identity=identity, sha256=sha):
            raise ValueError("Stale or changed prediction bank")
        bank = read_pt(path)
        if bank["identity"] != identity:
            raise ValueError("Changed beam identity")
        emit(bank=name, width=width, seconds=bank["bank_seconds"], sha256=sha)
        return bank, sha

    def score(self, bank, ds):
        start = time.monotonic()
        chem = describe_bank(bank, self.workers)
        telemetry = dict(descriptor_seconds=time.monotonic()-start, distinct=len(chem),
                         unsupported_stereo=sum(len(x[2]["unsupported_stereo"]) for x in chem.values() if x))
        prompts = [t[1:-1] for t in ds["tokens"]]
        scores = {}
        for arm, model in self.models.items():
            scores[arm], telemetry[arm] = verify(bank, prompts, chem, model, self.tokenizer, arm)
        emit(verification=telemetry)
        return scores, telemetry, prompts, chem


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", required=True, action="store_true")
    parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp, torch.no_grad():
        rt = Runtime(Path(tmp), smoke=True)
        ds = rt.prompts(rt.data.rows["val_len256"])
        for width in (10, 16):
            bank, _ = rt.bank("val", ds, width)
            rt.score(bank, ds)
