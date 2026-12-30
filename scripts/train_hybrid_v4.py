"""M7-1: live 12-layer text tower, Stage-1 decoder and a frozen MLP prior.

Only the four M7 pooled-text shards are inputs; no posterior or text-sequence
cache. Broad and deep have independent optimizer, cosine and EMA trajectories.
"""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile
import time

import torch

from m6_fold_bank import digest_json
from m7_common import M7Data, headroom
from stage3 import emit, read_pt, vae
from train_hybrid_v2 import checkpoint_text, optimization, recover_best
from train_hybrid_v3 import (HybridV3, _merge, _rng, _take, memory, preflight,
                             replay_indices, train_epoch)

RUN = "stage7_hybrid_v4"
SPLITS = ("train_no_leak", "external", "val_len256", "retention")


class _TinyData(M7Data):
    """No HF or upstream training required for an isolated two-update CPU smoke."""

    def pooled(self, name, locked=False):
        if name not in SPLITS:
            raise ValueError("Reserved split")
        rows = self.rows[name]
        generator = torch.Generator().manual_seed(42 + SPLITS.index(name))
        x = torch.randn(len(rows), self.cfg["alignment"]["align_dim"], generator=generator)
        return rows, torch.nn.functional.normalize(x).half()


def data_v4(root, smoke=False):
    if smoke:
        data = _TinyData(root, True)
        cfg = data.cfg["hybrid_decoder"]
        cfg.update(beam_size=10, label_smoothing=.03)
    else:
        from m7_priors import PriorData

        data = PriorData(root)
        cfg = data.cfg["hybrid_decoder"]
        report = json.loads((root / "runs/stage7_mlp_v4/metrics.json").read_bytes())
        if (report["best_sha256"] != vae.digest(data.mlp_path)
                or data.provenance["stage2_sha256"] != vae.digest(data.stage2)
                or data.provenance["stage1_sha256"] != vae.digest(data.vae_path)):
            raise ValueError("Changed M7 prior checkpoints")
        data.source = dict(data.source, priors=data.provenance, mlp_sha256=report["best_sha256"])
        if (len(data.train), len(data.val), len(data.rows["retention"])) != (26015, 3274, 256):
            raise ValueError("Unexpected M7 split sizes")
    if any(cfg[key] != data.cfg["data"][key] for key in ("max_text_len", "max_mol_len")):
        raise ValueError("Hybrid and encoder length limits disagree")
    data.source = dict(data.source, prior_lineage="m7_v4", amp_dtype=str(data.dtype))
    return data


class HybridV4(HybridV3):
    def __init__(self, data):
        # The shared constructor checks MLP provenance and owns a *separate*
        # trainable text copy. Reranking uses frozen v4 pooled text + chem_proj.
        super().__init__(data)
        self.save = data.root / "checkpoints" / RUN
        self.report = data.root / "runs" / RUN / "metrics.json"
        data.proj = self.align.project.chem_proj.eval()
        if not data.smoke:
            text = self.net.text.backbone
            if (not all(p.requires_grad for module in (text.embeddings, text.encoder)
                        for p in module.parameters()) or len(self.net.decoder.layers) != 8
                    or self.net.latent_pos_emb.shape[1:] != (48, 512)):
                raise ValueError("Expected trainable embeddings, 12 text layers and a 48-slot large decoder")

    def prepare(self, name, *, locked=False):
        if name not in SPLITS:
            raise ValueError("Reserved split")
        return super().prepare(name, locked=locked)


class Curriculum:
    """Broad sees all pairs once; deep advances a deterministic cyclic permutation."""

    def __init__(self, h):
        self.h = h
        self.chebi = h.prepare("train_no_leak")
        self.external = h.prepare("external")
        self.broad = _merge(self.chebi, self.external)

    def steps(self, phase):
        n = len(self.broad["tokens"]) if phase == "broad" else len(self.chebi["tokens"])+self.h.c["replay_rows"]
        return math.ceil(n / (self.h.c["batch_size"]*self.h.c["grad_accum"]))

    def epoch(self, phase, epoch):
        if phase == "broad":
            return self.broad, {}
        n, k = len(self.external["tokens"]), self.h.c["replay_rows"]
        ids = replay_indices(n, epoch, k, self.h.data.cfg["project"]["seed"])
        cycle, cursor = divmod(epoch*k, n)
        return _merge(self.chebi, _take(self.external, ids)), dict(
            replay_count=k, replay_unique=len(set(ids)), replay_indices_sha256=digest_json(ids),
            replay_cycle=cycle, replay_cursor=cursor)


def _resume(h, path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=not h.data.smoke)
    p = state["extra"]
    plan = [(phase, i) for phase in ("broad", "deep")
            for i in range(1, h.c["phases"][phase]["epochs"]+1)]
    history = [(row["phase"], row["epoch"]) for row in p["history"]]
    if (state["config"] != h.data.cfg or p["source"] != h.source
            or (p["epoch"], p["global_step"]) != (state["epoch"], state["global_step"])
            or history != plan[:len(history)] or (p["phase"], p["epoch"]) != (
                history[-1] if history else ("broad", 0))
            or not {"optimizer", "scheduler", "ema", "scaler"} <= state.keys()):
        raise ValueError("Incompatible M7 hybrid resume")
    for phase, leader in p["leaders"].items():
        recover_best(h.save, phase, leader["sha256"])
    return state


def load_best(data):
    h = HybridV4(data)
    report = json.loads(h.report.read_bytes())
    if (not report["training_complete"] or report["source"] != h.source or report["config"] != data.cfg
            or report["best_sha256"] != report["leaders"]["deep"]["sha256"]
            or len(report["history"]) != sum(p["epochs"] for p in h.c["phases"].values())):
        raise ValueError("Incomplete or stale M7 hybrid")
    recover_best(h.save, "broad", report["leaders"]["broad"]["sha256"])
    state = read_pt(recover_best(h.save, "deep", report["best_sha256"]))
    if (state["config"] != data.cfg or state["extra"]["source"] != h.source
            or state["epoch"] != report["best_epoch"] or state["extra"]["phase"] != "deep"):
        raise ValueError("Mismatched M7 hybrid EMA")
    h.net.load_state_dict(state["model"])
    h.net.eval().requires_grad_(False)
    return h, report


def train(data, resume=None, auto=False):
    start = time.monotonic()
    report = data.root / "runs" / RUN / "metrics.json"
    if report.exists() and json.loads(report.read_bytes()).get("training_complete"):
        if not auto:
            raise FileExistsError("M7 hybrid already complete")
        return load_best(data)[1]["global_step"]
    h = HybridV4(data)
    c, net, latest = h.c, h.net, h.save / "latest.pt"
    if auto and latest.exists():
        resume = latest
    if not resume and any(x.exists() for x in (latest, report, h.save/"best.pt", h.save/"broad_best.pt")):
        raise FileExistsError("Use --auto-resume to resume M7 hybrid")
    state = _resume(h, resume) if resume else None
    if state:
        p = state["extra"]
        start -= p["elapsed"]
        net.load_state_dict(state["model"])
        if p["checkpointed"]:
            checkpoint_text(net)
    else:
        p = dict(phase="broad", epoch=0, global_step=0, history=[], leaders={}, source=h.source,
                 partial=None, checkpointed=False, micro_batch=c["batch_size"])
        preflight(h, p)

    corpus = Curriculum(h)
    val, retention = h.prepare("val_len256"), h.prepare("retention")
    for phase in ("broad", "deep"):
        if phase == "broad" and p["phase"] == "deep":
            continue
        spec, steps = c["phases"][phase], corpus.steps(phase)
        emit(run=RUN, phase=phase, planned_epochs=spec["epochs"], steps_per_epoch=steps,
             resume_step=p["global_step"], amp=str(data.dtype), grad_scaler=data.scale,
             free_gib=None if data.smoke else headroom(data.root, 4, verbose=True))
        if phase != p["phase"]:
            path = recover_best(h.save, "broad", p["leaders"]["broad"]["sha256"])
            net.load_state_dict(read_pt(path)["model"])
            p.update(phase=phase, epoch=0)
        ema = deepcopy(net).eval().requires_grad_(False)
        optim = optimization(h, phase, steps, dict(planned_epochs=spec["epochs"]), scale=data.scale)
        if state:
            ema.load_state_dict(state["ema"])
            for obj, key in zip(optim, ("optimizer", "scheduler", "scaler"), strict=True):
                obj.load_state_dict(state[key])
            del obj
            state = None

        def save():
            if not data.smoke:
                headroom(data.root, 3)
            p["elapsed"] = time.monotonic()-start
            score = p["leaders"].get(phase, {}).get("score", [None])[0]
            extra = dict(p, rng=_rng(data.enabled))
            vae.save_checkpoint(latest, net, *optim, ema, p["epoch"], p["global_step"], score, data.cfg, extra)
            summary = dict(extra, config=data.cfg, training_complete=False, planned_epochs=spec["epochs"])
            del summary["rng"]
            vae.write_json(report, summary)

        while p["epoch"] < spec["epochs"]:
            epoch = p["epoch"]+1
            ds, composition = corpus.epoch(phase, epoch)
            row = train_epoch(h, ds, phase, epoch, optim, ema, p, save)
            p["epoch"] = epoch
            row.update(composition)
            pending = None
            if epoch in spec["validate"]:
                row.update(h.validate(ema, val))
                score = [row["val_exact_256"], row["val_morgan_256"]]
                if phase not in p["leaders"] or score > p["leaders"][phase]["score"]:
                    if not data.smoke:
                        headroom(data.root, 4)
                    best = h.save / ("broad_best.pt" if phase == "broad" else "best.pt")
                    pending = best.with_suffix(".pending.pt")
                    vae.save_checkpoint(pending, ema, epoch=epoch, global_step=p["global_step"],
                                        best_metric=score[0], config=data.cfg,
                                        extra=dict(source=h.source, phase=phase, score=score))
                    p["leaders"][phase] = dict(epoch=epoch, score=score, sha256=vae.digest(pending))
            if epoch in spec["retention"]:
                row["retention"] = h.validate(ema, retention)
            row["peak_vram_mb"] = max(row["peak_vram_mb"], memory(data)["peak_vram_mb"])
            p["history"].append(row)
            emit(run=RUN, **row)
            save()  # commit hashes first; recover_best handles interruption before publication
            if pending:
                os.replace(pending, best)
        del optim, ema

    leader = p["leaders"]["deep"]
    selected = next(r for r in p["history"] if r["phase"] == "deep" and r["epoch"] == leader["epoch"])
    path = recover_best(h.save, "deep", leader["sha256"])
    if "retention" in selected:
        leader["retention"] = selected["retention"]
    else:
        net.load_state_dict(read_pt(path)["model"])
        leader["retention"] = h.validate(net.eval(), retention)
    p.pop("rng", None)
    result = dict(p, config=data.cfg, best_epoch=leader["epoch"], best_sha256=leader["sha256"],
                  peak_vram_mb=max(r["peak_vram_mb"] for r in p["history"]),
                  amp_skips=sum(r["amp_skips"] for r in p["history"]),
                  elapsed=time.monotonic()-start, training_complete=True)
    vae.write_json(report, result)
    emit(run=RUN, leaders=p["leaders"], elapsed=result["elapsed"], completed_steps=p["global_step"])
    return p["global_step"]


def smoke():
    with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
        assert train(data_v4(Path(tmp), True)) == train(data_v4(Path(tmp), True), auto=True) == 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        smoke()
    else:
        import fcntl
        os.environ["HF_HUB_OFFLINE"] = "1"
        root = Path(os.environ["WORK_ROOT"])
        folder = root / "runs" / RUN
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "train.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(data_v4(root), args.resume, args.auto_resume)
