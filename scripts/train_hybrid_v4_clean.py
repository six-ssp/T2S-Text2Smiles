"""M7-2: reset Deep at Broad-8. No MLP forward or posterior in any Deep update."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import torch

from m6_fold_bank import digest_json
from m7_common import headroom
from stage3 import emit, read_pt, vae
from train_hybrid_v2 import checkpoint_text, optimization, recover_best
from train_hybrid_v3 import _merge, _take, replay_indices, train_epoch
from train_hybrid_v4 import HybridV4, RUN as BASE, data_v4

CLEAN = "stage7_hybrid_v4_clean"
BROAD = "9d146751316904031cb7148c624fbc30f5c95312d7c260287ead5668877da9c0"
SCOPE = "Deep-stage OOF only; Broad epochs 1-8 already saw all ChEBI training pairs."


def fold_of(key):
    return "AB"[int(hashlib.sha256(key.encode("ascii")).hexdigest(), 16) % 2]


class Clean(HybridV4):
    def __init__(self, data, fold=None):
        if fold not in (None, "A", "B"):
            raise ValueError("Unknown held-out fold")
        path = data.root / "checkpoints" / BASE / "broad_best.pt"
        sha = vae.digest(path)
        if not data.smoke and sha != BROAD:
            raise ValueError("Wrong Broad-8 EMA")
        state = read_pt(path)
        if (state["config"] != data.cfg or state["extra"]["source"] != data.source
                or state["extra"]["phase"] != "broad" or state["epoch"] != (1 if data.smoke else 8)):
            raise ValueError("Changed Broad state or source")
        self.train_ids = [i for i, r in enumerate(data.train) if fold_of(r["inchikey"]) != fold]
        self.fold = fold
        self.run = CLEAN if not fold else "stage7_oof_" + fold
        c = data.cfg["hybrid_decoder"]
        spec = c["phases"]["deep"]
        if data.smoke:
            spec.update(epochs=2, validate=[] if fold else [1, 2], retention=[] if fold else [2])
            c.update(cooldown_epoch=2)
        elif fold:
            spec.update(epochs=15, validate=[], retention=[])
            c.update(cooldown_epoch=13, replay_rows=round(len(self.train_ids)*.15/.85))
        else:
            spec.update(epochs=35, validate=[1, 5, 10, 15, 20, 25, 29, 32, 35], retention=[10, 20, 29, 35])
            c.update(cooldown_epoch=30)
        c.update(chem_drop_prob=1., phases={"deep": spec})
        super().__init__(data)
        self.net.load_state_dict(state["model"])
        self.save = data.root / "checkpoints" / self.run
        self.report = data.root / "runs" / self.run / "metrics.json"
        self.source = dict(data.source, broad_sha256=sha, held_out_fold=fold,
                           update_rows=len(self.train_ids), indices_sha256=digest_json(self.train_ids),
                           prior="always None", scope=SCOPE if fold else "all ChEBI train + rotating replay")

    def inputs(self, dataset, idx, drop=True):
        return super().inputs(dataset, idx, drop=True)

    def predict(self, text):
        # Empty placeholder for the shared dataset slicing utilities, never supplied to the net.
        return torch.empty(len(text), 0)

    def dataset(self, rows):
        tokens = []
        for chunk in vae.batches(rows, 4096):
            tokens.extend(self.align.tokenize(chunk))
        return dict(tokens=tokens, targets=[r["ids"] for r in rows], refs=[r["smiles"] for r in rows],
                    prior=self.predict(rows))


def load_clean(data):
    h = Clean(data)
    report = json.loads(h.report.read_bytes())
    leader = report["leader"]
    path = recover_best(h.save, "deep", leader["sha256"])
    state = read_pt(path)
    if (not report["training_complete"] or report["config"] != data.cfg or report["source"] != h.source
            or report["epoch"] != h.c["phases"]["deep"]["epochs"] or report["best_sha256"] != leader["sha256"]
            or state["config"] != data.cfg or state["extra"]["source"] != h.source
            or state["epoch"] != leader["epoch"]):
        raise ValueError("Incomplete clean Deep training or stale checkpoint")
    h.net.load_state_dict(state["model"])
    h.net.eval().requires_grad_(False)
    return h, report


def fit(h, resume=None, auto=False):
    """Fixed last EMA for a fold. Full run uses a fixed Deep-35 EMA, not val/R selection."""
    data, net, c = h.data, h.net, h.c
    latest = h.save/"latest.pt"
    spec = c["phases"]["deep"]
    size = len(h.train_ids) + c["replay_rows"]
    steps = math.ceil(size/(c["batch_size"]*c["grad_accum"]))
    start = time.monotonic()
    if auto and latest.exists():
        resume = latest
    if not resume and (latest.exists() or h.report.exists()):
        raise FileExistsError("Existing training; use --auto-resume")
    progress = dict(phase="deep", epoch=0, history=[], global_step=0, source=h.source, leader=None,
                    partial=None, checkpointed=False, micro_batch=c["batch_size"], elapsed=0.)
    ema = deepcopy(net).eval().requires_grad_(False)
    optim = optimization(h, "deep", steps, dict(planned_epochs=spec["epochs"]), scale=data.scale)
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=not data.smoke)
        progress = state["extra"]
        if (progress["source"] != h.source or data.cfg != state["config"]
                or progress["epoch"] != state["epoch"] or state["global_step"] != progress["global_step"]
                or [r["epoch"] for r in progress["history"]] != list(range(1, state["epoch"]+1))
                or progress["global_step"] != state["epoch"]*steps):
            raise ValueError("Stale clean Deep checkpoint")
        if progress["leader"]:
            recover_best(h.save, "deep", progress["leader"]["sha256"])
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        if progress["checkpointed"]:
            checkpoint_text(net)
        for obj, name in zip(optim, ("optimizer", "scheduler", "scaler"), strict=True):
            obj.load_state_dict(state[name])
        start -= progress["elapsed"]
        del state

    emit(run=h.run, phase="deep", steps_per_epoch=steps, planned_epochs=spec["epochs"],
         resume_step=progress["global_step"], amp=str(data.dtype), tf32=data.tf32,
         train_rows=len(h.train_ids), replay=c["replay_rows"], held_out=h.fold)
    if progress["epoch"] < spec["epochs"]:
        chebi = h.dataset([data.train[i] for i in h.train_ids])
        ext = h.dataset(data.rows["external"])
        if not h.fold:
            val = h.dataset(data.val[:256])
            retention = h.dataset(data.rows["retention"])
    while progress["epoch"] < spec["epochs"]:
        epoch = progress["epoch"]+1
        ids = replay_indices(len(ext["tokens"]), epoch, c["replay_rows"], data.cfg["project"]["seed"])
        ds = _merge(chebi, _take(ext, ids))
        row = train_epoch(h, ds, "deep", epoch, optim, ema, progress, None)
        if row["amp_skips"] or progress["global_step"] != epoch*steps:
            raise RuntimeError("Unexpected skipped Deep update")
        progress["epoch"] = epoch
        row.update(replay_count=len(ids), replay_unique=len(set(ids)), replay_indices_sha256=digest_json(ids))
        if epoch in spec["validate"]:
            row.update(h.validate(ema, val))
        if epoch in spec["retention"]:
            row["retention"] = h.validate(ema, retention)
        progress["history"].append(row)
        emit(run=h.run, **row)
        if not data.smoke:
            headroom(data.root, 3)
        # The brief excludes validation-based checkpoint selection. Export the
        # preregistered final EMA under best.pt for downstream compatibility.
        if not h.fold and epoch == spec["epochs"]:
            pending = h.save/"best.pending.pt"
            vae.save_checkpoint(pending, ema, epoch=epoch, global_step=progress["global_step"],
                                config=data.cfg, extra=dict(phase="deep", source=h.source))
            progress["leader"] = dict(epoch=epoch, sha256=vae.digest(pending), retention=row["retention"],
                                      selection="fixed final EMA; val and R monitoring only")
        progress["elapsed"] = time.monotonic()-start
        vae.save_checkpoint(latest, net, *optim, ema, epoch, progress["global_step"], None, data.cfg, progress)
        if progress["leader"]:
            recover_best(h.save, "deep", progress["leader"]["sha256"])
        summary = dict(progress, config=data.cfg, training_complete=epoch == spec["epochs"],
                       best_epoch=spec["epochs"], best_sha256=(progress["leader"] or {}).get("sha256"))
        vae.write_json(h.report, summary)
    if not h.report.exists() or not json.loads(h.report.read_bytes())["training_complete"]:
        vae.write_json(h.report, dict(progress, config=data.cfg, training_complete=True,
                                     best_epoch=spec["epochs"], best_sha256=(progress["leader"] or {}).get("sha256")))
    return ema, progress


def preview_clean(data):
    from eval_m7_1_val import preview
    h, report = load_clean(data)
    folder = data.root/"runs/stage7_m7_2_clean"
    folder.mkdir(parents=True, exist_ok=True)
    val = preview(h, report, folder, drop=True)
    vae.write_json(folder/"metrics.json", dict(validation_only=True, complete=True, source=h.source,
                   best_sha256=report["best_sha256"], best_epoch=report["best_epoch"], val_512=val))
    emit(run=h.run, greedy=val["greedy"]["exact_count"], **{name: {
        k: row[k]["exact_count"] for k in ("weighted", "raw", "oracle")} for name, row in val["banks"].items()})


def smoke(root):
    from train_hybrid_v4 import train
    train(data_v4(root, True))
    h = Clean(data_v4(root, True))
    ds = h.dataset(h.data.train)
    assert h.inputs(ds, [0], False)[2] is None and h.c["chem_drop_prob"] == 1
    _, p = fit(h)
    assert p["global_step"] == 2 and [r["label_smoothing"] for r in p["history"]] == [.03, 0.]
    assert fit(Clean(data_v4(root, True)), auto=True)[1] == p
    preview_clean(data_v4(root, True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--preview", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke(Path(tmp))
    else:
        import fcntl
        os.environ["HF_HUB_OFFLINE"] = "1"
        root = Path(os.environ["WORK_ROOT"])
        folder = root/"runs"/CLEAN
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/"train.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.preview:
                preview_clean(data_v4(root))
            else:
                fit(Clean(data_v4(root)), args.resume, args.auto_resume)
