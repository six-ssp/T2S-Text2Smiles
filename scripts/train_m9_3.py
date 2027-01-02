"""PCDes-only adaptation of the pinned Broad EMA, including the two OOF complements."""
import argparse
from copy import deepcopy
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch

import prepare_m9_3_pcdes as pc
import train_m9_2 as base
from m6_fold_bank import digest_json
from m9_data import sha, space, write_json
from stage3 import emit, read_pt, vae
from train_hybrid_v2 import checkpoint_text, optimization, recover_best
from train_hybrid_v4_clean import fold_of
from train_m9_3_align import setup

SFT = "stage9_3_dualspace_pcdes"
FOLD = "stage9_3_oof_"
RULE = "Final EMA only; retention_m9 NLL <= same Broad at 384 + 0.15. No fallback."


def config(smoke=False, fold=None):
    c = base.config(smoke, fold)
    c["phases"].pop("broad", None)
    c.update(max_text_len=384, log_every=10)
    spec = c["phases"]["deep"]
    spec.update(epochs=22 if fold else 45, validate=[] if fold else [1,5,10,15,20,25,30,35,40,45],
                retention=[] if fold else [15,30,45],
                stages=config_stages() if fold else
                [[1,.60,.25,.03],[34,.15,0.,.015],[38,.15,0.,0.],[40,.05,0.,0.]])
    c["oof"].update(epochs=22, per_fold=3072, stages=config_stages())
    if smoke:
        spec.update(epochs=2, validate=[] if fold else [1,2], retention=[] if fold else [2])
    return c


def config_stages():
    return [[1,.60,.25,.03],[18,.15,0.,.015],[20,.05,0.,0.]]


def rolling(root, save, smoke, reserve=0):
    # Short-lived OOF restarts must coexist with two large Adam states. RAM-backed
    # A800 storage survives SSH disconnects; a machine reset reruns an unsealed fold.
    sub = save.relative_to(root/"checkpoints")
    if smoke or str(sub) not in (FOLD+"A", FOLD+"B", "stage9_3_verifier_pcdes/smiles_only_pcdes"):
        return base.rolling(root, save, smoke, reserve)
    space(root, .25)
    actual = Path("/dev/shm/t2s_m93")/sub/"latest.pt"
    if actual.resolve() != actual or actual.with_suffix(".pt.tmp").is_symlink():
        raise ValueError("Unexpected restart location")
    actual.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(actual.parent).free < reserve + (1 << 30):
        raise OSError("A800 temporary restart space exhausted")
    link = save/"latest.pt"
    save.mkdir(parents=True, exist_ok=True)
    if not link.is_symlink() and not link.exists():
        link.symlink_to(actual)
    if not link.is_symlink() or link.resolve() != actual:
        raise ValueError("Unexpected restart link")
    return actual


class Run(base.Run):
    def __init__(self, root, smoke=False, fold=None, replay=True):
        self.fold, self.c = fold, config(smoke, fold)
        self.run = FOLD+fold if fold else SFT
        self.save = root/"checkpoints"/self.run
        self.report = root/"runs"/self.run/"metrics.json"
        self.align = setup(root, smoke, replay).eval().requires_grad_(False)
        self.data = d = self.align.data
        if smoke:
            for r in d.rows["retention_m9"]:
                r["text"] = r["description"]
        d.proj = self.align.project.chem_proj
        self.teacher = base.encoder(d.tok, d.cfg, d.device, d.vae_path)
        self.net = base.generator(self.teacher, self.align, d, self.c)
        if not smoke:
            state = read_pt(root/pc.BROAD)
            if (state["epoch"] != 4 or state["extra"]["phase"] != "broad" or
                    state["extra"]["source"]["pins"] != pc.PINS or state["config"] != base.config()):
                raise ValueError("Refuse any non-Broad initialization")
            self.net.load_state_dict(state["model"])
        self.train_ids = [i for i, r in enumerate(d.train) if fold_of(r["inchikey"]) != fold]
        self.source = dict(d.source, selection=RULE if not fold else "final OOF EMA",
                           broad_sha256=pc.BROAD_SHA, held_out_fold=fold, update_rows=len(self.train_ids),
                           indices_sha256=digest_json(self.train_ids), implementation=sha(Path(__file__)),
                           parent_code=sha(Path(base.__file__)))


class Curriculum(base.Curriculum):
    def __init__(self, h):
        self.h = h
        self.deep = [h.data.train[i] for i in h.train_ids]
        self.deep_tokens = h.align.tokenize(self.deep)
        self.broad = h.data.replay
        self.pool = list(range(len(self.broad)))
        self.quota = max(1, round(len(self.deep)*.15/.85))
        if not h.data.smoke and self.quota*h.c["phases"]["deep"]["epochs"] > len(self.pool):
            raise ValueError("Insufficient rotating replay")


def restore(h):
    report = pc.read(h.report)
    if (not report["training_complete"] or report["source"] != h.source or report["config"] != h.c
            or not report["history"][-1]["guard_pass"] or report["epoch"] != h.c["phases"]["deep"]["epochs"]):
        raise ValueError("Unverified PCDes generator")
    state = read_pt(recover_best(h.save, "deep", report["best_sha256"]))
    if (state["extra"]["source"] != h.source or state["epoch"] != report["epoch"] or state["config"] != h.c):
        raise ValueError("Wrong final EMA")
    h.net.load_state_dict(state["model"])
    return report


def train(root, smoke=False, auto=False, fold=None, resume=None, stop=None):
    h = Run(root, smoke, fold)
    c, d, net = h.c, h.data, h.net
    h.report.parent.mkdir(parents=True, exist_ok=True)
    h.save.mkdir(parents=True, exist_ok=True)
    if auto and not fold and h.report.exists() and pc.read(h.report)["training_complete"]:
        return restore(h)
    latest = rolling(root, h.save, smoke)
    if auto and latest.exists():
        resume = latest
    if latest.exists() and not resume:
        raise FileExistsError("Use --auto-resume")
    spec = c["phases"]["deep"]
    corpus = Curriculum(h)
    steps = math.ceil((len(corpus.deep)+corpus.quota)/c["batch_size"])
    p = dict(source=h.source, phase="deep", epoch=0, history=[], global_step=0, planned_epochs=spec["epochs"],
             partial=None, micro_batch=c["batch_size"], checkpointed=False, elapsed=0., steps_per_epoch=steps)
    ema = deepcopy(net).eval().requires_grad_(False)
    optim = optimization(h, "deep", steps, p, scale=d.scale)
    if resume:
        state = torch.load(resume, weights_only=True, map_location="cpu", mmap=not smoke)
        p = state["extra"]
        if (p["source"] != h.source or state["config"] != c or p["epoch"] != len(p["history"])
                or p["global_step"] != steps*p["epoch"] or state["global_step"] != p["global_step"]):
            raise ValueError("Changed generator lineage")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        for obj, key in zip(optim, ("optimizer", "scheduler", "scaler")):
            obj.load_state_dict(state[key])
        if p["checkpointed"]:
            checkpoint_text(net)
        del state
    else:
        if not smoke:
            base.preflight(h, p)
        if not fold:
            p["reference"] = h.validate(ema, d.rows["retention_m9"])
            emit(run=h.run, reference=p["reference"])
    start = time.monotonic()-p["elapsed"]

    def publish(checkpoint):
        p.update(elapsed=time.monotonic()-start)
        if checkpoint:
            rolling(root, h.save, smoke, sum(t.numel()*16 for t in net.parameters())+(64 << 20))
            vae.save_checkpoint(latest, net, *optim, ema, p["epoch"], p["global_step"],
                                p["history"][-1].get("val_exact_256"), c, p)
        write_json(h.report, dict(p, config=c, training_complete=False))

    while p["epoch"] < spec["epochs"]:
        epoch = p["epoch"]+1
        ds, info = corpus.epoch("deep", epoch)
        row = base.one_epoch(h, ds, "deep", epoch, info, optim, ema, p, publish)
        if epoch in spec["validate"]:
            val = h.validate(ema, d.rows["val_256"])
            row.update(val_exact_256=val["exact"], val_morgan_256=val["morgan"], val=val)
        if epoch in spec["retention"]:
            ret = h.validate(ema, d.rows["retention_m9"])
            row.update(retention_m9=ret, guard_pass=ret["nll"] <= p["reference"]["nll"]+.15)
        p["history"].append(row)
        p.update(epoch=epoch)
        emit(run=h.run, **row)
        publish(epoch % 5 == 0 or epoch in (1, spec["epochs"], stop))
        if epoch == stop:
            return p
    if not fold:
        if not p["history"][-1]["guard_pass"]:
            raise ValueError("Final EMA failed retention; no fallback")
        if not smoke:
            space(root, 1.7)
        best = h.save/"best.pt"
        vae.save_checkpoint(best, ema, epoch=p["epoch"], global_step=p["global_step"],
                            best_metric=p["history"][-1]["val_exact_256"], config=c, extra=dict(source=h.source))
        p.update(best_epoch=p["epoch"], best_sha256=sha(best))
    p.update(config=c, training_complete=True)
    write_json(h.report, p)
    return (h, ema, p) if fold else p


def smoke_test(root):
    assert train(root, True, stop=1)["global_step"] == 1
    assert train(root, True, auto=True)["global_step"] == 2
    assert train(root, True, auto=True)["best_epoch"] == 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke_test(Path(tmp))
    else:
        root = Path(os.environ["WORK_ROOT"])
        with pc.exclusive(root, SFT):
            train(root, auto=args.auto_resume, resume=args.resume)
