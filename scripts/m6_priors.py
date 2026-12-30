"""M6-1 matched priors. Only the frozen chemical projection runs during optimization."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import torch
from torch.nn import functional as F

from cache_latents_v3 import (ALIGN_RUN, CACHE, PAIRED, checked_split, configuration, export,
                              order_hash)
from m6_splits import M6Data, OVERLAY
from stage3 import Stage3, emit, read_pt, vae
from t2s.models.alignment import ResidualProjector

RUNS = {"mlp_baseline": "stage6_mlp_v3", "flow_prior": "stage6_flow_control"}


class PriorData(Stage3):
    def __init__(self, root, smoke=False):
        self.root, self.smoke = root, smoke
        self.cache = root / CACHE
        path = self.cache / "manifest.json"
        if smoke and not path.exists():
            export(root, True)
        self.manifest = meta = json.loads(path.read_bytes())
        self.shards = meta["splits"]
        self.stage2 = root / "checkpoints" / ALIGN_RUN / "best.pt"
        self.mlp_path = root / "checkpoints/stage6_mlp_v3/best.pt"
        self.cfg = configuration(smoke)
        vae.set_seed(self.cfg["project"]["seed"])
        data = M6Data(root, self.cfg, smoke)
        if (data.lock["sha256"] != meta["stage1_sha256"]
                or data.splits_sha256 != meta["splits_sha256"]
                or vae.digest(self.stage2) != meta["stage2_sha256"]
                or vae.digest(root / "latent_cache/latent_stats.pt") != meta["stats_sha256"]):
            raise ValueError("Stale v3 features")
        self.provenance = {k: meta[k] for k in ("stage1_sha256", "stage2_sha256", "stats_sha256",
                                                 "splits_sha256")}
        self.provenance["manifest"] = vae.digest(path)
        self.folder, self.rows, self.val_rows = data.folder, data.rows, data.val
        self.train_smiles = {r["smiles"] for r in (data.train if smoke else
                                                   vae.read_rows(data.folder / vae.TRAIN))}
        for name, rows in self.rows.items():
            if order_hash(rows) != self.shards[name]["order_sha256"]:
                raise ValueError("Changed v3 cache order: " + name)
        self.tok, self.vae_path = data.tok, data.path
        self.device, self.enabled, self.dtype = data.device, data.enabled, data.dtype
        self.mean, self.std = (data.stats[k].to(self.device) for k in ("z_mean", "z_std"))
        state = torch.load(self.stage2, weights_only=True, map_location="cpu", mmap=True)
        if state["config"] != self.cfg:
            raise ValueError("Changed alignment configuration")
        c = self.cfg["alignment"]
        self.proj = ResidualProjector(c["chem_in_dim"], c["proj_hidden_dim"], c["align_dim"])
        prefix = "project.chem_proj."
        self.proj.load_state_dict({k[len(prefix):]: v for k, v in state["model"].items()
                                   if k.startswith(prefix)})
        self.proj.eval().requires_grad_(False).to(self.device)
        overlay = vae.load_config(OVERLAY)
        for name in RUNS:
            self.cfg[name].update(overlay[name])
            if smoke:
                self.cfg[name].update(epochs=1, validate=[1], sample_steps=2)

    def split(self, name, sequence=False, *, locked=False):
        if name not in PAIRED:
            raise ValueError("M6 prior training is restricted to ChEBI train_no_D / validation")
        rows = self.rows[name]
        compact = checked_split(self.cache, name, rows, self.cfg, self.shards[name]["sha256"])
        out = dict(smiles=[r["smiles"] for r in rows])
        for key in ("z_norm", "e_text"):
            out[key] = compact[key].to(self.device)
        if sequence:
            # Copy directly into the final ~6.24 GiB allocation; never concatenate host shards.
            n, length = len(rows), self.cfg["data"]["max_cache_text_len"]
            dim = self.cfg["alignment"]["text_in_dim"]
            out["text_seq"] = torch.empty(n, length, dim, dtype=torch.half, device=self.device)
            out["text_pad_mask"] = torch.empty(n, length, dtype=torch.bool, device=self.device)
            start = 0
            for rel in self.manifest["shards"][name]:
                if Path(rel).parent != Path(name) or vae.digest(self.cache / rel) != self.manifest["shard_sha256"][rel]:
                    raise ValueError("Invalid v3 sequence shard")
                part = read_pt(self.cache / rel)
                end = start + len(part["cids"])
                if (part["cids"] != compact["cids"][start:end] or any(
                        not torch.equal(part[k], compact[k][start:end]) for k in ("e_text", "z_norm"))):
                    raise ValueError("Mismatched pooled and sequence inputs")
                for key in ("text_seq", "text_pad_mask"):
                    dst, src = out[key][start:end], part[key]
                    if src.shape != dst.shape or src.dtype != dst.dtype:
                        raise ValueError("Bad sequence shape or precision")
                    dst.copy_(src)
                start = end
            if start != n:
                raise ValueError("Incomplete sequence export")
            if self.smoke:
                out["text_seq"] = out["text_seq"].float()
        return out


def _fit(data, kind, save, report, resume, *, train_split="train_no_D", guard=None):
    from train_align_v3 import _rng, _restore

    flow = kind == "flow_prior"
    cfg = data.cfg
    c = cfg[kind]
    batch, epochs = c["batch_size"], c["epochs"]
    train = data.split(train_split, sequence=flow)
    val = None if flow else data.split("val_len256")
    n = len(train["e_text"])
    steps = n // batch if flow else math.ceil(n / batch)
    warm, floor = c.get("warmup_steps", 0), c.get("min_lr", 1e-5) / c["lr"]

    def schedule(i):
        if i < warm:
            return (i+1)/warm
        t = min(1., (i-warm) / max(1, epochs*steps-warm-1))
        return floor + (1-floor)*.5*(1 + math.cos(math.pi*t))

    net = data.model(kind)
    ema = deepcopy(net).eval().requires_grad_(False) if flow else None
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c.get("weight_decay", .01),
                            fused=data.enabled)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=getattr(data, "scale", data.enabled), init_scale=1024.)
    history, step, elapsed = [], 0, 0.
    if resume:
        state = vae.load_checkpoint(resume, net, opt, sched, scaler, ema)
        extra = state["extra"]
        if state["config"] != cfg or extra["provenance"] != data.provenance or extra["kind"] != kind:
            raise ValueError("Mismatched prior state")
        step, history, elapsed = state["global_step"], extra["history"], extra["elapsed"]
        if len(history) != state["epoch"] or sched.last_epoch != step:
            raise ValueError("Mismatched epoch/step")
        _restore(extra["rng"])
    start = time.monotonic() - elapsed
    emit(run=save.name, rows=n, steps=steps, epochs=epochs, resume_step=step)
    for epoch in range(len(history)+1, epochs+1):
        tick = time.monotonic()
        if data.enabled:
            torch.cuda.reset_peak_memory_stats()
        net.train()
        before, totals = step, {}
        for idx in torch.randperm(n, device=data.device)[:steps*batch].split(batch):
            e, z = (train[k].index_select(0, idx).float() for k in ("e_text", "z_norm"))
            opt.zero_grad(set_to_none=True)
            with data.amp():
                if flow:
                    out = net.compute_loss(z, e, train["text_seq"].index_select(0, idx),
                                           train["text_pad_mask"].index_select(0, idx),
                                           c.get("logit_normal_t", True), data.proj,
                                           c.get("align_aux_weight", .05))
                else:
                    out = net.compute_loss(e, z)
            scaler.scale(out["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), c.get("grad_clip", 1.),
                                           error_if_nonfinite=not scaler.is_enabled())
            prev = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < prev:
                continue
            sched.step()
            step += 1
            if flow:
                torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in net.parameters()],
                                     1. - c["ema_decay"])
            for key, value in out.items():
                totals[key] = totals.get(key, 0.) + value.detach()
        if step == before:
            raise FloatingPointError("No successful updates")
        row = {key: total.item()/(step-before) for key, total in totals.items()}
        row.update(epoch=epoch, planned_epochs=epochs, global_step=step, lr=sched.get_last_lr()[0],
                   amp_skips=steps-(step-before), seconds=time.monotonic()-tick,
                   peak_vram_mb=torch.cuda.max_memory_allocated()/2**20 if data.enabled else 0.)
        if not flow:
            net.eval()
            with torch.inference_mode(), data.amp():
                row["val_mse"] = F.mse_loss(net(val["e_text"].float()).float(), val["z_norm"].float()).item()
        if save.name != RUNS[kind]:
            row.update(run=save.name, phase=kind, examples=n)
        if guard:
            guard(data.root, 1)
        if data.enabled and shutil.disk_usage(data.root).free < 6 * 2**30:
            raise OSError("Insufficient headroom for prior checkpoint")
        if epoch in c["validate"]:
            path = save / f"candidate_{epoch}.pt"
            vae.save_checkpoint(path, ema if flow else net, epoch=epoch, global_step=step, config=cfg,
                                extra=dict(provenance=data.provenance, kind=kind))
            row["candidate_sha256"] = vae.digest(path)
        history.append(row)
        emit(**row)
        extra = dict(provenance=data.provenance, kind=kind, history=history, rng=_rng(data.enabled),
                     elapsed=time.monotonic()-start)
        # No model is yet selectable: all chemical decoding is deferred.
        vae.save_checkpoint(save / "latest.pt", net, opt, sched, scaler, ema, epoch, step, None, cfg, extra)
        vae.write_json(report, dict(complete=False, history=history, global_step=step,
                                    config=cfg, provenance=data.provenance))
    return history, time.monotonic()-start


@torch.inference_mode()
def diagnostic(data, net, val, flow, size, *, full=False):
    from sample_and_eval import fcd
    text = val["e_text"].float()
    with data.amp():
        if flow:
            c = data.cfg["flow_prior"]
            noise = torch.randn(val["z_norm"][:size].shape, device=data.device,
                                generator=torch.Generator(device=data.device).manual_seed(42))
            z = torch.cat([net.sample(text[i], val["text_seq"][i], val["text_pad_mask"][i],
                                      c["sample_steps"], c["cfg_scale"], "heun", noise[i])
                           for i in vae.batches(range(min(size, len(text))), 256)])
        else:
            z = net(text).float()
    mse = F.mse_loss(z, val["z_norm"][:len(z)].float()).item()
    pred, refs = data.decode(z[:size]), val["smiles"][:size]
    result = data.score(pred, refs, z[:size], text[:size])
    for key in ("morgan_fts", "maccs_fts", "rdk_fts"):
        result[key] *= result["validity"]
    result.update(val_mse=F.mse_loss(z[:size], val["z_norm"][:size].float()).item(),
                  exact_count=round(result["exact_match"]*len(refs)))
    if not flow:
        result["val_mse_full"] = mse
    if full and not data.smoke:
        result.update(fcd(pred, refs))
    return result


def _select(data, kind, save, history, elapsed):
    start = time.monotonic()
    flow = kind == "flow_prior"
    net = data.model(kind).eval()
    val = data.split("val_len256", sequence=flow)
    best, leader = save / "best.pt", None
    for epoch in data.cfg[kind]["validate"]:
        row = history[epoch-1]
        path = save / f"candidate_{epoch}.pt"
        if vae.digest(path) != row["candidate_sha256"]:
            raise ValueError("Changed deferred candidate")
        state = read_pt(path)
        if state["extra"]["provenance"] != data.provenance or state["epoch"] != epoch:
            raise ValueError("Mismatched deferred candidate")
        net.load_state_dict(state["model"])
        del state
        metrics = diagnostic(data, net, val, flow, 256 if flow else 512)
        row["selection_val"] = metrics
        m = metrics["morgan_fts"]
        if not flow and abs(row["val_mse"]-metrics["val_mse_full"]) > 1e-6:
            raise ValueError("MLP full validation replay mismatch")
        score = (m, metrics["exact_match"]) if flow else (m-row["val_mse"], m)
        emit(candidate=epoch, score=score, val=metrics)
        if leader is None or score > leader:
            best_epoch, leader = epoch, score
            vae.save_checkpoint(best, net, epoch=epoch, global_step=row["global_step"], config=data.cfg,
                                best_metric=score[0], extra=dict(provenance=data.provenance, kind=kind))
    net.load_state_dict(read_pt(best)["model"])
    matched = diagnostic(data, net, val, flow, 512, full=True)
    emit(best_epoch=best_epoch, val_512=matched)
    return dict(history=history, best_epoch=best_epoch, best_sha256=vae.digest(best),
                config=data.cfg, provenance=data.provenance, complete=True, val_512=matched,
                global_step=history[-1]["global_step"], amp_skips=sum(r["amp_skips"] for r in history),
                peak_vram_mb=max(r["peak_vram_mb"] for r in history), elapsed=elapsed+time.monotonic()-start)


def run(data, kind, resume=None, auto=False, *, fit_only=False, run_name=None,
        train_split="train_no_D", guard=None):
    run_name = run_name or RUNS[kind]
    save = data.root / "checkpoints" / run_name
    report = data.root / "runs" / run_name / "metrics.json"
    latest = save / "latest.pt"
    if report.exists() and (result := json.loads(report.read_bytes())).get("complete"):
        if (auto and result["config"] == data.cfg and result["provenance"] == data.provenance
                and result["best_sha256"] == vae.digest(save / "best.pt")):
            return result
        raise ValueError("Completed prior changed or --auto-resume missing")
    if auto and latest.exists():
        resume = latest
    if not resume and latest.exists():
        raise FileExistsError("Use --auto-resume")
    if data.smoke or fit_only:
        history, elapsed = _fit(data, kind, save, report, resume, train_split=train_split, guard=guard)
        if fit_only:
            return
    else:
        # The CLI runs fitting in a child process, which has exited by this point.
        state = torch.load(latest, weights_only=True, map_location="cpu", mmap=True)
        extra = state["extra"]
        history, elapsed = extra["history"], extra["elapsed"]
        if (state["epoch"] != data.cfg[kind]["epochs"] or state["config"] != data.cfg
                or extra["kind"] != kind or extra["provenance"] != data.provenance):
            raise ValueError("Incomplete optimization or stale prior")
        del state
    # The optimizer, EMA and training feature tensors are out of scope before M1 is instantiated.
    if data.enabled:
        torch.cuda.empty_cache()
    result = _select(data, kind, save, history, elapsed)
    vae.write_json(report, result)
    for epoch in data.cfg[kind]["validate"]:
        (save / f"candidate_{epoch}.pt").unlink()
    return result


def main(kind):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3", action="store_true", required=True)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--fit-only", action="store_true", help=argparse.SUPPRESS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = PriorData(Path(tmp), True)
            result = run(data, kind)
            assert result["global_step"] == 2 and result == run(data, kind, auto=True)
    else:
        if not args.fit_only:
            subprocess.run([sys.executable, *sys.argv, "--fit-only"], check=True)
        run(PriorData(Path(os.environ["WORK_ROOT"])), kind, args.resume,
            args.auto_resume or not args.fit_only, fit_only=args.fit_only)


if __name__ == "__main__":
    main("flow_prior")
