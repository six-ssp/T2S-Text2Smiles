"""M5-2: full SciBERT hybrid training on immutable M5-1 pooled text priors."""
import argparse
from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import tempfile
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from cache_latents_v2 import ALIGN_RUN, checked_split
from select_stage1 import encoder
from stage3 import Stage3, emit, read_pt, vae, verified
from train_align import Alignment
from train_hybrid_decoder import Hybrid, buckets
from train_mlp_baseline import CompactStage3
from t2s.models import ChemicalLatentHybridDecoder

RUN = "stage5_hybrid_v2"
# The sealed M5-1 report binds both models, cache, statistics, vocab and input manifests.
M51_SHA = "f164aa9b4293f0d1fa8d63c92d347cb81de377f5f4d79d9beeb8ede9ab20277e"
COUNTS = dict(pubchemstm=120000, train_no_leak=26015, val_len256=3274, test_len256=3273)


class DataV2(CompactStage3):
    def __init__(self, root, smoke=False):
        self.folder = root / "data/chebi20"
        self.stage2 = root / "checkpoints" / ALIGN_RUN / "best.pt"
        self.mlp_path = root / "checkpoints/stage3a_mlp_v2/best.pt"
        self.pub_path = root / "data/pubchemstm/pubchemstm_clean.jsonl"
        if smoke:
            Stage3.__init__(self, root, True)
            self.tok.fit(["[Cl][Br]"])  # allow a real ten-way beam in CPU tests
            _, tiny, val, _ = vae.tiny_data()
            self.rows = dict(train_no_leak=tiny[:4], pubchemstm=tiny[4:], val_len256=val,
                             test_len256=val)
            self.train_keys = set()
            self.source = self.provenance
        else:
            report = root / "runs" / ALIGN_RUN / "metrics.json"
            if vae.digest(report) != M51_SHA:
                raise ValueError("Not the sealed M5-1 report")
            m5 = json.loads(report.read_text())
            if vae.digest(root / "latent_cache_v2/manifest.json") != m5["cache_v2_sha256"]:
                raise ValueError("M5-1 cache manifest changed")
            super().__init__(root, False)
            self.proj.to(self.device)
            pub, mlp = m5["pubchemstm"], m5["mlp_v2"]
            self.split_sha = pub["split_sha256"]
            if (self.vae_path.name != "best_a.pt" or self.provenance != mlp["provenance"]
                    or self.provenance["stage2_sha256"] != m5["best_sha256"]
                    or self.cfg != m5["config"] or self.cfg["mlp_baseline"] != mlp["config"]["mlp_baseline"]
                    or vae.digest(self.mlp_path) != mlp["best_sha256"]
                    or vae.digest(root / "data/stage1_unlabeled" / vae.VOCAB) != pub["vocab_sha256"]
                    or vae.digest(self.pub_path) != pub["sha256"] or pub["count"] != COUNTS["pubchemstm"]
                    or any(pub[k] != dict.fromkeys(vae.SPLITS, 0) for k in ("overlap", "cid_overlap"))
                    or any(vae.digest(self.folder / n) != self.split_sha[n] for n in (vae.TRAIN, "val.jsonl"))):
                raise ValueError("M5-1 source mismatch")
            self.source = dict(self.provenance, m51_sha256=M51_SHA, mlp_sha256=mlp["best_sha256"],
                               vocab_sha256=pub["vocab_sha256"], pubchemstm_sha256=pub["sha256"],
                               split_sha256=self.split_sha)
            self.train_keys = {r["inchikey"] for r in verified(self.folder, vae.TRAIN)}

        c = vae.load_config(vae.ROOT / "configs/m5_hybrid.yaml")
        c.update({k: self.cfg["data"][k] for k in ("max_text_len", "max_mol_len")})
        self.cfg["alignment"].update(freeze_text_layers=c["freeze_text_layers"], gradient_checkpointing=False)
        self.cfg["hybrid_decoder"] = c
        if smoke:
            c.update(batch_size=4)
            for p in c["phases"].values():
                p["epochs"] = 1

    def pooled(self, name, locked):
        if name not in COUNTS or (name == "test_len256" and not locked):
            raise ValueError("Reserved split")
        if self.smoke:
            rows = [dict(r, cid=str(i), description="synthetic " + r["smiles"])
                    for i, r in enumerate(self.rows[name])]
            _, rows = vae.encode_rows(self.tok, [], rows, self.cfg["data"]["max_mol_len"])
            return rows, torch.randn(len(rows), self.cfg["alignment"]["align_dim"]).half()
        if name in self.rows:
            rows = self.rows[name]
        else:
            if name == "pubchemstm":
                rows = list(vae.read_rows(self.pub_path))
            else:
                if vae.digest(self.folder / "test_rdkit.jsonl") != self.split_sha["test_rdkit.jsonl"]:
                    raise ValueError("Held-out split changed")
                rows = [r for r in verified(self.folder, "test_rdkit.jsonl") if r["selfies"]]
            if any(r["inchikey"] in self.train_keys for r in rows):
                raise ValueError(f"Unexpected ChEBI training overlap: {name}")
            _, rows = vae.encode_rows(self.tok, [], rows, self.cfg["data"]["max_mol_len"])
        if len(rows) != COUNTS[name]:
            raise ValueError(f"Wrong eligible count for {name}")
        shard = checked_split(self.cache, name, rows, self.cfg, self.shards[name]["sha256"])
        return rows, shard["e_text"]  # never expose posterior targets to the hybrid


class HybridV2(Hybrid):
    def __init__(self, data):
        self.data, self.source = data, data.source
        self.c = data.cfg["hybrid_decoder"]
        self.save = data.root / "checkpoints" / RUN
        self.report = data.root / "runs" / RUN / "metrics.json"
        self.mlp = data.model("mlp_baseline").eval().requires_grad_(False)
        self.align = Alignment(data)
        self.align.project.requires_grad_(False)
        if not data.smoke:
            state = read_pt(data.mlp_path)
            if state["extra"]["provenance"] != data.provenance:
                raise ValueError("MLP prior provenance changed")
            self.mlp.load_state_dict(state["model"])
            self.align.load_state_dict(read_pt(data.stage2)["model"])
            backbone = self.align.text.backbone
            if len(backbone.encoder.layer) != 12 or self.c["freeze_text_layers"] != 0:
                raise ValueError("Expected all twelve SciBERT layers")
            backbone.requires_grad_(True)
            backbone.pooler.requires_grad_(False)
            backbone.gradient_checkpointing_disable()
        stage1 = encoder(data.tok, data.cfg, data.device, data.vae_path)
        self.net = ChemicalLatentHybridDecoder(stage1, self.align.text, data.cfg["alignment"]["text_in_dim"],
                                               data.mean, data.std, self.c["chem_drop_prob"]).to(data.device)

    @torch.no_grad()
    def predict(self, text):
        with self.data.amp():
            z = torch.cat([self.mlp(x.to(self.data.device).float()).half().cpu() for x in text.split(2048)])
        if not torch.isfinite(z).all():
            raise FloatingPointError("Nonfinite FP16 predicted prior")
        return z

    def prepare(self, name, *, locked=False):
        rows, text = self.data.pooled(name, locked)
        tokens = []
        for part in vae.batches(rows, 4096):
            tokens.extend(self.align.tokenize(part))
        prior = self.predict(text)
        emit(split=name, kept=len(rows), prior_shape=list(prior.shape))
        return dict(tokens=tokens, targets=[r["ids"] for r in rows], cids=[r["cid"] for r in rows],
                    refs=[r["smiles"] for r in rows], text=text, prior=prior)

    def inputs(self, dataset, idx, drop=False):
        ids, mask = self.align.inputs(dataset["tokens"], idx)
        prior = None if drop else dataset["prior"][idx].to(self.data.device, dtype=torch.float32)
        return ids, mask, prior


def corpus(h, chebi, phase):
    if phase == "deep":
        return chebi
    pub = h.prepare("pubchemstm")
    return dict(tokens=pub["tokens"] + chebi["tokens"], targets=pub["targets"] + chebi["targets"],
                prior=torch.cat((pub["prior"], chebi["prior"])))


def epoch_cap(p, epoch, elapsed, planned):
    if "slow_epoch_seconds" in p:
        return min(planned, p["slow_epochs"]) if epoch == 1 and elapsed > p["slow_epoch_seconds"] else planned
    if epoch < 3:
        return planned
    # The clock includes completed validation and checkpoint I/O, not downtime.
    estimated = int(p["budget_seconds"] * epoch / max(elapsed, .001))
    return min(planned, max(p["min_epochs"], epoch, estimated))


def optimization(h, phase, steps, progress, *, scale=None):
    c = h.c
    p = c["phases"][phase]

    def factor(key):
        floor = p["min_lr_" + key] / p["lr_" + key]

        def decay(step):
            total = progress["planned_epochs"] * steps
            warm = round(total * c["warmup_fraction"])
            if step < warm:
                return (step + 1) / warm
            t = min(1., (step - warm) / max(1, total - warm - 1))
            return floor + (1 - floor) * (1 + math.cos(math.pi * t)) / 2
        return decay

    groups = {"text": [], "dec": []}
    for name, param in h.net.named_parameters():
        if param.requires_grad:
            groups["text" if name.startswith("text.") else "dec"].append(param)
    opt = torch.optim.AdamW([dict(params=params, lr=p["lr_" + k]) for k, params in groups.items()],
                            fused=h.data.enabled, weight_decay=c["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, [factor(k) for k in groups])
    # Legacy FP16 runs use the CUDA flag. BF16 keeps fused AdamW but disables scaling.
    scaler = torch.amp.GradScaler("cuda", enabled=h.data.enabled if scale is None else scale, init_scale=1024)
    return opt, scheduler, scaler


def checkpoint_text(net):
    net.text.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def train_epoch(h, dataset, ema, optim, phase, epoch, checkpointed):
    opt, scheduler, scaler = optim
    net, data, c = h.net, h.data, h.c
    seed = data.cfg["project"]["seed"] + epoch
    vae.set_seed(seed)
    net.train()
    if data.enabled:
        torch.cuda.reset_peak_memory_stats()
    params = [p for p in net.parameters() if p.requires_grad]
    shadow = [q for p, q in zip(net.parameters(), ema.parameters(), strict=True) if p.requires_grad]
    live = [p.detach() for p in params]
    batches = buckets(dataset, c["batch_size"], seed)
    steps = math.ceil(len(batches) / c["grad_accum"])
    total = torch.zeros((), device=data.device)
    skips = seen = 0

    def peak():
        return torch.cuda.max_memory_allocated() / 2**20 if data.enabled else 0.

    def backward(group):
        opt.zero_grad(set_to_none=True)
        counts = [sum(len(dataset["targets"][j]) - 1 for j in idx) for idx in group]
        combined = 0.
        for idx, count in zip(group, counts, strict=True):
            target = pad_sequence([dataset["targets"][j] for j in idx], batch_first=True).to(data.device)
            with data.amp():
                loss = net.compute_loss(*h.inputs(dataset, idx), target, c["label_smoothing"]) * (count/sum(counts))
            scaler.scale(loss).backward()
            combined = combined + loss.detach()
        return combined

    for i, group in enumerate(vae.batches(batches, c["grad_accum"]), 1):
        try:
            loss = backward(group)
        except torch.cuda.OutOfMemoryError:
            if checkpointed or peak() <= c["checkpoint_threshold_mib"]:
                raise
            loss = None
        if not checkpointed and peak() > c["checkpoint_threshold_mib"]:
            checkpoint_text(net)
            checkpointed = True
            emit(gradient_checkpointing=True, peak_vram_mb=peak())
        if loss is None:  # retry the entire accumulated update; optimizer has not stepped
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            loss = backward(group)
        total += loss
        seen += sum(map(len, group))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, c["grad_clip"])
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < scale:
            skips += 1
        else:
            scheduler.step()
            torch._foreach_lerp_(shadow, live, 1 - c["ema_decay"])
        if i % 100 == 0:
            print(f"phase={phase} epoch={epoch} batch={i}/{steps} loss={total.item()/i:.5f}", flush=True)
    if skips == steps or not torch.isfinite(total):
        raise FloatingPointError("No successful updates or nonfinite loss")
    return dict(phase=phase, epoch=epoch, samples=seen, loss=total.item()/steps, amp_skips=skips,
                lr_text=opt.param_groups[0]["lr"], lr_dec=opt.param_groups[1]["lr"],
                gradient_checkpointing=checkpointed, peak_vram_mb=peak())


def recover_best(save, phase, expected):
    path = save / ("broad_best.pt" if phase == "broad" else "best.pt")
    pending = path.with_suffix(".pending.pt")
    # A disconnect may fall between committing latest and publishing its new EMA.
    if pending.exists() and vae.digest(pending) == expected:
        os.replace(pending, path)
    if not path.exists() or vae.digest(path) != expected:
        raise ValueError(f"Missing or changed {phase} EMA")
    return path


def train(data, resume=None, auto=False):
    start = time.monotonic()
    h = HybridV2(data)
    c, net, cfg = h.c, h.net, data.cfg
    latest = h.save / "latest.pt"
    if auto and latest.exists():
        resume = latest
    if h.report.exists():
        report = json.loads(h.report.read_text())
        if report.get("training_complete"):
            if not auto:
                raise FileExistsError("Training already sealed")
            if report["source"] != h.source or report["config"] != cfg:
                raise ValueError("Sealed sources changed")
            recover_best(h.save, "deep", report["best_sha256"])
            return report["global_step"]
    if not resume and any(path.exists() for path in (latest, h.save / "broad_best.pt", h.save / "best.pt", h.report)):
        raise FileExistsError("Use --auto-resume")
    if h.report.with_name("weights.json").exists():
        raise FileExistsError("Validation already locked")

    state = None
    history, leaders, step, checkpointed = [], {}, 0, False
    if resume:
        state = torch.load(resume, weights_only=True, map_location="cpu", mmap=True)
        extra = state["extra"]
        if (state["config"] != cfg or extra["source"] != h.source
                or extra["phase"] not in c["phases"] or not {"optimizer", "scheduler", "ema", "scaler"} <= state.keys()):
            raise ValueError("Incompatible resume")
        history, leaders = extra["history"], extra["leaders"]
        if (history[-1]["epoch"], history[-1]["phase"], history[-1]["global_step"]) != (
                state["epoch"], extra["phase"], state["global_step"]):
            raise ValueError("Inconsistent history")
        for name, leader in leaders.items():
            recover_best(h.save, name, leader["sha256"])
        start -= extra["elapsed"]
        step, checkpointed = state["global_step"], history[-1]["gradient_checkpointing"]
        if checkpointed:
            checkpoint_text(net)

    chebi = h.prepare("train_no_leak")
    val = h.prepare("val_len256")
    for phase in ("broad", "deep"):
        if state and state["extra"]["phase"] != phase:
            continue
        p = c["phases"][phase]
        progress = dict(planned_epochs=p["epochs"])
        epoch, elapsed = 0, 0.
        if state:
            epoch = state["epoch"]
            elapsed = state["extra"]["phase_elapsed"]
            progress["planned_epochs"] = history[-1]["planned_epochs"]
            if epoch == progress["planned_epochs"]:
                state = None
                continue
            net.load_state_dict(state["model"])
        elif phase == "deep":
            path = recover_best(h.save, "broad", leaders["broad"]["sha256"])
            net.load_state_dict(read_pt(path)["model"])
            emit(phase=phase, initialized_from=leaders["broad"])
        emit(run=RUN, phase=phase, resume_step=step, **progress)
        dataset = corpus(h, chebi, phase)
        steps = math.ceil(len(dataset["tokens"]) / (c["batch_size"] * c["grad_accum"]))
        ema = deepcopy(net).eval().requires_grad_(False)
        optim = optimization(h, phase, steps, progress)
        if state:
            ema.load_state_dict(state["ema"])
            for obj, key in zip(optim, ("optimizer", "scheduler", "scaler"), strict=True):
                obj.load_state_dict(state[key])
            state = None
        phase_start = time.monotonic() - elapsed
        best = h.save / ("broad_best.pt" if phase == "broad" else "best.pt")
        while epoch < progress["planned_epochs"]:
            epoch += 1
            tick = time.monotonic()
            row = train_epoch(h, dataset, ema, optim, phase, epoch, checkpointed)
            checkpointed = row["gradient_checkpointing"]
            step += steps - row["amp_skips"]
            seconds = time.monotonic() - tick
            progress["planned_epochs"] = epoch_cap(p, epoch, time.monotonic() - phase_start,
                                                   progress["planned_epochs"])
            row.update(global_step=step, seconds=seconds, samples_per_sec=row["samples"]/seconds, **progress)
            pending = None
            if epoch == 1 or epoch % p["eval_every"] == 0 or epoch == progress["planned_epochs"]:
                row.update(h.validate(ema, val))
                if data.enabled:
                    row["peak_vram_mb"] = torch.cuda.max_memory_allocated()/2**20
                score = [row["val_exact_256"], row["val_morgan_256"]]
                if phase not in leaders or score > leaders[phase]["score"]:
                    pending = best.with_suffix(".pending.pt")
                    vae.save_checkpoint(pending, ema, epoch=epoch, global_step=step, best_metric=score[0],
                                        config=cfg, extra=dict(source=h.source, phase=phase, score=score))
                    leaders[phase] = dict(epoch=epoch, score=score, sha256=vae.digest(pending))
            history.append(row)
            emit(**row)
            elapsed = time.monotonic() - phase_start
            row["phase_elapsed"] = elapsed
            extra = dict(phase=phase, history=history, leaders=leaders, source=h.source,
                         elapsed=time.monotonic()-start, phase_elapsed=elapsed)
            vae.save_checkpoint(latest, net, *optim, ema, epoch, step, leaders[phase]["score"][0], cfg, extra)
            if pending:
                os.replace(pending, best)
            vae.write_json(h.report, dict(extra, best_epoch=leaders[phase]["epoch"], global_step=step,
                                          training_complete=False, **progress))
        del optim, ema, dataset
        net.zero_grad(set_to_none=True)
        gc.collect()

    result = dict(history=history, leaders=leaders, global_step=step, config=cfg, source=h.source,
                  best_epoch=leaders["deep"]["epoch"], best_sha256=leaders["deep"]["sha256"],
                  planned_epochs=history[-1]["planned_epochs"], elapsed=time.monotonic()-start,
                  training_complete=True)
    vae.write_json(h.report, result)
    emit(leaders=leaders, elapsed=result["elapsed"], completed_steps=step)
    return step


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = DataV2(Path(tmp), True)
            assert train(data) == train(data, auto=True) == 2
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        train(DataV2(Path(os.environ["WORK_ROOT"])), args.resume, args.auto_resume)
