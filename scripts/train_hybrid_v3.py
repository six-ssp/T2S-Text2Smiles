"""M6-1: delayed-entry hybrid with an immutable Broad-3 bank and rotating replay."""
import argparse
from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from cache_latents_v3 import checked_split
from m6_fold_bank import (BANK, LOCK, TEACHER, check_seal, digest_json, generate_bank,
                          headroom, seal_fold)
from m6_priors import PriorData
from m6_splits import COUNTS, M6Data
from stage3 import Stage3, emit, read_pt, vae
from train_hybrid_decoder import buckets
from train_hybrid_v2 import M51_SHA, HybridV2, checkpoint_text, optimization, recover_best
from t2s.models.alignment import ResidualProjector

RUN = "stage6_hybrid_v3"
CHECKPOINT_INTERVAL = 500


class DataV3(PriorData):
    """Only pooled features are exposed. No test loader, even behind a flag."""

    def __init__(self, root, smoke=False, prior_lineage="m6_v3"):
        if prior_lineage not in ("m6_v3", "m5_v2"):
            raise ValueError("Unknown prior lineage")
        self.prior_lineage = prior_lineage
        if smoke:
            Stage3.__init__(self, root, True)
            self.tok.fit(["[Cl][Br][I][F][H][P][S][Si][B][=N][=O]"])
            _, tiny, val, _ = vae.tiny_data()
            self.rows = dict(train_no_D=tiny[:3], pubchem_train_no_D=tiny[3:5],
                             fold_d=tiny[5:7], retention=tiny[7:], val_len256=val)
            for name, rows in self.rows.items():
                for i, r in enumerate(rows):
                    pub = name in ("pubchem_train_no_D", "retention") or (name == "fold_d" and i == 1)
                    r.update(description="synthetic " + r["smiles"], source="pubchem" if pub else "chebi",
                             cid=name+str(i), inchikey=r["smiles"])
                vae.encode_rows(self.tok, [], rows, self.cfg["data"]["max_mol_len"])
            self.source = dict(self.provenance, prior_lineage=prior_lineage)
        elif prior_lineage == "m5_v2":
            self._locked_v2(root)
        else:
            super().__init__(root, False)
            self.proj.to(self.device)
            report = json.loads((root / "runs/stage6_mlp_v3/metrics.json").read_text())
            if (report["provenance"] != self.provenance or report["best_sha256"] != vae.digest(self.mlp_path)
                    or any(len(self.rows[k]) != n for k, n in COUNTS.items())):
                raise ValueError("Invalid v3 prior or split provenance")
            self.source = dict(self.provenance, mlp_sha256=report["best_sha256"])
        self.d_chebi = sum(r["source"] == "chebi" for r in self.rows["fold_d"])
        if (self.d_chebi != (1 if smoke else 2048)
                or any(r["source"] != ("chebi" if i < self.d_chebi else "pubchem")
                       for i, r in enumerate(self.rows["fold_d"]))):
            raise ValueError("Fold D ordering changed")
        keys = {k: {r["inchikey"] for r in self.rows[k]} for k in COUNTS}
        for name in ("fold_d", "retention", "pubchem_train_no_D"):
            if (len(keys[name]) != len(self.rows[name])
                    or any(keys[name] & other for k, other in keys.items() if k != name)):
                raise ValueError(f"Duplicate keys or leakage in {name}")

        c = vae.load_config(vae.ROOT / "configs/m6_1.yaml")["hybrid_decoder"]
        c.update({k: self.cfg["data"][k] for k in ("max_text_len", "max_mol_len")})
        self.cfg["alignment"].update(freeze_text_layers=c["freeze_text_layers"], gradient_checkpointing=False)
        self.cfg["hybrid_decoder"] = c
        if smoke:
            c.update(batch_size=3, fold_admission_epoch=2, replay_rows=1, cooldown_epoch=1)
            for p in c["phases"].values():
                p.update(epochs=1, validate=[1], retention=[1])

    def _locked_v2(self, root):
        """Bind the original MLP training manifest separately from the new inference cache."""
        from m6_pooled import CACHE, load_pooled

        self.root, self.smoke = root, False
        self.cache = root / CACHE
        report = root / "runs/stage5_align_v2/metrics.json"
        if vae.digest(report) != M51_SHA:
            raise ValueError("Not the pinned M5-1 report")
        m5 = json.loads(report.read_bytes())
        self.cfg = m5["config"]
        vae.set_seed(self.cfg["project"]["seed"])
        data = M6Data(root, self.cfg)
        self.manifest, self._text = load_pooled(root, data.rows)
        meta = self.manifest
        self.provenance = m5["mlp_v2"]["provenance"]
        if (meta["splits_sha256"] != data.splits_sha256 or meta["metrics_sha256"] != M51_SHA
                or meta["align_sha256"] != m5["best_sha256"] or meta["mlp_sha256"] != m5["mlp_v2"]["best_sha256"]
                or meta["mlp_provenance"] != self.provenance or data.lock["sha256"] != meta["stage1_sha256"]
                or self.cfg["mlp_baseline"] != m5["mlp_v2"]["config"]["mlp_baseline"]):
            raise ValueError("M5 prior/cache mismatch")
        self.stage2 = root / "checkpoints/stage5_align_v2/best.pt"
        self.mlp_path = root / "checkpoints/stage3a_mlp_v2/best.pt"
        self.source = dict(self.provenance, prior_lineage=self.prior_lineage,
                           pooled_manifest_sha256=vae.digest(self.cache / "manifest.json"),
                           splits_sha256=data.splits_sha256, metrics_sha256=M51_SHA,
                           align_sha256=meta["align_sha256"], mlp_sha256=meta["mlp_sha256"],
                           text_init="stage5_align_v2/best.pt", frozen_mlp="stage3a_mlp_v2/best.pt",
                           holdout_scope="hybrid updates only: D excluded B1-3; R excluded throughout",
                           upstream="align v2: full paired pool including D/R; MLP v2: eligible ChEBI incl. ChEBI D")
        self.folder, self.rows, self.val_rows = data.folder, data.rows, data.val
        self.train_smiles = {r["smiles"] for r in vae.read_rows(data.folder / vae.TRAIN)}
        self.tok, self.vae_path = data.tok, data.path
        self.device, self.enabled, self.dtype = data.device, data.enabled, data.dtype
        self.mean, self.std = (data.stats[k].to(self.device) for k in ("z_mean", "z_std"))
        # Use a separate frozen projection for reranking, not the evolving text copy.
        state = torch.load(self.stage2, weights_only=True, map_location="cpu", mmap=True)
        if state["config"] != self.cfg:
            raise ValueError("Changed M5 alignment configuration")
        c = self.cfg["alignment"]
        self.proj = ResidualProjector(c["chem_in_dim"], c["proj_hidden_dim"], c["align_dim"])
        prefix = "project.chem_proj."
        self.proj.load_state_dict({k[len(prefix):]: v for k, v in state["model"].items()
                                   if k.startswith(prefix)})
        self.proj.eval().requires_grad_(False).to(self.device)

    def pooled(self, name, locked=False):
        if name not in COUNTS:
            raise ValueError("Reserved split")
        rows = self.rows[name]
        if self.smoke:
            rng = torch.Generator().manual_seed(42 + list(COUNTS).index(name))
            return rows, torch.randn(len(rows), self.cfg["alignment"]["align_dim"], generator=rng).half()
        if self.prior_lineage == "m5_v2":
            return rows, self._text[name]
        shard = checked_split(self.cache, name, rows, self.cfg, self.shards[name]["sha256"])
        return rows, shard["e_text"]

    def split(self, name, sequence=False, *, locked=False):
        raise ValueError("Posterior latents and sequence shards are not hybrid inputs")


class HybridV3(HybridV2):
    """Same M1 decoder copy, predicted slots and fully trainable SciBERT as M5-2."""

    def __init__(self, data):
        super().__init__(data)
        self.save = data.root / "checkpoints" / RUN
        self.report = data.root / "runs" / RUN / "metrics.json"

    @torch.no_grad()
    def validate(self, model, ds):
        if model.training:
            raise ValueError("Validation requires EMA in eval mode")
        tok, refs = self.data.tok, ds["refs"][:256]
        pred, total_nll, count, generated = [], 0., 0, 0
        for idx in vae.batches(range(len(refs)), 64):
            target = pad_sequence([ds["targets"][i] for i in idx], batch_first=True).to(self.data.device)
            n = sum(len(ds["targets"][i])-1 for i in idx)
            args = self.inputs(ds, idx)
            with self.data.amp():
                loss = model.compute_loss(*args, target, label_smoothing=0.)
                seq = model.decode_greedy(*args, tok.bos_id, tok.eos_id)
            total_nll += n * loss.item()
            count += n
            # Ratio of generated/reference SELFIES token totals, excluding BOS, EOS and padding.
            generated += int(((seq != tok.pad_id) & (seq != tok.bos_id) & (seq != tok.eos_id)).sum())
            pred.extend(self.smiles(row) for row in seq.tolist())
        scores = vae.evaluate_smiles_predictions(pred, refs, compute_fcd=False)
        valid = scores["validity"]
        return dict(count=len(refs), val_nll_256=total_nll/count, val_exact_256=scores["exact_match"],
                    val_morgan_256=scores["morgan_fts"]*valid, val_maccs_256=scores["maccs_fts"]*valid,
                    val_valid_256=valid, val_length_ratio_256=generated/max(1, count-len(refs)))


def replay_indices(n, epoch, quota=4591, seed=42):
    """One permutation reused cyclically. A wrap cannot repeat a key within an epoch."""
    if not 0 < quota <= n or epoch < 1:
        raise ValueError("Invalid replay window")
    perm = list(range(n))
    random.Random(seed).shuffle(perm)
    start = (epoch - 1)*quota % n
    return perm[start:start+quota] + perm[:max(0, start+quota-n)]


def planned_updates(c, phase, early, full, chebi):
    size = c["batch_size"] * c["grad_accum"]
    epochs = c["phases"][phase]["epochs"]
    if phase == "deep":
        return epochs * math.ceil((chebi + c["replay_rows"]) / size)
    held = c["fold_admission_epoch"] - 1
    return held*math.ceil(early/size) + (epochs-held)*math.ceil(full/size)


def _take(ds, indices):
    return dict(tokens=[ds["tokens"][i] for i in indices], targets=[ds["targets"][i] for i in indices],
                prior=ds["prior"][indices])


def _merge(a, b):
    # No graph references, posterior targets or frozen embeddings in the optimizer's dataset.
    return dict(tokens=a["tokens"]+b["tokens"], targets=a["targets"]+b["targets"],
                prior=torch.cat((a["prior"], b["prior"])))


class Curriculum:
    def __init__(self, h):
        self.h = h
        self.chebi = h.prepare("train_no_D")
        self.pub = h.prepare("pubchem_train_no_D")
        self.early = _merge(self.chebi, self.pub)
        self.full = None

    def updates(self, phase):
        sizes = {k: len(v) for k, v in self.h.data.rows.items()}
        n = len(self.early["tokens"])
        return planned_updates(self.h.c, phase, n, n + sizes["fold_d"], sizes["train_no_D"] + self.h.data.d_chebi)

    def epoch(self, phase, epoch, seal):
        h = self.h
        if phase == "broad" and epoch < h.c["fold_admission_epoch"]:
            return self.early, dict(fold_d_admitted=False)
        if not seal:
            raise ValueError("Fold D cannot be admitted before sealing")
        if self.full is None:
            check_seal(h, seal["teacher_sha256"], seal)
            d = h.prepare("fold_d")
            split = h.data.d_chebi
            self.chebi = _merge(self.chebi, _take(d, list(range(split))))
            self.pub = _merge(self.pub, _take(d, list(range(split, len(d["tokens"])))))
            self.full = _merge(self.chebi, self.pub)
        if phase == "broad":
            return self.full, dict(fold_d_admitted=True)
        n, quota = len(self.pub["tokens"]), h.c["replay_rows"]
        indices = replay_indices(n, epoch, quota, h.data.cfg["project"]["seed"])
        replay = _take(self.pub, indices)
        ds = _merge(self.chebi, replay)
        share = sum(len(t)-1 for t in replay["targets"]) / sum(len(t)-1 for t in ds["targets"])
        cycle, cursor = divmod(epoch*quota, n)
        return ds, dict(fold_d_admitted=True, replay_count=quota, replay_unique=len(set(indices)),
                        replay_cycle=cycle, replay_cursor=cursor, replay_indices_sha256=digest_json(indices),
                        replay_token_share=share)


def _rng(cuda):
    kind, x, pos, has, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, x.tolist(), pos, has, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if cuda else None)


def _restore(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])


def memory(data):
    if not data.enabled:
        return dict(peak_vram_mb=0.)
    return dict(peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,
                free_vram_mb=torch.cuda.mem_get_info()[0]/2**20,
                allocation_retries=torch.cuda.memory_stats()["num_alloc_retries"])


def _guarded(h, progress, backward):
    """Retry a *whole* unstepped update with identical RNG; never apply partial gradients."""
    while True:
        rng = _rng(True) if h.data.enabled else None
        h.net.zero_grad(set_to_none=True)
        try:
            loss = backward(progress["micro_batch"])
        except torch.cuda.OutOfMemoryError:
            if not rng or (progress["checkpointed"] and progress["micro_batch"] <= 32):
                raise
            loss = None
        if not progress["checkpointed"] and (loss is None or (h.data.enabled and
                torch.cuda.max_memory_allocated() / 2**20 > h.c["checkpoint_threshold_mib"])):
            checkpoint_text(h.net)
            progress["checkpointed"] = True
            emit(gradient_checkpointing=True, **memory(h.data))
        elif loss is None:
            progress["micro_batch"] = 32
            emit(micro_batch=32, grad_accum=4)
        if loss is not None:
            return loss
        h.net.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        _restore(rng)


def preflight(h, progress):
    """Exercise legal worst lengths without any optimizer update or RNG drift."""
    if not h.data.enabled:
        return
    h.net.train()
    rng = _rng(True)
    data = h.data
    c = data.cfg["chem_vae"]

    def probe(b):
        ids = torch.ones(b, h.c["max_text_len"], device=data.device, dtype=torch.long)
        prior = torch.zeros(b, c["num_latents"], c["latent_dim"], device=data.device)
        target = ids.new_full((b, h.c["max_mol_len"]), data.tok.bos_id)
        with data.amp():
            loss = h.net.compute_loss(ids, ids, prior, target, h.c["label_smoothing"])
        loss.backward()
        return loss.detach()

    _guarded(h, progress, probe)
    h.net.zero_grad(set_to_none=True)
    progress["preflight"] = memory(data)
    emit(preflight=progress["preflight"])
    _restore(rng)


def train_epoch(h, ds, phase, epoch, optim, ema, progress, save):
    net, data, c = h.net.train(), h.data, h.c
    opt, schedule, scaler = optim
    seed = data.cfg["project"]["seed"] + epoch + (1000 if phase == "deep" else 0)
    vae.set_seed(seed)
    batches = buckets(ds, c["batch_size"], seed)
    groups = list(vae.batches(batches, c["grad_accum"]))
    order = digest_json(batches)
    smoothing = 0. if phase == "deep" and epoch >= c["cooldown_epoch"] else c["label_smoothing"]
    if data.enabled:
        torch.cuda.reset_peak_memory_stats()
    partial = progress["partial"]
    if partial is None:
        partial = progress["partial"] = dict(group=0, epoch=epoch, order_sha256=order, tokens=0,
                                             samples=0, amp_skips=0, seconds=0., loss_sum=0., peak_vram_mb=0.)
    elif (partial["epoch"] != epoch or partial["order_sha256"] != order
          or not 0 < partial["group"] < len(groups)):
        raise ValueError("Changed sampler on resume")
    else:
        _restore(progress.pop("rng"))
    params = [p for p in net.parameters() if p.requires_grad]
    shadow = [q for p, q in zip(net.parameters(), ema.parameters(), strict=True) if p.requires_grad]
    live = [p.detach() for p in params]
    tick = time.monotonic() - partial["seconds"]
    total = torch.tensor(partial["loss_sum"], device=data.device, dtype=torch.float32)
    for i, group in enumerate(groups):
        if i < partial["group"]:
            continue
        tokens = sum(len(ds["targets"][j])-1 for idx in group for j in idx)

        def backward(batch):
            combined = 0.
            for ids in group:
                for idx in vae.batches(ids, batch):
                    targets = [ds["targets"][j] for j in idx]
                    weight = sum(len(t)-1 for t in targets) / tokens
                    target = pad_sequence(targets, batch_first=True).to(data.device)
                    with data.amp():
                        loss = net.compute_loss(*h.inputs(ds, idx), target, smoothing) * weight
                    scaler.scale(loss).backward()
                    combined = combined + loss.detach()
            return combined

        loss = _guarded(h, progress, backward)
        total += loss * tokens
        partial["tokens"] += tokens
        partial["samples"] += sum(map(len, group))
        partial["group"] = i + 1
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, c["grad_clip"],
                                       error_if_nonfinite=not scaler.is_enabled())
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < before:
            partial["amp_skips"] += 1
            continue
        progress["global_step"] += 1
        schedule.step()
        torch._foreach_lerp_(shadow, live, 1 - c["ema_decay"])
        if (i+1) % 100 == 0:
            emit(phase=phase, epoch=epoch, batch=i+1, steps=len(groups), global_step=progress["global_step"],
                 loss=total.item()/partial["tokens"], amp_skips=partial["amp_skips"])
        if (phase == "broad" and progress["global_step"] % CHECKPOINT_INTERVAL == 0 and i+1 < len(groups)):
            partial.update(loss_sum=total.item(), seconds=time.monotonic()-tick,
                           peak_vram_mb=max(partial["peak_vram_mb"], memory(data)["peak_vram_mb"]))
            save()
    net.zero_grad(set_to_none=True)
    if (partial["amp_skips"] == len(groups) or not torch.isfinite(total)
            or partial["samples"] != len(ds["tokens"])):
        raise FloatingPointError("Failed or incomplete epoch")
    seconds = time.monotonic() - tick
    stats = memory(data)
    stats["peak_vram_mb"] = max(stats["peak_vram_mb"], partial["peak_vram_mb"])
    progress["partial"] = None
    return dict(phase=phase, epoch=epoch, global_step=progress["global_step"], samples=partial["samples"],
                loss=total.item()/partial["tokens"], label_smoothing=smoothing, target_tokens=partial["tokens"],
                lr_text=opt.param_groups[0]["lr"], lr_dec=opt.param_groups[1]["lr"], amp_scale=scaler.get_scale(),
                amp_skips=partial["amp_skips"], gradient_checkpointing=progress["checkpointed"],
                micro_batch=progress["micro_batch"], seconds=seconds, samples_per_sec=partial["samples"]/seconds,
                planned_epochs=c["phases"][phase]["epochs"], **stats)


def _resume(h, path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=not h.data.smoke)
    p = state["extra"]
    if (state["config"] != h.data.cfg or p["source"] != h.source or p["phase"] not in h.c["phases"]
            or (p["epoch"], p["global_step"]) != (state["epoch"], state["global_step"])
            or not {"optimizer", "scheduler", "ema", "scaler"} <= state.keys()):
        raise ValueError("Incompatible hybrid resume")
    epochs = [(phase, e) for phase in ("broad", "deep")
              for e in range(1, h.c["phases"][phase]["epochs"]+1)]
    completed = [(r["phase"], r["epoch"]) for r in p["history"]]
    if (completed != epochs[:len(completed)] or (completed and completed[-1] != (p["phase"], p["epoch"]))
            or (not completed and (p["phase"], p["epoch"]) != ("broad", 0))):
        raise ValueError("Inconsistent resume history")
    if p["fold_d"]:
        check_seal(h, p["teacher_sha256"], p["fold_d"])
    elif (p["phase"] == "deep" or p["epoch"] + int(bool(p["partial"])) >= h.c["fold_admission_epoch"]):
        raise ValueError("Missing Fold D seal")
    for phase, leader in p["leaders"].items():
        recover_best(h.save, phase, leader["sha256"])
    return state


def load_best(data):
    h = HybridV3(data)
    report = json.loads(h.report.read_text())
    if (not report["training_complete"] or report["source"] != h.source or report["config"] != data.cfg
            or report["best_sha256"] != report["leaders"]["deep"]["sha256"]):
        raise ValueError("Unfinished or stale hybrid run")
    check_seal(h, report["teacher_sha256"], report["fold_d"])
    state = read_pt(recover_best(h.save, "deep", report["best_sha256"]))
    if (state["config"] != data.cfg or state["extra"]["source"] != h.source
            or state["extra"]["phase"] != "deep" or state["epoch"] != report["best_epoch"]
            or state["extra"]["bank_sha256"] != report["fold_d"]["bank_sha256"]):
        raise ValueError("Wrong hybrid EMA")
    h.net.load_state_dict(state["model"])
    h.net.eval().requires_grad_(False)
    return h, report


def train(data, resume=None, auto=False):
    start = time.monotonic()
    report = data.root / "runs" / RUN / "metrics.json"
    if report.exists() and json.loads(report.read_text()).get("training_complete"):
        if not auto:
            raise FileExistsError("Training already complete")
        return load_best(data)[1]["global_step"]
    h = HybridV3(data)
    cfg, c, net = data.cfg, h.c, h.net
    latest = h.save / "latest.pt"
    if auto and latest.exists():
        resume = latest
    if not resume and any(path.exists() for path in (
            latest, h.save / "broad_best.pt", h.save / "best.pt", report, h.save / TEACHER,
            report.with_name(BANK), report.with_name(LOCK))):
        raise FileExistsError("Existing hybrid artifacts; use --auto-resume")
    state = _resume(h, resume) if resume else None
    if state:
        p = state["extra"]
        start -= p["elapsed"]
        net.load_state_dict(state["model"])
        if p["checkpointed"]:
            checkpoint_text(net)
    else:
        p = dict(phase="broad", epoch=0, global_step=0, leaders={}, history=[], partial=None,
                 checkpointed=False, micro_batch=c["batch_size"], source=h.source,
                 teacher_sha256=None, fold_d=None, replay_cycle=0, replay_cursor=0)
        preflight(h, p)
    corpus = Curriculum(h)
    val = h.prepare("val_len256")
    retention = h.prepare("retention")
    boundary = c["fold_admission_epoch"] - 1

    for phase in ("broad", "deep"):
        if phase == "broad" and p["phase"] == "deep":
            continue
        spec = c["phases"][phase]
        updates = corpus.updates(phase)
        emit(run=RUN, phase=phase, planned_epochs=spec["epochs"], planned_steps=updates,
             resume_step=p["global_step"], free_gib=headroom(data, phase))
        if phase != p["phase"]:
            check_seal(h, p["teacher_sha256"], p["fold_d"])
            path = recover_best(h.save, "broad", p["leaders"]["broad"]["sha256"])
            net.load_state_dict(read_pt(path)["model"])
            p.update(phase="deep", epoch=0)
        # Flatten the unequal early/late epoch sizes into ONE broad cosine. No
        # optimizer, scheduler, scaler or EMA reset occurs at Fold D admission.
        ema = deepcopy(net).eval().requires_grad_(False)
        optim = optimization(h, phase, updates, dict(planned_epochs=1))
        if state:
            ema.load_state_dict(state["ema"])
            for obj, key in zip(optim, ("optimizer", "scheduler", "scaler"), strict=True):
                obj.load_state_dict(state[key])
            del obj
            state = None

        def save():
            headroom(data, "latest")
            p["elapsed"] = time.monotonic() - start
            score = p["leaders"].get(phase, {}).get("score", [None])[0]
            extra = dict(p, rng=_rng(data.enabled))
            vae.save_checkpoint(latest, net, *optim, ema, p["epoch"], p["global_step"], score, cfg, extra)
            summary = dict(extra, config=cfg, training_complete=False, planned_epochs=spec["epochs"])
            del summary["rng"]
            vae.write_json(report, summary)

        def finish_seal():
            p["fold_d"] = seal_fold(h, ema, p["teacher_sha256"])
            p["history"][-1]["peak_vram_mb"] = max(p["history"][-1]["peak_vram_mb"], memory(data)["peak_vram_mb"])
            save()

        if phase == "broad" and p["epoch"] == boundary and not p["fold_d"]:
            finish_seal()
        while p["epoch"] < spec["epochs"]:
            epoch = p["epoch"] + 1
            ds, composition = corpus.epoch(phase, epoch, p["fold_d"])
            if phase == "deep":
                cycle, cursor = divmod((epoch-1)*c["replay_rows"], len(corpus.pub["tokens"]))
                if (cycle, cursor) != (p["replay_cycle"], p["replay_cursor"]):
                    raise ValueError("Changed replay cursor")
            row = train_epoch(h, ds, phase, epoch, optim, ema, p, save)
            p["epoch"] = epoch
            row.update(composition)
            if phase == "deep":
                p.update(replay_cycle=row["replay_cycle"], replay_cursor=row["replay_cursor"])
            pending = None
            if epoch in spec["validate"]:
                row.update(h.validate(ema, val))
                score = [row["val_exact_256"], row["val_morgan_256"]]
                eligible = phase == "deep" or epoch > boundary or (data.smoke and spec["epochs"] == boundary)
                if eligible and (phase not in p["leaders"] or score > p["leaders"][phase]["score"]):
                    best = h.save / ("broad_best.pt" if phase == "broad" else "best.pt")
                    pending = best.with_suffix(".pending.pt")
                    headroom(data, "best")
                    vae.save_checkpoint(pending, ema, epoch=epoch, global_step=p["global_step"],
                                        best_metric=score[0], config=cfg,
                                        extra=dict(source=h.source, phase=phase, score=score,
                                                   bank_sha256=(p["fold_d"] or {}).get("bank_sha256")))
                    p["leaders"][phase] = dict(epoch=epoch, score=score, sha256=vae.digest(pending))
            if epoch in spec["retention"]:
                row["retention"] = h.validate(ema, retention)
            row["peak_vram_mb"] = max(row["peak_vram_mb"], memory(data)["peak_vram_mb"])
            p["history"].append(row)
            emit(**row)
            at_boundary = phase == "broad" and epoch == boundary
            if at_boundary:
                if (h.save / TEACHER).exists():
                    raise FileExistsError("Unexpected preexisting teacher")
                headroom(data, "teacher")
                path = (h.save / TEACHER).with_suffix(".pending.pt")
                vae.save_checkpoint(path, ema, epoch=epoch, global_step=p["global_step"], config=cfg,
                                    extra=dict(source=h.source, phase=phase))
                p["teacher_sha256"] = vae.digest(path)
            save()  # durable commit of pending hashes BEFORE publishing or admitting D
            if pending:
                os.replace(pending, best)
            if at_boundary:
                finish_seal()
        # Only now inspect retention for the winning checkpoint, never for selection.
        leader = p["leaders"][phase]
        selected = next(r for r in p["history"] if r["phase"] == phase and r["epoch"] == leader["epoch"])
        if "retention" in selected:
            leader["retention"] = selected["retention"]
        else:
            path = recover_best(h.save, phase, leader["sha256"])
            ema.load_state_dict(read_pt(path)["model"])
            leader["retention"] = h.validate(ema, retention)
        del optim, ema
        gc.collect()

    check_seal(h, p["teacher_sha256"], p["fold_d"])
    p.pop("rng", None)
    result = dict(p, config=cfg, best_epoch=leader["epoch"], best_sha256=leader["sha256"],
                  peak_vram_mb=max(r["peak_vram_mb"] for r in p["history"]),
                  amp_skips=sum(r["amp_skips"] for r in p["history"]),
                  elapsed=time.monotonic()-start, training_complete=True)
    vae.write_json(report, result)
    emit(leaders=p["leaders"], elapsed=result["elapsed"], completed_steps=p["global_step"])
    return p["global_step"]


def smoke(prior_lineage="m6_v3"):
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
        data = DataV3(Path(tmp), True, prior_lineage)
        assert train(data) == train(DataV3(Path(tmp), True, prior_lineage), auto=True) == 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--prior-lineage", choices=("m6_v3", "m5_v2"), default="m6_v3")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        smoke(args.prior_lineage)
    else:
        import fcntl
        os.environ["HF_HUB_OFFLINE"] = "1"
        torch.set_num_threads(2)
        root = Path(os.environ["WORK_ROOT"])
        folder = root / "runs" / RUN
        folder.mkdir(exist_ok=True, parents=True)
        # OS releases this advisory file lock on an unclean process exit.
        with (folder / "train.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(DataV3(root, prior_lineage=args.prior_lineage), args.resume, args.auto_resume)
