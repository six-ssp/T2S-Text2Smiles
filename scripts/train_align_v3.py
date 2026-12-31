"""M6-1: fresh SciBERT, multi-positive alignment and graph-verified local hard negatives."""
import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import time

import numpy as np
from rdkit import Chem
import torch
from torch.nn import functional as F

from cache_latents_v3 import ALIGN_RUN, configuration, tokenizer_hash, validate
from stage2_data import read_pt, vae
from train_align import Alignment
from train_align_v2 import augmented, optimizer_for


RUN = ALIGN_RUN
STEREO = re.compile(r"(?<![a-zA-Z])(?:\d*[RSEZ](?=[),\]-])|[DL][-‐‑]|"
                    r"(?i:cis|trans|alpha|beta|α|β)(?![a-zA-Z]))")


def epoch_batches(tokens, repeat, size, seed, *, keep_tail=False):
    """Repeat by row index. Keep different captions of the same key as positives."""
    rng = random.Random(seed)
    order = list(range(len(tokens))) + list(range(repeat))
    rng.shuffle(order)
    if not keep_tail:
        order = order[:len(order)//size*size]
    order.sort(key=lambda i: (len(tokens[i])-1)//8)
    batches = list(vae.batches(order, size))
    if keep_tail and len(batches) > 1 and len(batches[-1]) == 1:
        # A singleton would have no in-batch negatives.
        batches[-1].append(batches[-2].pop())
    if repeat:
        members = [set(batch) for batch in batches]
        for i, batch in enumerate(batches):
            seen = set()
            for pos, row in enumerate(batch):
                if row in seen:
                    for distance in range(1, len(batches)):
                        j = (i + distance) % len(batches)
                        if row in members[j]:
                            continue
                        swap = next((k for k, alt in enumerate(batches[j])
                                     if alt not in members[i]), None)
                        if swap is not None:
                            batch[pos], batches[j][swap] = batches[j][swap], row
                            members[i].add(batch[pos])
                            members[j] = set(batches[j])
                            break
                    else:
                        raise ValueError("Insufficient distinct rows for broad batches")
                seen.add(batch[pos])
    rng.shuffle(batches)
    return batches


def _labels(items):
    index = {}
    return torch.tensor([index.setdefault(item, len(index)) for item in items])


class Targets:
    """Construct masks on CPU once per batch; an ambiguous caption is never a forced negative."""
    def __init__(self, rows, negatives, train):
        from m6_splits import normalize_text

        self.keys = _labels(r["inchikey"] for r in rows)
        texts = [normalize_text(r["description"]) for r in rows]
        linked = defaultdict(set)
        keys = self.keys.tolist()
        for text, key in zip(texts, keys):
            linked[text].add(key)
        self.conflicts = {i: linked[t] - {keys[i]} for i, t in enumerate(texts) if len(linked[t]) > 1}
        self.cued = torch.tensor([bool(STEREO.search(r["description"])) for r in rows])
        # Only matching first blocks can be stereo-only rivals. Check exact stereo-stripped
        # SMILES in these groups so that a charge/isotope change isn't mistaken for stereo.
        prefixes = [r["inchikey"].split("-")[0] for r in rows]
        counts = Counter(prefixes)
        n = len(train)

        def connectivity(i):
            if counts[prefixes[i]] == 1:
                return i
            if i < n:
                return negatives["connectivity"][i]
            mol = Chem.MolFromSmiles(rows[i]["smiles"])
            Chem.RemoveStereochemistry(mol)
            return Chem.MolToSmiles(mol)

        self.graphs = _labels(connectivity(i) for i in range(len(rows)))
        self.z = torch.cat((train, negatives["z_norm"]))
        self.choices = []
        neighbors = negatives["nearest"].tolist()
        for parity in (0, 1):
            indices, identities, stereo, typed = [], [], [], []
            for i, variants in enumerate(negatives["variants"]):
                a, b = neighbors[i][:2]
                v = variants[parity % len(variants)] if variants else None
                indices.append([a, n + v["z_idx"] if v else b])
                # Mutants cannot occur among positives. Real duplicate columns are
                # masked in the extension only and remain eligible in the margin.
                identities.append([keys[a], -1 if v else keys[b]])
                same = negatives["connectivity"]
                stereo.append([same[i] == same[a], v["family"] == "stereo" if v else same[i] == same[b]])
                typed.append(bool(v))
            if len(indices) != n:
                raise ValueError("Missing hard-negative anchors")
            self.choices.append(tuple(torch.tensor(x) for x in (indices, identities, stereo, typed)))

    def batch(self, batch, hard_epoch=None):
        idx = torch.tensor(batch)
        keys, graph = self.keys[idx], self.graphs[idx]
        positives = keys[:, None] == keys
        muted = ~self.cued[idx, None]
        stereo = (graph[:, None] == graph) & muted & ~positives
        collision = torch.zeros_like(positives)
        conflicts = [(j, torch.tensor(list(self.conflicts[i]))) for j, i in enumerate(batch)
                     if i in self.conflicts]
        for j, other in conflicts:
            collision[j] = torch.isin(keys, other)
        masks = dict(positive=positives, allowed=~(collision | stereo))
        stats = dict(positives=int(positives.sum()), ambiguous=int(collision.sum()),
                     stereo_masked=int(stereo.sum()))
        hard = None
        if hard_epoch is not None:
            ids, local, stereo, typed = (x[idx] for x in self.choices[hard_epoch % 2])
            hard = self.z[ids]
            duplicate = (local[:, :, None] == keys).any(-1)
            blocked = (local == keys[:, None])
            blocked[:, 1] |= local[:, 0] == local[:, 1]
            for j, other in conflicts:
                blocked[j] |= torch.isin(local[j], other)
            margin = ~(blocked | (muted & stereo))
            masks.update(rank=margin, extend=margin & ~duplicate)
            stats.update(typed=int(typed.sum()), local_ambiguous=int(blocked.sum()),
                         local_stereo_masked=int((muted & stereo).sum()),
                         in_batch_duplicates=int(duplicate.sum()), rank_terms=int(margin.sum()),
                         extra_terms=int(masks["extend"].sum()))
        return masks, hard, stats


def objective(text, mol, log_scale, positive, allowed, local=None, rank=None, extend=None,
              *, margin=.10, rank_weight=.25):
    """Symmetric multi-positive InfoNCE B; row-local extension E and admissible margin R."""
    with torch.amp.autocast(text.device.type, enabled=False):
        scale = log_scale.float().clamp(max=math.log(100.)).exp()
        sim = text.float() @ mol.float().T
        logits = scale * sim
        gold = logits.masked_fill(~positive, -torch.inf)
        base = logits.masked_fill(~allowed, -torch.inf)
        numerator = gold.logsumexp(1)
        t2m = (base.logsumexp(1) - numerator).mean()
        m2t = (base.logsumexp(0) - gold.logsumexp(0)).mean()
        loss = .5 * (t2m + m2t)
        out = dict(loss_base=loss.detach(), loss_t2m=t2m.detach(), loss_m2t=m2t.detach())
        if local is not None:
            cosine = (local.float() * text.float()[:, None]).sum(-1)
            extra = (scale * cosine).masked_fill(~extend, -torch.inf)
            ce = (torch.cat((base, extra), dim=1).logsumexp(1) - numerator).mean()
            gap = sim.diagonal()[:, None] - cosine
            count = rank.sum().clamp_min(1)
            hinge = (F.relu(margin - gap) * rank).sum() / count
            loss = .5 * (loss + ce) + rank_weight * hinge
            out.update(loss_hard=ce.detach(), loss_rank=hinge.detach(),
                       mean_gap=(gap.detach() * rank).sum() / count)
        return dict(out, loss=loss)


def _rng(enabled):
    name, arr, *rest = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, arr.tolist(), *rest), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if enabled else None)


def _restore(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["cpu"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])


def _checkpointing(model):
    model.text.backbone.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})


def train_epoch(data, model, cache, batches, tokens, phase, phase_epoch, step, optim, checkpointed,
                partial, checkpoint, *, progress=None):
    c = data.cfg["alignment"]
    opt, sched, scaler = optim
    cursor = partial.get("cursor", 0)
    start = time.monotonic() - partial.get("seconds", 0.)
    skips = partial.get("skips", 0)
    totals = Counter(partial.get("totals", {}))
    masks = Counter(partial.get("masks", {}))
    model.train()
    if data.enabled:
        torch.cuda.reset_peak_memory_stats()

    def peak():
        return max(partial.get("peak", 0.), torch.cuda.max_memory_allocated()/2**20 if data.enabled else 0.)

    def update(batch):
        hard_epoch = phase_epoch if phase == "hard" else None
        flags, hard, counts = cache["targets"].batch(batch, hard_epoch)
        flags = {k: v.to(data.device) for k, v in flags.items()}
        prob = c.get("smiles_aug_prob", data.cfg["data"]["smiles_aug_prob"])
        z = augmented(cache, torch.tensor(batch), prob)
        z = z.to(data.device, dtype=torch.float32)
        z.add_(torch.randn_like(z), alpha=c["noise_std"])
        if hard is not None:
            hard = hard.to(data.device, dtype=torch.float32)
            hard.add_(torch.randn_like(hard), alpha=c["noise_std"])
        opt.zero_grad(set_to_none=True)
        project = model.project
        with data.amp():
            pooled, _ = model.text(*model.inputs(tokens, batch))
            text, mol = project.encode_text(pooled), project.encode_chem(z)
            local = None if hard is None else project.encode_chem(hard.flatten(0, 1)).view(len(z), 2, -1)
        out = objective(text, mol, project.logit_scale, local=local, margin=c["margin"],
                        rank_weight=c["rank_weight"], **flags)
        if not torch.isfinite(out["loss"]):
            raise FloatingPointError("Nonfinite contrastive loss")
        scaler.scale(out["loss"]).backward()
        return {k: v.detach().item() for k, v in out.items()}, counts

    def attempt(batch):
        nonlocal checkpointed
        rng = _rng(True) if data.enabled and not checkpointed else None
        try:
            result = update(batch)
        except torch.cuda.OutOfMemoryError:
            if rng is None:
                raise
            result = None
        if result is None:
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            _checkpointing(model)
            checkpointed = True
            _restore(rng)
            result = update(batch)  # Never change the 128-way contrastive batch.
        return result

    if data.enabled and phase_epoch == 1 and not cursor:
        # Preflight the longest scheduled training batch, never a smaller loss.
        # Restore every stochastic stream, discard gradients and do not step.
        rng = _rng(True)
        longest = max(batches, key=lambda b: max(len(tokens[i]) for i in b))
        attempt(longest)
        opt.zero_grad(set_to_none=True)
        _restore(rng)
        if not checkpointed and peak() > c["checkpoint_threshold_mib"]:
            _checkpointing(model)
            checkpointed = True
        print(f"Preflight {phase}: tokens={max(len(tokens[i]) for i in longest)} "
              f"peak_mib={peak():.0f} checkpointing={checkpointed}", flush=True)

    for i, batch in enumerate(batches[cursor:], cursor + 1):
        values, counts = attempt(batch)
        totals.update(values)
        masks.update(counts)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"],
                                       error_if_nonfinite=not scaler.is_enabled())
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < scale:
            skips += 1
            if skips > 10:
                raise FloatingPointError("Repeated FP16 overflow")
            continue
        with torch.no_grad():
            model.project.logit_scale.clamp_(max=math.log(100.))
        sched.step()
        step += 1
        if not checkpointed and peak() > c["checkpoint_threshold_mib"]:
            _checkpointing(model)
            checkpointed = True
        if i == 1 or i % 50 == 0 or i == len(batches):
            if progress is not None:
                progress(batch=i, batches=len(batches), global_step=step, loss=totals["loss"]/i,
                         peak_vram_mb=peak(), seconds=time.monotonic()-start)
            print(f"phase={phase} epoch={phase_epoch} batch={i}/{len(batches)} "
                  f"loss={totals['loss']/i:.5f} peak_mib={peak():.0f} "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
        if step % 500 == 0 and i < len(batches):
            checkpoint(step, checkpointed, dict(cursor=i, skips=skips, totals=dict(totals),
                                              masks=dict(masks), peak=peak(), seconds=time.monotonic()-start))
    if skips == len(batches):
        raise FloatingPointError("No successful updates")
    examples = sum(map(len, batches))
    return dict(phase=phase, phase_epoch=phase_epoch, planned_epochs=c["epochs"], global_step=step,
                examples=examples, amp_skips=skips, peak_vram_mb=peak(), masks=dict(masks),
                mean_positive_count=masks["positives"]/examples, scale=scaler.get_scale(),
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if data.enabled else 0.,
                retries=torch.cuda.memory_stats()["num_alloc_retries"] if data.enabled else 0,
                free_mib=torch.cuda.mem_get_info()[0]/2**20 if data.enabled else None,
                gradient_checkpointing=checkpointed, seconds=time.monotonic()-start,
                lr=sched.get_last_lr()[0], lr_proj=sched.get_last_lr()[1],
                logit_scale=model.project.logit_scale.exp().item(),
                **{k: v/len(batches) for k, v in totals.items()})


def selection(row):
    # Sum integer hits before division: floating roundoff cannot break an exact tie.
    n = row["count"]
    return tuple(sum(round(n*row[f"{d}_r@{k}"]) for d in ("t2m", "m2t"))/(2*n) for k in (1, 5))


def run(data, resume=None, auto_resume=False, *, stop_after_broad=False):
    import m6_negatives

    root, cfg = data.root, data.cfg
    c, seed = cfg["alignment"], cfg["project"]["seed"]
    vae.set_seed(seed)
    save = root / "checkpoints" / RUN
    latest, best = save / "latest.pt", save / "best.pt"
    if auto_resume and latest.exists():
        resume = latest
    if not resume and (latest.exists() or best.exists()):
        raise FileExistsError("Use --auto-resume to continue")
    cache = data.prepare()
    negatives, summary = m6_negatives.prepare(data, data.train, cache["stats"])
    print(json.dumps(dict(negatives=summary, views=int(cache["counts"].sum()))), flush=True)
    rows = data.train + data.rows["pubchem_train_no_D"]
    cache["all"] = torch.cat((cache["train"], data.pub_z()))
    if len(rows) != len(cache["all"]):
        raise ValueError("Paired v3 pool mismatch")
    cache["targets"] = Targets(rows, negatives, cache["train"])
    del negatives
    if data.enabled:
        torch.cuda.empty_cache()
    model = Alignment(data)
    if not data.smoke:
        backbone = model.text.backbone
        layers = backbone.encoder.layer
        if (len(layers) != 12 or any(p.requires_grad for p in backbone.embeddings.parameters())
                or any(p.requires_grad != (i >= 2) for i, layer in enumerate(layers) for p in layer.parameters())
                or not all(p.requires_grad for p in backbone.pooler.parameters())):
            raise ValueError("Expected frozen embeddings and SciBERT layers 0–1 only")
    tokens = model.tokenize(rows)
    val_tokens = model.tokenize(data.val)
    source = dict(chebi=cache["provenance"], negatives_sha256=summary["sha256"],
                  splits_sha256=data.splits_sha256, tokenizer_sha256=tokenizer_hash(model))
    return fit(data, model, cache, tokens, val_tokens, summary, source, RUN, resume,
               stop_after_broad=stop_after_broad)


def fit(data, model, cache, tokens, val_tokens, summary, source, run_name, resume, *,
        stop_after_broad=False, keep_tail=False, guard=None):
    """Shared two-phase optimization, with caller-owned data and checkpoint namespace."""
    root, cfg = data.root, data.cfg
    c, seed = cfg["alignment"], cfg["project"]["seed"]
    save = root / "checkpoints" / run_name
    metrics = root / "runs" / run_name / "metrics.json"
    latest, best, candidate = save / "latest.pt", save / "best.pt", save / "candidate.pt"
    history, leaders, step, checkpointed, partial = [], {}, 0, False, {}
    state = read_pt(resume) if resume else None
    elapsed = 0.
    if state:
        extra = state["extra"]
        if state["config"] != cfg or extra["provenance"] != source:
            raise ValueError("Resume configuration or data changed")
        history, leaders = extra["history"], extra["leaders"]
        step, partial = state["global_step"], extra["partial"]
        checkpointed, elapsed = extra["gradient_checkpointing"], extra["elapsed"]
        if len(history) != state["epoch"] or (not partial and history[-1]["global_step"] != step):
            raise ValueError("Broken resume history")
        if checkpointed:
            _checkpointing(model)
        print(f"Resuming after epoch {len(history)}, step {step}", flush=True)
    start = time.monotonic() - elapsed

    def path(phase):
        return best if phase == "hard" else save / "broad_best.pt"

    def verify(phase):
        dest, sha = path(phase), leaders[phase]["sha256"]
        if not dest.exists() or vae.digest(dest) != sha:
            if not candidate.exists() or vae.digest(candidate) != sha:
                raise ValueError("Missing or changed phase checkpoint")
            candidate.replace(dest)
        return dest

    def report():
        return dict(history=history, config=cfg, provenance=source, negatives=summary, complete=False,
                    leaders=leaders, best_epoch=leaders.get("hard", {}).get("epoch"), global_step=step,
                    amp_skips=sum(r["amp_skips"] for r in history), elapsed=time.monotonic()-start,
                    peak_vram_mb=max(r["peak_vram_mb"] for r in history))

    def checkpoint(current_step, enabled, progress):
        if guard:
            guard(root, 3)
        if not data.smoke and shutil.disk_usage(root).free < 6*2**30:
            raise OSError("Insufficient disk headroom for alignment checkpoint")
        extra = dict(provenance=source, phase=phase, history=history, leaders=leaders, partial=progress,
                     rng=_rng(data.enabled), elapsed=time.monotonic()-start, gradient_checkpointing=enabled)
        vae.save_checkpoint(latest, model, *optim, epoch=len(history), global_step=current_step,
                            best_metric=leaders[phase]["score"][0] if phase in leaders else None,
                            config=cfg, extra=extra)

    for phase in leaders:
        verify(phase)
    first = 1
    for phase, params in c["phases"].items():
        end = first + params["epochs"] - 1
        if len(history) >= end:
            first = end + 1
            continue
        broad = phase == "broad"
        n = len(data.train)
        selected = tokens if broad else tokens[:n]
        repeat = n if broad else 0
        size = c["batch_size"]
        count = (len(selected) + repeat + (size-1 if keep_tail else 0)) // size
        if data.smoke:
            count = 1
        if guard:
            guard(root, 4, verbose=True)
        optim = optimizer_for(model, data, phase, count)
        if state and state["extra"]["phase"] == phase:
            model.load_state_dict(state["model"])
            for obj, key in zip(optim, ("optimizer", "scheduler", "scaler")):
                obj.load_state_dict(state[key])
            del obj
            _restore(state["extra"]["rng"])
        elif not broad:
            model.load_state_dict(read_pt(verify("broad"))["model"])
            print("Hard phase from", leaders["broad"], flush=True)
        state = None
        for epoch in range(len(history)+1, end+1):
            local = epoch - first + 1
            batches = epoch_batches(selected, repeat, size, seed+epoch, keep_tail=keep_tail)[:count]
            if not partial:
                vae.set_seed(seed+epoch)
            elif not 0 < partial["cursor"] < len(batches):
                raise ValueError("Invalid mid-epoch cursor")
            row = train_epoch(data, model, cache, batches, selected, phase, local, step, optim,
                              checkpointed, partial, checkpoint)
            partial = {}
            step, checkpointed = row["global_step"], row["gradient_checkpointing"]
            row.update(epoch=epoch)
            improved = False
            if local in params["validate"]:
                row.update(validate(model, data, val_tokens, cache["val"]))
                score = selection(row)
                row.update(selection_score=score)
                improved = phase not in leaders or score > leaders[phase]["score"]
                if improved:
                    vae.save_checkpoint(candidate, model, epoch=epoch, global_step=step,
                                        best_metric=score[0], config=cfg,
                                        extra=dict(provenance=source, phase=phase))
                    leaders[phase] = dict(score=score, epoch=epoch, phase_epoch=local, sha256=vae.digest(candidate))
            if run_name != RUN:
                row.update(run=run_name, min_batch=min(map(len, batches)),
                           full_batches=sum(len(b) == size for b in batches))
                if data.enabled:
                    row["peak_vram_mb"] = max(row["peak_vram_mb"], torch.cuda.max_memory_allocated()/2**20)
            history.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            checkpoint(step, checkpointed, {})
            if improved:
                candidate.replace(path(phase))
            vae.write_json(metrics, report())
        del optim
        if broad and stop_after_broad:
            return step
        first = end + 1
    model.load_state_dict(read_pt(verify("hard"))["model"])
    full = validate(model, data, val_tokens, cache["val"])
    winner = leaders["hard"]
    if any(history[winner["epoch"]-1][k] != v for k, v in full.items()):
        raise ValueError("Best validation replay mismatch")
    result = dict(report(), complete=True, best_sha256=winner["sha256"], val_len256=full)
    vae.write_json(metrics, result)
    print(json.dumps(dict(best=winner, val_len256=full, elapsed=result["elapsed"])), flush=True)
    return step


def main():
    from m6_splits import M6Data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    cfg = configuration(args.smoke_test)
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = M6Data(Path(tmp), cfg, True)
            assert run(data, stop_after_broad=True) == 1
            assert run(data, auto_resume=True) == 2
            latest = data.root / "checkpoints" / RUN / "latest.pt"
            assert run(data, resume=latest) == 2
            state = read_pt(latest)
            assert {"model", "optimizer", "scaler", "scheduler", "best_metric"} <= state.keys()
            assert state["extra"]["history"][-1]["loss_hard"] > 0
    else:
        run(M6Data(Path(os.environ["WORK_ROOT"]), cfg, False), args.resume, args.auto_resume)


if __name__ == "__main__":
    main()
