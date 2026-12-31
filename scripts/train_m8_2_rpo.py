"""M8-2: length-normalized, tiered-margin RPO on Deep-stage OOF pairs.

The policy is differentiated in eval mode: each positive and negative sees the
same deterministic prompt memory as its reference at step zero. Replay updates
are ordinary canonical SFT + posterior anchoring, not artificial preferences.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from m6_fold_bank import digest_json
from m8_2_oof_pairs import load_pairs, smoke_run
from stage3 import emit, vae
from train_hybrid_v2 import optimization, recover_best
from train_hybrid_v3 import memory
from train_m8_2 import RPO, SFT, Run, exclusive, load_best, padded, replay, restore, space, update


def length_means(token_lp, mask):
    """Average over emitted tokens including EOS, never padding or BOS."""
    return token_lp.float().masked_fill(~mask, 0.).sum(-1) / mask.sum(-1).clamp_min(1)


def objective(policy, reference, delta, c):
    if policy.shape != reference.shape or policy.shape != (len(delta), 2) or delta.ndim != 1:
        raise ValueError("Expected [batch, positive/negative] logp and one margin per pair")
    ratios = policy.float() - reference.detach().float()
    u = ratios[:, 0] - ratios[:, 1]
    pref = -((.5+delta) * F.logsigmoid(c["beta_rpo"]*u - c["gamma"]*delta)).mean()
    return pref, -policy[:, 0].mean(), u.mean()


def plan(h, pairs, epoch):
    """Every OOF pair once; disjoint rotating replay windows until wrap."""
    c = h.c
    batch = c["rpo"]["batch_size"]
    seed = c["seed"]+epoch
    ext = replay(h, len(pairs), epoch)
    rng = random.Random(seed)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    order.sort(key=lambda i: (len(h.data.train[pairs[i]["index"]]["description"])//100,
                              max(len(h.data.train[pairs[i]["index"]]["ids"]), len(pairs[i]["negative"]))//16))
    groups = [("pref", idx) for idx in vae.batches(order, batch)]
    groups.extend(("replay", idx) for idx in vae.batches(ext, batch))
    rng.shuffle(groups)
    return groups, ext


def losses(h, ref, pairs, tokens, kind, idx):
    d, net, c = h.data, h.net, h.c["rpo"]
    if kind == "pref":
        prompt_ids = [pairs[i]["index"] for i in idx]
        gold = [d.train[i]["ids"] for i in prompt_ids]
        ids, mask = h.align.inputs(tokens, prompt_ids)
        seq = padded([s for g, i in zip(gold, idx, strict=True) for s in (g, pairs[i]["negative"])],
                     d.device).reshape(len(idx), 2, -1)
        delta = torch.tensor([pairs[i]["delta_r"] for i in idx], device=d.device)
        with d.amp():
            z, valid = net.canonical_targets(h.teacher, padded(gold, d.device))
            with torch.no_grad():
                lp, keep, _ = ref.sequence_logprobs(ids, mask, seq)
                anchor_policy = length_means(lp, keep).view(-1, 2)
            lp, keep, pred = net.sequence_logprobs(ids, mask, seq)
            policy = length_means(lp, keep).view(-1, 2)
            pref, nll, ratio = objective(policy, anchor_policy, delta, c)
            anchor, cosine = net.anchor_loss(pred, z, valid)
            full = pref + c["alpha_nll"]*nll + c["lambda_anchor"]*anchor
        return dict(loss=full, loss_pref=pref, loss_ce=nll, loss_anchor=anchor, bridge_cos=cosine,
                    delta_r=delta.mean(), log_ratio=ratio)
    if kind != "replay":
        raise ValueError(kind)
    rows = [d.rows["external"][i] for i in idx]
    gold = padded([r["ids"] for r in rows], d.device)
    prompt = h.align.inputs(h.align.tokenize(rows), range(len(rows)))
    with d.amp():
        z, valid = net.canonical_targets(h.teacher, gold)
        return net.compute_loss(*prompt, gold, z, valid, label_smoothing=0., lambda_anchor=c["lambda_anchor"])


def choose(history, tolerance):
    limit = history[0]["retention"]["val_nll_256"] + tolerance
    return max((r for r in history if r["retention"]["val_nll_256"] <= limit),
               key=lambda r: (r["val_exact_256"], r["val_morgan_256"]))


def train(root, smoke=False, auto=False, resume=None):
    start = time.monotonic()
    h = Run(root, smoke)
    d, net, c = h.data, h.net, h.c["rpo"]
    sft = restore(h, SFT, "deep")
    pairs, meta = load_pairs(root, smoke)
    if (meta["sft_sha256"] != sft["best_sha256"] or meta["broad_sha256"] != sft["leaders"]["broad"]["sha256"]
            or meta["total_prompts"] != len(d.train)
            or any(d.train[p["index"]]["inchikey"] != p["gold_key"] or p["inchikey"] in d.deny
                   for p in pairs)):
        raise ValueError("Wrong OOF prompts or parents")
    plans = [plan(h, pairs, e+1) for e in range(c["epochs"])]
    steps = len(plans[0][0])
    cuts = [0] + [epoch*steps+end for epoch in range(c["epochs"]) for end in (steps//2, steps)]
    source = dict(h.source, sft_sha256=meta["sft_sha256"], broad_sha256=meta["broad_sha256"],
                  pairs_sha256=meta["pairs_sha256"], total_pairs=len(pairs), oof_scope=meta["scope"],
                  rpo_sha256=vae.digest(Path(__file__)), plan_sha256=digest_json(plans),
                  replay_rows=len(plans[0][1]), replay_origin=h.c["replay_origin"], checkpoints=cuts)
    folder, report = root/"checkpoints"/RPO, root/"runs"/RPO/"metrics.json"
    latest = folder/"latest.pt"
    if auto and latest.exists():
        resume = latest
    if not resume and not auto and (latest.exists() or report.exists()):
        raise FileExistsError("RPO state exists; use --auto-resume")
    net.eval()
    ref = deepcopy(net).requires_grad_(False)
    ema = deepcopy(ref)
    schedule = dict(h.c, phases={"rpo": c})
    optim = optimization(SimpleNamespace(net=net, data=d, c=schedule), "rpo", steps,
                         dict(planned_epochs=c["epochs"]), scale=d.scale)
    p = dict(source=source, phase="rpo", epoch=0, history=[], leaders={}, global_step=0,
             planned_epochs=c["epochs"], steps_per_epoch=steps, total_steps=steps*c["epochs"])
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=not smoke)
        p = state["extra"]
        if (p["source"] != source or state["config"] != h.c or state["epoch"] != p["epoch"]
                or state["global_step"] != p["global_step"] or state["scheduler"]["last_epoch"] != p["global_step"]
                or [r["step"] for r in p["history"]] != cuts[:p["epoch"]+1]
                or p["global_step"] != cuts[p["epoch"]]
                or choose(p["history"], c["retention_tolerance"])["step"] != p["leaders"]["deep"]["step"]):
            raise ValueError("Changed RPO trajectory")
        recover_best(folder, "deep", p["leaders"]["deep"]["sha256"])
        for key, obj in zip(("model", "ema", "optimizer", "scheduler", "scaler"), (net, ema, *optim), strict=True):
            obj.load_state_dict(state[key])
        start -= p["elapsed"]
        del state
    emit(run=RPO, resume_step=p["global_step"], source=source)
    tokens = h.dataset(d.train)["tokens"]

    def publish():
        p["elapsed"] = time.monotonic()-start
        vae.write_json(report, dict(p, config=h.c, training_complete=False))

    def evaluate(half, stats):
        row = dict(phase="rpo", epoch=half/2, step=p["global_step"], global_step=p["global_step"], **stats,
                   **h.validate(ema, d.rows["val_256"]), retention=h.validate(ema, d.rows["retention"]))
        p["history"].append(row)
        p.update(epoch=half, epochs_completed=half/2)
        row["retention_pass"] = (row["retention"]["val_nll_256"] <=
                                 p["history"][0]["retention"]["val_nll_256"] + c["retention_tolerance"])
        if not smoke:
            p["free_gib"] = space(root, 4)
        pending = None
        if choose(p["history"], c["retention_tolerance"]) is row:
            pending = folder/"best.pending.pt"
            score = [row["val_exact_256"], row["val_morgan_256"]]
            vae.save_checkpoint(pending, ema, epoch=half, global_step=row["step"], best_metric=score[0],
                                config=h.c, extra=dict(phase="deep", source=source, score=score))
            p["leaders"]["deep"] = dict(epoch=half, step=row["step"], score=score,
                                        retention=row["retention"], sha256=vae.digest(pending))
        p["elapsed"] = time.monotonic()-start
        vae.save_checkpoint(latest, net, *optim, ema, half, p["global_step"],
                            p["leaders"]["deep"]["score"][0], h.c, p)
        if pending:
            pending.replace(folder/"best.pt")
        publish()
        emit(run=RPO, **row)

    if not p["history"]:
        evaluate(0, {})
    for half in range(p["epoch"]+1, len(cuts)):
        epoch = (half-1)//2
        groups, ext = plans[epoch]
        begin = cuts[half-1]-epoch*steps
        end = cuts[half]-epoch*steps
        sums, counts = {}, {}
        total = dict(pref=0, replay=0)
        for i in range(begin, end):
            kind, idx = groups[i]
            optim[0].zero_grad(set_to_none=True)
            values = losses(h, ref, pairs, tokens, kind, idx)
            optim[2].scale(values["loss"]).backward()
            step = p["global_step"]+1
            update(net, ema, optim, h.c["grad_clip"], min(c["ema_decay"], (1+step)/(10+step)))
            p["global_step"] = step
            total[kind] += len(idx)
            for key, val in values.items():
                if kind == "replay":
                    key = "replay_"+key
                sums[key] = sums.get(key, 0.) + val.detach()*len(idx)
                counts[key] = counts.get(key, 0) + len(idx)
            if (i+1) % 50 == 0 or i+1 == end:
                stats = {k: v.item()/counts[k] for k, v in sums.items()}
                stats.update(pref_count=total["pref"], replay_count=total["replay"],
                             replay_indices_sha256=digest_json(ext), lr_text=optim[0].param_groups[0]["lr"],
                             lr_dec=optim[0].param_groups[1]["lr"], **memory(d))
                p["live"] = dict(phase="rpo", epoch=epoch+1, batch=i+1, steps=steps, global_step=step, **stats)
                publish()
                emit(run=RPO, **p["live"])
        evaluate(half, stats)
    leader = p["leaders"]["deep"]
    recover_best(folder, "deep", leader["sha256"])
    if auto and report.exists():
        old = json.loads(report.read_bytes())
        if old.get("training_complete"):
            if any(old[k] != p[k] for k in ("history", "leaders", "source", "global_step")):
                raise ValueError("Changed completed RPO")
            return old
    p.update(best_step=leader["step"], best_epoch=leader["epoch"]/2, best_sha256=leader["sha256"],
             config=h.c, training_complete=True)
    vae.write_json(report, p)
    emit(run=RPO, complete=True, best_step=p["best_step"], best_sha256=p["best_sha256"])
    return p


def smoke(root):
    smoke_run(root)
    p = train(root, smoke=True)
    assert p["global_step"] == 2 and train(root, smoke=True, auto=True) == p
    assert load_best(root, RPO, smoke=True)[1] == p
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--resume", type=Path)
    grp.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke(Path(tmp))
    else:
        root = Path(os.environ["WORK_ROOT"])
        with exclusive(root, RPO):
            train(root, auto=args.auto_resume, resume=args.resume)
