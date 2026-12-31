"""M8-1: null-prior clean Deep GRPO. No held-out loader or adaptive decoding.

One step is a fresh batch of prompt groups. The sampling policy is fixed for
both inner epochs, each of which performs exactly one AdamW update. Disable
dropout throughout (eval mode does not disable gradients).
"""
import argparse
from copy import deepcopy
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from m6_fold_bank import digest_json
from stage3 import emit, read_pt, vae
from train_hybrid_v2 import recover_best
from train_hybrid_v3 import memory, replay_indices
from train_hybrid_v4 import data_v4
from train_hybrid_v4_clean import CLEAN, Clean, load_clean
from t2s.utils.chemistry import smiles_to_selfies
from t2s.utils.rl_rewards import WEIGHTS, canonical_candidate, score_canonical

SFT = "b6ded8aed60bb78dbfac68567b5a9850265f072461be1b4a5cfb14e3d799e2fa"
RUN = "stage8_grpo_"
REWARD_KEYS = ("reward_total", "r_space", "r_tanimoto", "r_comp", "r_stereo", "r_exact")


def config(mode, smoke=False):
    c = vae.load_config(vae.ROOT/"configs/m8_1_grpo.yaml")
    c.update(mode=mode, weights=c.pop("rewards")[mode])
    if smoke:
        c.update(total_steps=2, log_every=1, eval_every=1, save_every=1, warmup_steps=1,
                 prompts_per_step=3, prompt_micro_batch=2, group_size=3, replay_rows=1)
    if (c["eval_every"] != c["save_every"] or c["eval_every"] % c["log_every"]
            or c["group_size"] < 2 or not 0 < c["prompt_micro_batch"] <= c["prompts_per_step"]
            or mode == "exact_only" and c["weights"] != WEIGHTS[mode]):
        raise ValueError("Invalid GRPO schedule or control weights")
    return c


def plan(n, pool, c):
    """Continuous stream: the last two prompts of epoch 1 are NOT dropped."""
    target, order, windows = c["total_steps"]*c["prompts_per_step"], [], []
    while len(order) < target:
        epoch = len(windows)+1
        local = replay_indices(len(pool), epoch, c["replay_rows"], c["seed"])
        replay = [pool[i] for i in local]
        windows.append(digest_json(replay))
        batch = list(range(n)) + [n+i for i in replay]
        random.Random(c["seed"]+epoch).shuffle(batch)
        order.extend(batch)
    order = order[:target]
    return order, dict(train_count=n, external_count=len(pool), replay_rows=c["replay_rows"],
                       pool_sha256=digest_json(pool), windows_sha256=windows,
                       order_sha256=digest_json(order), replay_used=sum(i >= n for i in order))


def provenance(h, c):
    d = h.data
    if h.run != CLEAN or h.c["chem_drop_prob"] != 1. or h.fold is not None:
        raise ValueError("Expected full clean null-prior SFT")
    report = json.loads(h.report.read_bytes())
    sha = vae.digest(h.save/"best.pt")
    if (not report["training_complete"] or sha != report["best_sha256"] or report["source"] != h.source
            or not d.smoke and sha != SFT):
        raise ValueError("Changed SFT source")
    # M7's external shard is heterogeneous. Preserve original shard indices
    # for text lookup, but *only* rotate rows whose final caption is PubChemSTM.
    ext = d.rows["external"]
    pool = [i for i, r in enumerate(ext) if d.smoke or r["origin"] == "pubchemstm"]
    if not d.smoke and (len(pool) != 82764 or len(d.train) != 26015 or len(d.deny) != 7423):
        raise ValueError("Unexpected M7 pool or deny identities")
    if (any(r["inchikey"] in d.deny for r in d.train)
            or any(ext[i]["inchikey"] in d.deny or ext[i]["inchikey"] in d.train_keys for i in pool)):
        raise ValueError("Prompt leakage")
    order, replay = plan(len(d.train), pool, c)
    source = dict(clean=h.source, sft_sha256=sha, replay=replay, deny_overlap=0,
                  deny_count=len(d.deny), replay_origin="pubchemstm",
                  implementation={name: vae.digest(vae.ROOT/name) for name in
                                  ("scripts/train_m8_grpo.py", "src/t2s/utils/rl_rewards.py",
                                   "src/t2s/models/hybrid_decoder.py")})
    return order, source


class Prompts:
    """Verify whole M7 pooled shards; tokenize only prompts used by this run."""

    def __init__(self, h, order):
        d = h.data
        train, train_x = d.pooled("train_no_leak")
        ext, ext_x = d.pooled("external")
        used = sorted(set(order))
        lookup = {i: j for j, i in enumerate(used)}
        self.indices = [lookup[i] for i in order]
        rows = [train[i] if i < len(train) else ext[i-len(train)] for i in used]
        self.text = torch.cat((train_x, ext_x))[used]
        self.tokens = [x for chunk in vae.batches(rows, 4096) for x in h.align.tokenize(chunk)]
        self.refs = [r["smiles"] for r in rows]

    def batch(self, h, step, size):
        idx = self.indices[(step-1)*size:step*size]
        ids, mask = h.align.inputs(self.tokens, idx)
        return ids, mask, self.text[idx], [self.refs[i] for i in idx]


@lru_cache(maxsize=32768)
def _selfies(smiles):
    return smiles_to_selfies(smiles)


@torch.no_grad()
def space_cosines(d, encoder, groups, text):
    """M7 reencode convention, but keep the frozen encoder resident on device."""
    unique = dict.fromkeys(s for row in groups for s in row if s)
    rows = [dict(smiles=s, selfies=sf) for s in unique if (sf := _selfies(s))]
    _, rows = vae.encode_rows(d.tok, [], rows, d.limit)
    kept = [r for r in rows if d.tok.unk_id not in r["ids"]]
    kept.sort(key=lambda r: len(r["ids"]))
    index = {r["smiles"]: i+1 for i, r in enumerate(kept)}
    slots = torch.tensor([[index.get(s, 0) for s in row] for row in groups], device=d.device)
    vectors = torch.zeros(len(kept)+1, text.size(-1), device=d.device)
    if kept:
        seq = pad_sequence([r["ids"] for r in kept], batch_first=True).to(d.device)
        with d.amp():
            mu, lv = encoder.encode(seq)
            z = encoder.reparameterize(mu, lv, deterministic=True).float()
            vectors[1:] = d.proj(((z-d.mean)/d.std).flatten(1)).float()
    cos = F.cosine_similarity(vectors[slots], text.to(d.device).float()[:, None], dim=-1).cpu()
    if not torch.isfinite(cos).all():
        raise FloatingPointError("Invalid alignment cosine")
    return cos


def reward_batch(d, encoder, seq, text, refs, c):
    groups = [[canonical_candidate(d.tok.decode(s), selfies=True) if d.tok.unk_id not in s
               else None for s in row] for row in seq.tolist()]
    cos = space_cosines(d, encoder, groups, text).tolist()
    # Same diagnostics, same frozen forwards in both arms. Only the weights differ.
    scores = [score_canonical(s, ref, v, c["mode"], weights=c["weights"])
              for group, ref, values in zip(groups, refs, cos, strict=True)
              for s, v in zip(group, values, strict=True)]
    stats = {k: sum(r[k] for r in scores)/len(scores) for k in REWARD_KEYS}
    stats["validity"] = sum(r["valid"] for r in scores)/len(scores)
    rewards = torch.tensor([r["reward_total"] for r in scores]).view(len(groups), -1)
    adv, active = advantages(rewards, c)
    stats["active_group_frac"] = active.float().mean().item()
    return adv.to(d.device), stats


def advantages(rewards, c):
    std = rewards.std(dim=1, correction=0, keepdim=True)
    active = std >= 1e-4
    z = (rewards-rewards.mean(1, keepdim=True))/std.clamp_min(c["adv_std_floor"])
    return z.clamp(-c["adv_clip"], c["adv_clip"]).masked_fill(~active, 0.), active.flatten()


def objective(new, old, ref, mask, entropy, adv, c):
    """Equal prompt/sequence weights irrespective of SELFIES length."""
    def mean(x):
        return (x.masked_fill(~mask, 0.).sum(1)/mask.sum(1).clamp_min(1)).mean()

    ratio = (new-old).clamp(-20., 20.).exp()
    eps = c["clip_eps"]
    a = adv.flatten()[:, None]
    pg = -mean(torch.minimum(ratio*a, ratio.clamp(1-eps, 1+eps)*a))
    diff = (ref-new).clamp(-20., 20.)
    kl = mean(torch.expm1(diff)-diff)
    loss = pg+c["kl_beta"]*kl
    return loss, torch.stack([loss.detach(), pg.detach(), kl.detach(), mean(entropy.detach()),
                              mean(((ratio-1.).abs() > eps).float())])


def lr_factor(i, c):
    if i < c["warmup_steps"]:
        return (i+1)/c["warmup_steps"]
    t = min(1., (i-c["warmup_steps"]+1)/(c["total_steps"]-c["warmup_steps"]))
    floor = c["min_lr_fraction"]
    return floor+(1.-floor)*(1.+math.cos(math.pi*t))/2


def optimizer(net, d, c):
    groups = {"text": [], "dec": []}
    for name, p in net.named_parameters():
        if p.requires_grad:
            groups["text" if name.startswith("text.") else "dec"].append(p)
    opt = torch.optim.AdamW([dict(params=group, lr=c["lr_"+k]) for k, group in groups.items()],
                            weight_decay=c["weight_decay"], fused=d.enabled)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_factor(i, c))
    return opt, sched, torch.amp.GradScaler("cuda", enabled=d.scale)


@torch.no_grad()
def update_ema(ema, net, count, c):
    decay = min(c["ema_decay"], (1+count)/(10+count))
    torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in net.parameters()], 1.-decay)


def train_step(h, prompts, net, ema, encoder, optim, rng, step, c):
    d, ref = h.data, h.net
    opt, sched, scaler = optim
    ids, mask, text, refs = prompts.batch(h, step, c["prompts_per_step"])
    with d.amp():
        seq = net.sample_group(ids, mask, None, d.tok.bos_id, d.tok.eos_id, c["group_size"],
                               c["temperature"], c["top_p"], c["top_k"], generator=rng)
    blocks = list(range(0, len(ids), c["prompt_micro_batch"]))
    inputs, frozen, old = [], [], []
    # Launch the frozen teacher before CPU graph conversion.
    with torch.no_grad(), d.amp():
        for i in blocks:
            j = i+c["prompt_micro_batch"]
            inputs.append((ids[i:j], mask[i:j], None, seq[i:j]))
            frozen.append(ref.sequence_logprobs(*inputs[-1])[0])
    adv, stats = reward_batch(d, encoder, seq, text, refs, c)
    summary = torch.zeros(5, device=d.device)
    for epoch in range(c["grpo_inner_epochs"]):
        opt.zero_grad(set_to_none=True)
        for k, i in enumerate(blocks):
            n = len(inputs[k][0])
            with d.amp():
                lp, keep, entropy = net.sequence_logprobs(*inputs[k])
            # No weight update until all micro-batches are consumed. Capture the
            # initial raw teacher-forced logp once, not the truncated sampler.
            if epoch == 0:
                old.append(lp.detach())
            loss, info = objective(lp, old[k], frozen[k], keep, entropy, adv[i:i+n], c)
            summary.add_(info, alpha=n/len(ids))
            scaler.scale(loss*(n/len(ids))).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), c["grad_clip"], error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        update_ema(ema, net, (step-1)*c["grpo_inner_epochs"]+epoch+1, c)
    stats.update(zip(("loss", "pg_loss", "kl", "entropy", "clip_frac"),
                     (summary/c["grpo_inner_epochs"]).tolist(), strict=True))
    stats.update(lr=opt.param_groups[1]["lr"], lr_text=opt.param_groups[0]["lr"], grad_norm=norm.item())
    sched.step()
    return stats


def choose(history, c):
    ceiling = history[0]["retention"]["val_nll_256"]+c["retention_tolerance"]
    valid = (r for r in history if "retention" in r and r["retention"]["val_nll_256"] <= ceiling)
    return max(valid, key=lambda r: (r["val_exact_256"], r["val_morgan_256"]))


def load_grpo(h, mode):
    """Replace the clean generator only, never the separate frozen retrieval tower."""
    c = config(mode, h.data.smoke)
    _, source = provenance(h, c)
    folder = h.data.root/"checkpoints"/(RUN+mode)
    report = json.loads((h.data.root/"runs"/(RUN+mode)/"metrics.json").read_bytes())
    winner = choose(report["history"], c)
    if (not report["training_complete"] or report["source"] != source or report["config"] != c
            or report["global_step"] != c["total_steps"] or report["best_step"] != winner["step"]
            or report["optimizer_steps"] != c["total_steps"]*c["grpo_inner_epochs"]
            or [r["step"] for r in report["history"] if "retention" in r] !=
            list(range(0, c["total_steps"]+1, c["eval_every"]))):
        raise ValueError("Incomplete GRPO or invalid validation selection")
    state = read_pt(recover_best(folder, "grpo", report["best_sha256"]))
    if (state["config"] != c or state["extra"]["source"] != source or state["extra"]["phase"] != "grpo"
            or state["global_step"] != winner["step"] or state["extra"]["retention"] != winner["retention"]
            or state["extra"]["score"] != [winner["val_exact_256"], winner["val_morgan_256"]]):
        raise ValueError("Mismatched GRPO winner")
    h.net.load_state_dict(state["model"])
    h.net.eval().requires_grad_(False)
    return report


def check_space(root, reserve=0):
    free = shutil.disk_usage(root).free / 2**30
    if free-reserve < 12:
        raise OSError(f"Require 12 GiB headroom + {reserve} GiB staging; have {free:.2f}")
    return free


def setup(h, c):
    d = h.data
    vae.set_seed(c["seed"])
    rng = torch.Generator(device=d.device).manual_seed(c["seed"])
    # Re-read the verified SFT even if the caller previously evaluated an RL arm.
    h.net.load_state_dict(read_pt(h.save/"best.pt")["model"])
    h.net.eval().requires_grad_(False)
    net = deepcopy(h.net).requires_grad_(True)
    if hasattr(net.text, "backbone"):
        net.text.backbone.pooler.requires_grad_(False)
    ema = deepcopy(h.net)
    return net, ema, d.model(), optimizer(net, d, c), rng


def fit(h, mode, resume=None, auto=False, gpu_smoke=False):
    start = time.monotonic()
    d, run = h.data, RUN+mode
    c = config(mode, d.smoke)
    order, source = provenance(h, c)
    save, report = d.root/"checkpoints"/run, d.root/"runs"/run/"metrics.json"
    latest = save/"latest.pt"
    if not d.smoke:
        check_space(d.root, 4)
    if auto and latest.exists():
        resume = latest
    if not resume and not gpu_smoke and any(p.exists() for p in (report, latest, save/"best.pt")):
        raise FileExistsError("Existing GRPO run; specify --auto-resume or --resume")
    net, ema, encoder, optim, rng = setup(h, c)
    step, history, leader = 0, [], None
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        p, step = state["extra"], state["global_step"]
        history, leader = p["history"], p["leader"]
        if (p["source"] != source or state["config"] != c or step != history[-1]["step"]
                or step % c["save_every"] or step > c["total_steps"]
                or leader["step"] != choose(history, c)["step"]
                or [r["step"] for r in history] != list(range(0, step+1, c["log_every"]))
                or state["scheduler"]["last_epoch"] != step):
            raise ValueError("Stale GRPO resume")
        recover_best(save, "grpo", leader["sha256"])
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        for name, obj in zip(("optimizer", "scheduler", "scaler"), optim, strict=True):
            obj.load_state_dict(state[name])
        rng.set_state(p["generator"])
        start -= history[-1]["elapsed"]
        del state, p

    emit(run=run, resume_step=step, amp=str(d.dtype), tf32=d.tf32, seed=c["seed"], sft=source["sft_sha256"],
         replay=source["replay"], deny_overlap=source["deny_overlap"], steps=c["total_steps"])
    if step < c["total_steps"]:
        prompts = Prompts(h, order)
        if gpu_smoke:
            if not d.enabled or not d.tf32 or d.scale:
                raise ValueError("Require A800 BF16/TF32")
            t = time.monotonic()
            stats = train_step(h, prompts, net, ema, encoder, optim, rng, 1, c)
            emit(gpu_smoke=True, seconds=time.monotonic()-t, **memory(d), **stats)
            return stats
        val, retention = h.dataset(d.val[:256]), h.dataset(d.rows["retention"])

    def publish():
        complete = step == c["total_steps"]
        vae.write_json(report, dict(history[-1], history=history, run=run,
                       total_steps=c["total_steps"], config=c, source=source,
                       training_complete=complete, status="completed" if complete else "running",
                       best_step=leader["step"], best_sha256=leader["sha256"]))

    def record(stats):
        nonlocal leader
        row = dict(step=step, global_step=step, optimizer_steps=step*c["grpo_inner_epochs"], **stats)
        evaluate = step % c["eval_every"] == 0 or step == c["total_steps"]
        if evaluate:
            row.update(h.validate(ema, val), retention=h.validate(ema, retention))
        row.update(memory(d), elapsed=time.monotonic()-start)
        history.append(row)
        if evaluate:
            row["retention_pass"] = (row["retention"]["val_nll_256"] <=
                                     history[0]["retention"]["val_nll_256"]+c["retention_tolerance"])
            if not d.smoke:
                row["free_gib"] = check_space(d.root, 4)
            epoch = math.ceil(step*c["prompts_per_step"]/(len(d.train)+c["replay_rows"]))
            pending = save/"best.pending.pt"
            # Commit the digest via latest before publishing a replacement EMA.
            improved = choose(history, c) is row
            if improved:
                score = [row["val_exact_256"], row["val_morgan_256"]]
                vae.save_checkpoint(pending, ema, epoch=epoch, global_step=step, best_metric=score[0],
                                    config=c, extra=dict(source=source, phase="grpo", score=score,
                                                         retention=row["retention"]))
                leader = dict(step=step, sha256=vae.digest(pending), score=score)
            extra = dict(source=source, history=history, leader=leader, generator=rng.get_state())
            vae.save_checkpoint(latest, net, *optim, ema, epoch, step, leader["score"][0], c, extra)
            if improved:
                os.replace(pending, save/"best.pt")
        publish()
        emit(run=run, best_step=leader["step"], **row)

    if not history:
        record(dict.fromkeys((*REWARD_KEYS, "loss", "pg_loss", "kl", "entropy", "clip_frac",
                              "active_group_frac", "validity", "lr"), None))
    else:
        publish()  # also repairs interruption between the final latest and report
    window = []
    tick = time.monotonic()
    while step < c["total_steps"]:
        step += 1
        stats = train_step(h, prompts, net, ema, encoder, optim, rng, step, c)
        window.append(stats)
        if step % c["log_every"] == 0 or step == c["total_steps"]:
            row = {k: sum(s[k] for s in window)/len(window) for k in stats}
            row.update(seconds_per_step=(time.monotonic()-tick)/len(window),
                       lr=stats["lr"], lr_text=stats["lr_text"], window=len(window))
            record(row)
            window.clear()
            tick = time.monotonic()
    return json.loads(report.read_bytes())


def tiny_clean(root):
    from train_hybrid_v4 import train
    from train_hybrid_v4_clean import fit as pretrain
    train(data_v4(root, True))
    pretrain(Clean(data_v4(root, True)))
    return load_clean(data_v4(root, True))[0]


def smoke(root):
    h = tiny_clean(root)
    for mode in WEIGHTS:
        result = fit(h, mode)
        assert result["optimizer_steps"] == 4
        assert result == fit(h, mode, auto=True) == load_grpo(h, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(WEIGHTS), default="tiered")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    group.add_argument("--smoke-test", action="store_true")
    group.add_argument("--gpu-smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke(Path(tmp))
    else:
        import fcntl
        root = Path(os.environ["WORK_ROOT"]).resolve()
        if root != Path("/root/autodl-tmp/t2s_work"):
            raise ValueError("Use the A800 workspace")
        folder = root/"runs"/(RUN+args.mode)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/"train.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit(load_clean(data_v4(root))[0], args.mode, args.resume, args.auto_resume, args.gpu_smoke)
