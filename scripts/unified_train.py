"""Branch-pinned adapter training. No independent alignment or verifier weights are loaded."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch

import m9_2_verifier as chebi_groups
import m9_3_verifier as pc_groups
import prepare_m9_3_pcdes as pc
import train_align_v5 as align
import train_m9_2 as chebi
import train_m9_3 as domain
import train_verifier as lists
from m6_fold_bank import digest_json
from m9_data import CORPUS, VOCAB, read_rows, sha, space, verify, write_json
from select_stage1 import encoder
from stage2_data import atomic_save, read_pt, vae
from train_m9_3_align import latent
from t2s.models import unified_backbone as unified
from t2s.models.verifier import ARMS_V2
from t2s.utils.config import resolve_amp_dtype

CONFIG = vae.ROOT/"configs/mainline/unified_backbone.yaml"
ANCHORS = dict(chebi20="e0c7952d89e100ebe67bc161f8b35a2362dfe3eb67028fff6808b0002a2d8e7e",
               pcdes="91770885561bda21d28299573065e55bf37fb7f25dfef325b78eb3f6ff1a762b")
ROLES = unified.ROLES


def read(path):
    return json.loads(path.read_bytes())


def run_name(branch):
    return "unified_chebi" if branch == "chebi20" else "unified_pcdes"


def tensor_hash(module):
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().contiguous().cpu().numpy())
    return h.hexdigest()


def recipe():
    return vae.load_config(CONFIG)


def training_hash():
    paths = [CONFIG, Path(__file__), Path(unified.__file__), Path(align.__file__), Path(lists.__file__)]
    return digest_json({p.name: sha(p) for p in paths})


class AlignedText(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, mask):
        return self.model.encode_text(ids, mask, "align")


class AlignmentView(torch.nn.Module):
    tokenize = align.AlignmentV5.tokenize
    inputs = align.AlignmentV5.inputs

    def __init__(self, model, tok, data):
        super().__init__()
        self.tokenizer, self.data = tok, data
        self.limit = data.cfg["data"]["max_text_len"]
        self.project = model.roles["align"]["heads"]
        self.text = AlignedText(model)


class Experiment:
    def __init__(self, root, branch, *, replay=False):
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.root, self.branch, self.cfg = root, branch, recipe()
        self.pcdes = branch == "pcdes"
        self.save = root/"checkpoints"/run_name(branch)
        self.folder = root/"runs"/run_name(branch)
        for path in (self.save, self.folder):
            path.mkdir(parents=True, exist_ok=True)
        space(root, 1)
        vae.set_seed(self.cfg["seed"])
        impl = domain if self.pcdes else chebi
        self.c = impl.config()
        self.path = root/"checkpoints"/impl.SFT/"best.pt"
        if sha(self.path) != ANCHORS[branch]:
            raise ValueError("Wrong branch anchor")
        cfg = align.configuration(root)
        cfg["data"]["max_text_len"] = 384 if self.pcdes else 224
        self.data = d = align.Runtime(root, cfg, "cuda", False)
        # Preserve the archived inference precision for generation and bank parity.
        # Training resolves its own mixed precision below.
        d.vae_path, stats, _, _ = (root/p for p in chebi.PINS)
        for name in list(chebi.PINS)[:2]:
            if sha(root/name) != chebi.PINS[name]:
                raise ValueError("Wrong chemical encoder or statistics")
        verify(root)
        d.stats = read_pt(stats)
        d.stats["z_std"] = d.stats["z_std"].clamp_min(1.e-3)
        d.mean, d.std = (d.stats[k].to(d.device) for k in ("z_mean", "z_std"))
        d.tok = vae.MoleculeTokenizer.load(root/CORPUS/VOCAB)
        d.limit = 384
        if self.pcdes:
            d.train, d.val, d.replay, d.deny, info = pc.load(root, replay)
            if len(d.train) != 9108 or len(d.val) != 1483:
                raise ValueError("PCDes counts changed")
        else:
            _, info = chebi.enum.load(root, d.tok)
            d.deny = set(read(root/chebi.enum.CACHE/"blocked.json"))
            d.val = list(read_rows(root, "val_len256"))
            for r in d.val:
                r.update(description=r["text"], ids=d.tok.encode(r["selfies"], max_len=384))
        if any(info["overlap"].values()) or not {r["inchikey"] for r in d.val} <= d.deny:
            raise ValueError("Split firewall changed")
        self.source = dict(branch=branch, generator=ANCHORS[branch], training=training_hash(),
                           enum=sha(root/(pc.CACHE if self.pcdes else chebi.enum.CACHE)/"manifest.json"),
                           overlap=info["overlap"], validation=digest_json([r["inchikey"] for r in d.val[:512]]))
        # Construct only the native text module and tokenizer. The base weights
        # are overwritten strictly from the chosen generator before head creation.
        shell = align.AlignmentV5(align.Runtime(root, cfg, "cpu", False))
        self.tok = shell.tokenizer
        self.tok.t2s_text_length = cfg["data"]["max_text_len"]
        text = shell.text
        weights = self.state()
        text.load_state_dict({k[5:]: v for k, v in weights.items() if k.startswith("text.")})
        self.source["anchor_sha256"] = tensor_hash(text)
        del weights, shell
        self.model = unified.UnifiedModel(text, self.tok, cfg["alignment"], self.cfg).to(d.device)
        self.align = AlignmentView(self.model, self.tok, d)
        d.proj = self.align.project.chem_proj
        if unified.count(text) != 335141888 or len(text.backbone.encoder.layer) != 24:
            raise ValueError("Unexpected text anchor")
        print(self.source, self.model.accounting(), flush=True)

    def state(self):
        return torch.load(self.path, mmap=True, map_location="cpu", weights_only=True)["model"]

    def status(self, phase, **progress):
        space(self.root, .5)
        write_json(self.folder/"status.json", dict(phase=phase, **progress))

    def load(self, role):
        report = read(self.folder/(role+".json"))
        path = self.save/(role+".pt")
        if (not report["complete"] or report["source"] != self.source or
                sha(path) != report["sha256"] or report["role"] != role):
            raise ValueError("Changed adapter or lineage")
        state = read_pt(path)
        if state["anchor_sha256"] != self.source["anchor_sha256"] or state["role"] != role:
            raise ValueError("Wrong role or anchor")
        self.model.roles[role].load_state_dict(state["model"])
        return report


def alignment_inputs(exp):
    d, c = exp.data, exp.cfg["align"]
    if not exp.pcdes:
        d.train, d.replay = [], []
        for row in read_rows(exp.root, "paired"):
            if row["source"] == "chebi":
                d.train.append(row)
            elif row["source"] == "pubchem":
                d.replay.append(row)
        keys = {r["inchikey"] for r in d.train}
        d.replay = [r for r in d.replay if r["inchikey"] not in keys]
        random.Random(42).shuffle(d.replay)
    n = len(d.train)
    quota = round(n*c["replay"]/(1-c["replay"]))
    epochs = c["epochs"][exp.branch]
    rows = d.train + d.replay[:quota*epochs]
    if len(rows) != n+quota*epochs or n == 0 or d.deny.intersection(r["inchikey"] for r in rows):
        raise ValueError("Leaking or incomplete alignment data")
    for row in rows:
        if "ids" not in row:
            row["ids"] = d.tok.encode(row["selfies"], max_len=384)
            if len(row["ids"]) != row["length"] or d.tok.unk_id in row["ids"]:
                raise ValueError("Truncated alignment molecule")
    d.replay = []
    teacher = encoder(d.tok, d.cfg, d.device, d.vae_path)
    z = latent(teacher, d, rows)
    val = latent(teacher, d, d.val[:512])
    targets = align.Targets(rows, n, z)
    tokens = exp.align.tokenize(rows)
    meta = dict(anchors=n, replay_per_epoch=quota, replay_total=quota*epochs, overlap=0,
                rows=digest_json([(r["inchikey"], r["text"]) for r in rows]))

    def batches(epoch):
        start = n + (epoch-1)*quota
        selected = list(range(n)) + list(range(start, start+quota))
        parts = align.epoch_batches([tokens[i] for i in selected], n, c["batch_size"], "broad", 0, 42+epoch)
        return [[selected[i] for i in batch] for batch in parts]

    return rows, targets, tokens, val, batches, meta


def optimizer(module, cfg, c, steps):
    groups = [dict(params=module[key].parameters(), lr=c[lr]) for key, lr in
              (("lora", "lr"), ("heads", "head_lr"))]
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"], fused=next(module.parameters()).is_cuda)
    warm = math.ceil(steps*cfg["warmup"])

    def factor(step):
        if step < warm:
            return (step+1)/warm
        t = min(1., (step+1-warm)/max(1, steps-warm))
        return cfg["floor"] + (1-cfg["floor"])*.5*(1+math.cos(math.pi*t))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def update(module, opt, scaler, cfg, compute):
    for _ in range(16):
        opt.zero_grad(set_to_none=True)
        stats = compute()
        if not all(math.isfinite(x) for x in stats):
            raise FloatingPointError("Nonfinite loss")
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), cfg["clip"])
        if not torch.isfinite(norm):
            if not scaler.is_enabled():
                raise FloatingPointError("Nonfinite gradient")
            scaler.update(new_scale=scaler.get_scale()/2)
            continue
        scaler.step(opt)
        scaler.update()
        return stats
    raise FloatingPointError("Repeated gradient overflow")


def alignment_step(model, batch, targets, tokens, epoch, c, scaler, dtype):
    device = model.data.device
    flags, hard, _ = targets.batch(batch, epoch if targets.neighbors is not None else None)
    with torch.amp.autocast(device.type, dtype=dtype, enabled=device.type=="cuda"):
        pooled, _ = model.text(*model.inputs(tokens, batch))
        p = model.project
        text = p.encode_text(pooled)
        mol = p.encode_chem(targets.z[batch].to(device, dtype=torch.float))
        local = None if hard is None else p.encode_chem(
            hard.flatten(0, 1).to(device, dtype=torch.float)).view(len(batch), 2, -1)
    result = align.objective(text, mol, p.logit_scale, local=local, margin=c["margin"],
                             rank_weight=c["hinge"], **{k:v.to(device) for k,v in flags.items()})
    scaler.scale(result["loss"]).backward()
    return [result["loss"].item(), result.get("loss_rank", torch.tensor(0.)).item()]


def verification_step(model, rows, batch, tok, c, scaler, dtype, device):
    micro = c["batch_size"]
    stats = torch.cat([lists.batch_stats(rows, batch[i:i+micro], tok, c, model, scaler, dtype, device,
                                         len(batch))[0] for i in range(0, len(batch), micro)])
    return [*stats.mean(0).tolist(), (stats[:, 3] == 1).float().mean().item()]


def fit(exp, role, auto=False):
    report = exp.folder/(role+".json")
    latest, final = exp.save/"latest.pt", exp.save/(role+".pt")
    if report.exists() and read(report)["complete"]:
        if not auto:
            raise FileExistsError("Use --auto-resume")
        exp.load(role)
        if latest.exists() and read_pt(latest)["config"]["role"] == role:
            latest.unlink()
        return
    if latest.exists() and not auto:
        raise FileExistsError("Use --auto-resume")
    exp.status(role, step="prepare")
    cfg = exp.cfg
    vae.set_seed(cfg["seed"])
    device = exp.data.device
    dtype, scale = resolve_amp_dtype(cfg["precision"], device)
    scaler = torch.amp.GradScaler("cuda", enabled=scale, init_scale=1024.)
    module = exp.model.roles[role]
    is_align = role == "align"
    c = cfg["align" if is_align else "verifier"].copy()
    if is_align:
        rows, targets, tokens, val, batches, meta = alignment_inputs(exp)
        epochs = c["epochs"][exp.branch]
        names = ["loss", "hinge"]
    else:
        impl = pc_groups if exp.pcdes else chebi_groups
        rows, meta = impl.groups(exp.root, False)
        arm = ARMS_V2[int(role == "verifier_neuro")]
        c.update(arm=arm, pair_weight=c["hinge"], seed=cfg["seed"])
        epochs = c["epochs"]
        model = exp.model.verifier(role)
        names = ["loss", "list_loss", "pair_loss", "rank", "gap", "accuracy"]
        size = c["batch_size"] * c["grad_accum"]
        if len(rows) % size:
            raise ValueError("Partial group batch")

        def batches(epoch):
            order = lists.epoch_order(rows, epoch, c)
            return list(vae.batches(order, size))

    steps = len(batches(1))
    opt, sched = optimizer(module, cfg, c, steps*epochs)
    setup = dict(role=role, source=exp.source, data=meta, recipe=cfg, steps=steps)
    best, history, score, step = None, [], -1., 0
    if latest.exists():
        state = read_pt(latest)
        if state["config"] != setup or state["epoch"] != len(state["history"]):
            raise ValueError("Changed restart lineage")
        for key, obj in (("model", module), ("optimizer", opt), ("scheduler", sched), ("scaler", scaler)):
            obj.load_state_dict(state[key])
        best, history, score, step = (state[k] for k in ("best", "history", "best_metric", "global_step"))
        if is_align:
            targets.neighbors = state["neighbors"]
        del state
    for epoch in range(len(history)+1, epochs+1):
        start = time.monotonic()
        # First epoch bootstraps the random projections; re-mine only on
        # training prompts and replay means, never validation labels.
        if is_align and (epoch == 2 or epoch % 5 == 0):
            targets.mine(exp.align, rows)
        vae.set_seed(cfg["seed"]+epoch)
        module.train()
        totals = [0.]*len(names)
        order = batches(epoch)
        digest = digest_json([x for batch in order for x in batch])
        for i, batch in enumerate(order, 1):
            def compute():
                if is_align:
                    return alignment_step(exp.align, batch, targets, tokens, epoch, c, scaler, dtype)
                return verification_step(model, rows, batch, exp.tok, c, scaler, dtype, device)
            values = update(module, opt, scaler, cfg, compute)
            sched.step()
            step += 1
            totals = [a+b for a,b in zip(totals, values, strict=True)]
            if i == 1 or i % 50 == 0 or i == steps:
                live = dict(epoch=epoch, batch=i, steps=steps, global_step=step,
                            **dict(zip(names, [v/i for v in totals])))
                print(role, live, flush=True)
                exp.status(role, **live)
        module.eval()
        live.update(order_sha256=digest, seconds=time.monotonic()-start)
        if is_align:
            live["val"] = align.evaluate(exp.align, exp.data.val[:512], val, batch_size=64)
            metric = live["mean_r1"] = align.selection(live["val"])[0]
        else:
            metric = float(epoch)  # fixed last epoch, never verifier validation selection
        if metric > score:
            score = metric
            best = {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}
        history.append(live)
        print(role, live, flush=True)
        space(exp.root, .5)
        atomic_save(dict(model=module.state_dict(), best=best, optimizer=opt.state_dict(),
                         scaler=scaler.state_dict(), scheduler=sched.state_dict(), epoch=epoch,
                         global_step=step, config=setup, history=history, best_metric=score,
                         neighbors=targets.neighbors if is_align else None), latest)
        write_json(report, dict(setup, history=history, complete=False))
    if tensor_hash(exp.model.anchor) != exp.source["anchor_sha256"]:
        raise ValueError("Frozen weights changed")
    atomic_save(dict(model=best, role=role, anchor_sha256=exp.source["anchor_sha256"]), final)
    loaded = read_pt(final)
    if any(not torch.equal(v, loaded["model"][k]) for k,v in best.items()):
        raise ValueError("Export verification failed")
    write_json(report, dict(setup, history=history, complete=True, sha256=sha(final),
                            bytes=final.stat().st_size, best_metric=score,
                            best_epoch=next(r["epoch"] for r in history if r.get("mean_r1", r["epoch"]) == score)))
    exp.load(role)
    latest.unlink()


def main(args):
    if args.smoke_test:
        from unified_smoke import run
        return run()
    root = Path(os.environ["WORK_ROOT"])
    with chebi.exclusive(root, run_name(args.benchmark)):
        roles = [args.role] if args.role else ROLES
        exp = Experiment(root, args.benchmark, replay="align" in roles)
        for role in roles:
            fit(exp, role, args.auto_resume)
        exp.status("trained", roles=roles)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", choices=ANCHORS, default="chebi20")
    p.add_argument("--role", choices=ROLES)
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    main(p.parse_args())
