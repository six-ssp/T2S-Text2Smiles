"""M8-2: live BiomedBERT, canonical frozen posterior targets, dual-space SFT.

No test/probe/PCDes prompt loader. Fold teachers exclude identities in Deep
only: Broad, VAE and alignment are shared, not out of fold.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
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

from m6_fold_bank import digest_json
from m7_backbone import FULL, snapshot
from m7_common import M7Data, config as upstream
from prepare_m8_2_enum import CACHE, CORPUS, VOCAB, load_enum
from stage3 import emit, read_pt, vae
from train_align import Alignment
from train_hybrid_decoder import Hybrid, buckets
from train_hybrid_v2 import checkpoint_text, optimization, recover_best
from train_hybrid_v3 import _guarded, _restore, _rng, memory, replay_indices
from train_hybrid_v4_clean import fold_of
from t2s.models.dual_space_generator import DualSpaceChemGenerator
from t2s.utils.config import enable_tf32

SFT = "stage8_2_dualspace_aug"
RPO = "stage8_2_rpo"
FOLD = "stage8_2_oof_"
PINS = {
    "checkpoints/stage7_vae_large/best.pt": "45b23956ce6133df542aecf5f02306b17cfedac9978468721c22993be29fd77d",
    "latent_cache/stage7_vae_large/latent_stats.pt": "1ad05fe5d899a324f28ac5b0b19e677b3b42aaf9ee695db1f350e8b7f4e27eac",
    "checkpoints/stage7_align_v4/best.pt": "84cb7df0f9530865e48b376691732b5429aba452a9f63f283c1e4be98d4d4902",
}


def space(root, reserve_gib=3):
    free = shutil.disk_usage(root).free / 2**30
    if free - reserve_gib < 15:
        raise OSError(f"Need 15 GiB plus {reserve_gib} GiB reserve, only {free:.3f} free")
    return free


@contextmanager
def exclusive(root, run):
    import fcntl
    folder = root/"runs"/run
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"train.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def config(smoke=False, fold=None):
    c = vae.load_config(vae.ROOT/"configs/m8_2.yaml")
    if fold:
        if fold not in ("A", "B"):
            raise ValueError("Expected held-out fold A or B")
        del c["phases"]["broad"]
        c["phases"]["deep"].update(epochs=c["oof"]["epochs"], cooldown_epoch=c["oof"]["cooldown_epoch"],
                                   validate=[], retention=[])
    if smoke:
        c.update(max_mol_len=40, batch_size=8, log_every=1, save_every=1)
        for ph in c["phases"].values():
            ph.update(epochs=2 if fold else 1, validate=[] if fold else [1], retention=[] if fold else [1])
        c["phases"]["deep"]["cooldown_epoch"] = 2 if fold else 1
        c["rpo"].update(epochs=1, batch_size=16)
        c["oof"].update(epochs=2, cooldown_epoch=2, beam=3)
    return c


class Inputs(M7Data):
    """M7 encoder interface, with a separate generator length and disk budget."""
    def __init__(self, root, smoke=False):
        if smoke:
            super().__init__(root, True)
            from rdkit import Chem
            from selfies import encoder
            for i, s in enumerate(("CCC", "CCS"), 2):
                self.train[i].update(smiles=s, selfies=encoder(s), description="synthetic "+s,
                                     inchikey=Chem.MolToInchiKey(Chem.MolFromSmiles(s)),
                                     ids=torch.tensor(self.tok.encode(encoder(s))), views=[])
            self.train_keys = {r["inchikey"] for r in self.train}
            self.train_smiles = {r["smiles"] for r in self.train}
            self.union = self.train_smiles | {r["smiles"] for r in self.rows["external"]}
            for rows in self.rows.values():
                for i, r in enumerate(rows):
                    r.update(ids=r["ids"].tolist(), source_idx=i,
                             aug=[self.tok.encode(v) for v in r.get("views", [])])
            self.rows.update(val_256=self.val, val_512=self.val, val_len384=self.val)
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        space(root, 1)
        self.root, self.smoke = root, False
        self.folder = root/"data/chebi20"
        self.cfg = cfg = upstream()
        cfg["alignment"].update(snapshot(root, FULL))
        self.device, self.enabled = torch.device("cuda"), True
        self.dtype, self.scale = vae.resolve_amp_dtype(cfg["project"]["precision"], self.device)
        self.tf32 = enable_tf32(self.device)
        self.limit = cfg["data"]["max_mol_len"]  # the VAE never sees 384 positions
        self.vae_path, stats, self.stage2 = (root/p for p in PINS)
        for path, sha in PINS.items():
            if vae.digest(root/path) != sha:
                raise ValueError("Changed M7 dependency: "+path)
        self.stats = read_pt(stats)
        if self.stats["stage1_sha256"] != PINS["checkpoints/stage7_vae_large/best.pt"]:
            raise ValueError("Wrong canonical normalization")
        self.mean, self.std = (self.stats[k].to(self.device) for k in ("z_mean", "z_std"))
        self.tok = vae.MoleculeTokenizer.load(root/CORPUS/VOCAB)
        self.rows, manifest = load_enum(root)
        self.val_rows = self.val = self.rows["val_len256"]
        self.train = self.rows["train_no_leak"]
        ext = self.rows["external"]
        self.deny = set(json.loads((root/CORPUS/"deny_keys.json").read_bytes()))
        self.train_keys = {r["inchikey"] for r in self.train}
        if (self.train_keys & self.deny or any(r["inchikey"] in self.deny or
                r["inchikey"] in self.train_keys for r in ext) or len(self.deny) != 7423):
            raise ValueError("Protected identities in fit data")
        self.train_smiles = {r["smiles"] for r in vae.read_rows(self.folder/vae.TRAIN)}
        self.union = self.train_smiles | {r["smiles"] for r in ext}
        self.source = dict(upstream=PINS, enum_sha256=vae.digest(root/CACHE/"manifest.json"),
                           vocab_sha256=vae.digest(root/CORPUS/VOCAB), train=len(self.train), external=len(ext),
                           overlap=manifest["overlap"], amp=str(self.dtype), tf32=self.tf32)


def padded(rows, device):
    width = max(map(len, rows))
    return torch.tensor([r + [0]*(width-len(r)) for r in rows], dtype=torch.long, device=device)


class Run:
    smiles = Hybrid.smiles

    def __init__(self, root, smoke=False, fold=None):
        self.c = c = config(smoke, fold)
        self.data = d = Inputs(root, smoke)
        vae.set_seed(c["seed"])
        self.teacher = d.model()
        self.align = Alignment(d)
        if not smoke:
            self.align.load_state_dict(read_pt(d.stage2)["model"])
        self.align.eval().requires_grad_(False)
        d.proj = self.align.project.chem_proj
        self.net = DualSpaceChemGenerator(self.teacher, deepcopy(self.align.text),
                         d.cfg["alignment"]["text_in_dim"], d.mean, d.std,
                         c["chem_drop_prob"], c["max_mol_len"]).to(d.device)
        if d.tok.pad_id != 0 or not smoke and (len(self.net.text.backbone.encoder.layer) != 12 or
                not all(p.requires_grad for p in self.net.text.backbone.encoder.parameters()) or
                self.net.bridge.mol_queries.shape != (1, 48, 512)):
            raise ValueError("Unexpected text or molecular architecture")
        self.fold = fold
        self.train_ids = [i for i, r in enumerate(d.train) if fold_of(r["inchikey"]) != fold]
        self.pool = [i for i, r in enumerate(d.rows["external"]) if smoke or r["origin"] == c["replay_origin"]]
        if not smoke and len(self.pool) != 82764:
            raise ValueError("Unexpected PubChemSTM pool")
        self.run = SFT if not fold else FOLD+fold
        self.save = root/"checkpoints"/self.run
        self.report = root/"runs"/self.run/"metrics.json"
        self.source = dict(d.source, held_out_fold=fold, update_rows=len(self.train_ids),
                           indices_sha256=digest_json(self.train_ids), replay_pool_sha256=digest_json(self.pool),
                           implementation={p: vae.digest(vae.ROOT/p) for p in (
                               "src/t2s/models/dual_space_generator.py", "src/t2s/models/hybrid_decoder.py",
                               "scripts/train_m8_2.py", "configs/m8_2.yaml")})
        if fold:
            report = restore(self, SFT, "broad")
            self.source.update(sft_sha256=report["best_sha256"], broad_sha256=report["leaders"]["broad"]["sha256"],
                               scope="Deep only; Broad saw all training identities")

    def dataset(self, rows):
        tokens = [t for chunk in vae.batches(rows, 4096) for t in self.align.tokenize(chunk)]
        return dict(tokens=tokens, targets=[r["ids"] for r in rows], refs=[r["smiles"] for r in rows])

    def inputs(self, ds, idx, drop=False):
        return self.align.inputs(ds["tokens"], idx)

    @torch.no_grad()
    def validate(self, model, rows):
        if model.training:
            raise ValueError("EMA validation requires eval mode")
        ds = self.dataset(rows[:256])
        tok = self.data.tok
        pred, nll, count = [], 0., 0
        for idx in vae.batches(range(len(ds["refs"])), 64):
            args = self.inputs(ds, idx)
            gold = padded([ds["targets"][i] for i in idx], self.data.device)
            with self.data.amp():
                logits = model(*args, gold[:, :-1])
                nll += F.cross_entropy(logits.float().flatten(0, 1), gold[:, 1:].reshape(-1),
                                       ignore_index=tok.pad_id, reduction="sum").item()
                seq = model.decode_greedy(*args, tok.bos_id, tok.eos_id)
            count += sum(len(ds["targets"][i])-1 for i in idx)
            pred.extend(self.smiles(s) for s in seq.tolist())
        scores = vae.evaluate_smiles_predictions(pred, ds["refs"], compute_fcd=False)
        return dict(count=len(pred), val_nll_256=nll/count, val_exact_256=scores["exact_match"],
                    val_morgan_256=scores["morgan_fts"]*scores["validity"], val_valid_256=scores["validity"])


def restore(h, run, phase):
    root = h.data.root
    report = json.loads((root/"runs"/run/"metrics.json").read_bytes())
    leader = report["leaders"][phase]
    if (not report["training_complete"] or report["best_sha256"] != report["leaders"]["deep"]["sha256"]
            or report["config"] != config(h.data.smoke) or
            any(report["source"].get(k) != v for k, v in h.data.source.items()) or
            report["source"]["implementation"] != h.source["implementation"]):
        raise ValueError("Stale or incomplete generator")
    state = read_pt(recover_best(root/"checkpoints"/run, phase, leader["sha256"]))
    if (state["extra"]["source"] != report["source"] or state["config"] != report["config"]
            or state["epoch"] != leader["epoch"] or state["extra"]["phase"] != phase):
        raise ValueError("Changed generator provenance")
    h.net.load_state_dict(state["model"])
    return report


def load_best(root, run=SFT, smoke=False):
    if run not in (SFT, RPO):
        raise ValueError(run)
    h = Run(root, smoke)
    report = restore(h, run, "deep")
    h.net.eval().requires_grad_(False)
    h.source = report["source"]
    h.run, h.save, h.report = run, root/"checkpoints"/run, root/"runs"/run/"metrics.json"
    return h, report


def replay(h, n, epoch):
    fraction = h.c["replay_fraction"]
    quota = max(1, round(n*fraction/(1-fraction)))
    return [h.pool[i] for i in replay_indices(len(h.pool), epoch, quota, h.c["seed"])]


def schedule(c, phase, epoch):
    spec = c["phases"][phase]
    cooldown = epoch >= spec.get("cooldown_epoch", math.inf)
    return (spec["cooldown_aug"], 0.) if cooldown else (spec["p_aug"], c["label_smoothing"])


class Curriculum:
    def __init__(self, h):
        self.h = h
        d = h.data
        self.train = [d.train[i] for i in h.train_ids]
        self.external = d.rows["external"]
        self.rows = self.train + self.external
        self.tokens = h.dataset(self.rows)["tokens"]
        # Uniform per-identity phase offsets. A fraction p of the unit
        # interval crosses an integer at each visit. Crossing number selects
        # the next distinct spelling, independently of batching and resume.
        rng = random.Random(h.c["seed"])
        self.offset = [rng.random() for _ in self.rows]
        self.rank = {}
        if "deep" in h.c["phases"]:
            order = list(h.pool)
            random.Random(h.c["seed"]).shuffle(order)
            self.rank = {v: i for i, v in enumerate(order)}

    def epoch(self, phase, epoch):
        h, n = self.h, len(self.train)
        ids = list(range(n))
        p, smoothing = schedule(h.c, phase, epoch)
        previous = sum(schedule(h.c, phase, i)[0] for i in range(1, epoch))
        ext = list(range(len(self.external))) if phase == "broad" else replay(h, n, epoch)
        ids.extend(n+i for i in ext)
        canonical, targets, modes, tokens = [], [], [], []
        for i in ids:
            row = self.rows[i]
            offset = self.offset[i] + previous
            if i >= n and phase == "deep":
                # One cyclic external permutation, possibly wrapping in cooldown.
                pos = self.rank[i-n]
                offset = self.offset[i]
                while pos < (epoch-1)*len(ext):
                    offset += schedule(h.c, phase, pos//len(ext)+1)[0]
                    pos += len(h.pool)
            turn = math.floor(offset)
            aug = row["aug"]
            random_view = bool(aug) and math.floor(offset+p) > turn
            modes.append(int(random_view))
            tokens.append(self.tokens[i])
            canonical.append(row["ids"])
            targets.append(aug[turn % len(aug)] if random_view else row["ids"])
        return dict(tokens=tokens, targets=targets, canonical=canonical, modes=modes), dict(
            p_aug=p, augmented=sum(modes), anchor_rows=sum(len(t) <= h.data.limit for t in canonical),
            label_smoothing=smoothing, external_count=len(ext), external_sha256=digest_json(ext))


def update(net, ema, optim, clip, decay):
    opt, scheduler, scaler = optim
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
    scaler.step(opt)
    scaler.update()
    scheduler.step()
    torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in net.parameters()], 1-decay)


def one_epoch(h, ds, phase, epoch, info, optim, ema, p, publish):
    d, c, net = h.data, h.c, h.net.train()
    seed = c["seed"] + epoch + (1000 if phase == "deep" else 0)
    vae.set_seed(seed)
    batches = buckets(ds, c["batch_size"], seed)
    if d.enabled:
        torch.cuda.reset_peak_memory_stats()
    order = digest_json(batches)
    names = ("loss", "loss_ce", "loss_anchor", "bridge_cos")
    if not p["partial"]:
        p["partial"] = dict(batch=0, sums=[0.]*len(names), seconds=0., order=order, samples=0)
    else:
        if p["partial"]["order"] != order:
            raise ValueError("Changed epoch permutation")
        _restore(p.pop("rng"))
    part = p["partial"]
    sums = torch.tensor(part["sums"], device=d.device)
    tick = time.monotonic()-part["seconds"]
    for i in range(part["batch"], len(batches)):
        group = batches[i]
        count = sum(len(ds["targets"][j])-1 for j in group)
        anchored = sum(len(ds["canonical"][j]) <= d.limit for j in group)

        def backward(micro):
            stats = torch.zeros(len(names), device=d.device)
            for idx in vae.batches(group, micro):
                gold = [ds["canonical"][j] for j in idx]
                targets = [ds["targets"][j] for j in idx]
                modes = torch.tensor([ds["modes"][j] for j in idx], device=d.device)
                with d.amp():
                    z, valid = net.canonical_targets(h.teacher, padded(gold, d.device))
                    result = net.compute_loss(*h.inputs(ds, idx), padded(targets, d.device), z, valid, modes,
                                              info["label_smoothing"], c["lambda_anchor"])
                    ce = result["loss_ce"]*(sum(len(t)-1 for t in targets)/count)
                    weight = sum(len(t) <= d.limit for t in gold)/max(1, anchored)
                    anchor = result["loss_anchor"]*weight
                    loss = ce + c["lambda_anchor"]*anchor
                optim[2].scale(loss).backward()
                stats += torch.stack((loss, ce, anchor, result["bridge_cos"]*weight)).detach()
            return stats

        sums += _guarded(h, p, backward)
        update(net, ema, optim, c["grad_clip"], c["ema_decay"])
        p["global_step"] += 1
        part.update(batch=i+1, samples=part["samples"]+len(group))
        if part["batch"] % c["log_every"] == 0 or part["batch"] == len(batches):
            part.update(sums=sums.tolist(), seconds=time.monotonic()-tick)
            p["live"] = dict(phase=phase, epoch=epoch, batch=i+1, steps=len(batches),
                             global_step=p["global_step"], seconds=part["seconds"],
                             **dict(zip(names, [x/(i+1) for x in part["sums"]])))
            emit(run=h.run, **p["live"])
            publish(phase == "broad" and (i+1) % c["save_every"] == 0 and i+1 < len(batches))
    if part["samples"] != len(ds["tokens"]) or not torch.isfinite(sums).all():
        raise RuntimeError("Incomplete or nonfinite epoch")
    net.zero_grad(set_to_none=True)
    p["partial"] = None
    return dict(p["live"], **info, samples=part["samples"], planned_epochs=p["planned_epochs"],
                lr_text=optim[0].param_groups[0]["lr"], lr_dec=optim[0].param_groups[1]["lr"],
                micro_batch=p["micro_batch"], **memory(d))


def train(root, smoke=False, auto=False, fold=None, resume=None):
    h = Run(root, smoke, fold)
    c, d, net = h.c, h.data, h.net
    latest = h.save/"latest.pt"
    start = time.monotonic()
    if auto and latest.exists():
        resume = latest
    if not auto and not resume and (latest.exists() or h.report.exists()):
        raise FileExistsError("Use --auto-resume")
    p = dict(source=h.source, phase=next(iter(c["phases"])), epoch=0, history=[], global_step=0,
             leaders={}, partial=None, micro_batch=c["batch_size"], checkpointed=False)
    state = None
    if resume:
        state = torch.load(resume, weights_only=True, map_location="cpu", mmap=not smoke)
        p = state["extra"]
        plan = [(ph, i) for ph, spec in c["phases"].items() for i in range(1, spec["epochs"]+1)]
        if (p["source"] != h.source or state["config"] != c or p["epoch"] != state["epoch"]
                or p["global_step"] != state["global_step"] or p["phase"] not in c["phases"]
                or [(x["phase"], x["epoch"]) for x in p["history"]] != plan[:len(p["history"])]):
            raise ValueError("Mismatched resume state")
        for phase, leader in p["leaders"].items():
            recover_best(h.save, phase, leader["sha256"])
        net.load_state_dict(state["model"])
        if p["checkpointed"]:
            checkpoint_text(net)
        start -= p["elapsed"]
    corpus = None
    for phase, spec in c["phases"].items():
        if phase == "broad" and p["phase"] == "deep":
            continue
        if phase != p["phase"]:
            net.load_state_dict(read_pt(recover_best(h.save, "broad", p["leaders"]["broad"]["sha256"]))["model"])
            p.update(phase=phase, epoch=0)
        n = len(h.train_ids)
        n += len(d.rows["external"]) if phase == "broad" else len(replay(h, n, 1))
        steps = math.ceil(n/c["batch_size"])
        p.update(planned_epochs=spec["epochs"], steps_per_epoch=steps)
        emit(run=h.run, phase=phase, planned_epochs=spec["epochs"], steps_per_epoch=steps, samples=n,
             resume_step=p["global_step"], amp=str(d.dtype), tf32=d.tf32, free_gib=None if smoke else space(root))
        ema = deepcopy(net).eval().requires_grad_(False)
        optim = optimization(h, phase, steps, p, scale=d.scale)
        if state:
            ema.load_state_dict(state["ema"])
            for obj, key in zip(optim, ("optimizer", "scheduler", "scaler"), strict=True):
                obj.load_state_dict(state[key])
            state = None
        if p["epoch"] < spec["epochs"] and corpus is None:
            corpus = Curriculum(h)

        def publish(checkpoint):
            p.update(elapsed=time.monotonic()-start)
            if checkpoint:
                if not smoke:
                    p["free_gib"] = space(root)
                score = p["leaders"].get(phase, {}).get("score", [None])[0]
                vae.save_checkpoint(latest, net, *optim, ema, p["epoch"], p["global_step"], score, c,
                                    dict(p, rng=_rng(d.enabled)))
            summary = dict(p, config=c, training_complete=False)
            summary.pop("rng", None)
            vae.write_json(h.report, summary)

        while p["epoch"] < spec["epochs"]:
            epoch = p["epoch"]+1
            ds, info = corpus.epoch(phase, epoch)
            row = one_epoch(h, ds, phase, epoch, info, optim, ema, p, publish)
            pending = None
            if epoch in spec["validate"]:
                row.update(h.validate(ema, d.rows["val_256"]))
                score = [row["val_exact_256"], row["val_morgan_256"]]
                if phase not in p["leaders"] or score > p["leaders"][phase]["score"]:
                    if not smoke:
                        space(root, 4)
                    best = h.save/("broad_best.pt" if phase == "broad" else "best.pt")
                    pending = best.with_suffix(".pending.pt")
                    vae.save_checkpoint(pending, ema, epoch=epoch, global_step=p["global_step"], best_metric=score[0],
                                        config=c, extra=dict(source=h.source, phase=phase, score=score))
                    p["leaders"][phase] = dict(epoch=epoch, score=score, sha256=vae.digest(pending))
            if epoch in spec["retention"]:
                row["retention"] = h.validate(ema, d.rows["retention"])
            p.update(epoch=epoch)
            p["history"].append(row)
            emit(run=h.run, **row)
            publish(True)
            if pending:
                pending.replace(best)
        del optim
    p.pop("rng", None)
    if not fold:
        leader = p["leaders"]["deep"]
        path = recover_best(h.save, "deep", leader["sha256"])
        selected = next(r for r in p["history"] if r["phase"] == "deep" and r["epoch"] == leader["epoch"])
        if "retention" in selected:
            leader["retention"] = selected["retention"]
        else:
            net.load_state_dict(read_pt(path)["model"])
            leader["retention"] = h.validate(net.eval(), d.rows["retention"])
        # The final (not selected) EMA stays in the resumable latest.pt.
        p.update(best_epoch=leader["epoch"], best_sha256=leader["sha256"], final_ema="latest.pt:ema")
    p.update(config=c, training_complete=True)
    if auto and h.report.exists():
        old = json.loads(h.report.read_bytes())
        if old.get("training_complete"):
            if any(p.get(k) != old.get(k) for k in ("source", "config", "history", "best_sha256", "global_step")):
                raise ValueError("Changed completed SFT")
            return (h, ema, old) if fold else old
    vae.write_json(h.report, p)
    emit(run=h.run, complete=True, global_step=p["global_step"], leaders=p["leaders"])
    return (h, ema, p) if fold else p


def smoke(root):
    result = train(root, smoke=True)
    assert result["global_step"] == 2 and train(root, smoke=True, auto=True) == result
    assert load_best(root, smoke=True)[1] == result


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
        with exclusive(root, SFT):
            train(root, auto=args.auto_resume, resume=args.resume)
