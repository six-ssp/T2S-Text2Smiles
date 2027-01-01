"""M9-2 Large. Shared Broad initialization; only the Deep updates are OOF."""
import argparse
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

import prepare_m9_2_enum as enum
from m6_fold_bank import digest_json
from m9_data import CORPUS, VOCAB, read_rows, sha, space
from select_stage1 import encoder
from stage3 import emit, read_pt, vae
from train_align_v5 import AlignmentV5, load_aligner
from train_hybrid_v2 import checkpoint_text, optimization, recover_best
from train_hybrid_v3 import _restore, _rng, memory
from train_hybrid_v4_clean import fold_of
from train_m8_2 import Inputs, Run as M8, exclusive, one_epoch, padded
from t2s.models.dual_space_generator import DualSpaceChemGenerator

SFT = "stage9_2_dualspace_large"
FOLD = "stage9_2_oof_"
RET = ("retention_m7", "retention_m9")
PINS = {
    "checkpoints/stage9_vae_xl/best.pt": "262ef6af65616a2c71b4875c2b4b3071e6ec94c1506d1c40169eaa95383ab7e2",
    "latent_cache/stage9_vae_xl/latent_stats.pt": "a95cdb63028472e57023fdc3240562580fec324783b029a0f903c237057b847a",
    "checkpoints/stage9_align_v5/best.pt": "24b90b5b35f1af0b32e192eb8449f51691c3755705b46a5e6a828377a561d1de",
    "latent_cache/stage9_vae_xl/views.jsonl.gz": "477e9741db73efb45aa513966ecffd780bed3a45fe6bb4217ab54a7d044de708",
}
RULE = ("Rank EMA by val_256 Exact, valid-weighted bit Morgan, earlier epoch. Require both "
        "retention NLLs <= reference + 0.15. Broad reference: epoch 1; Deep reference: "
        "selected Broad. Only epochs with both panels eligible. No fallback.")


def config(smoke=False, fold=None):
    c = vae.load_config(vae.ROOT/"configs/m9_2.yaml")
    if fold:
        if fold not in ("A", "B"):
            raise ValueError(fold)
        del c["phases"]["broad"]
        c["phases"]["deep"].update(epochs=c["oof"]["epochs"], stages=c["oof"]["stages"],
                                   validate=[], retention=[])
    if smoke:
        c.update(batch_size=8, log_every=1, save_every=1, deep_save_every=1,
                 max_mol_len=vae.load_config(vae.ROOT/"configs/smoke_cpu.yaml")["data"]["max_mol_len"])
        for spec in c["phases"].values():
            spec.update(epochs=2 if fold else 1, validate=[] if fold else [1], retention=[] if fold else [1])
        c["oof"].update(beam=3, per_fold=1)
    return c


def rolling(root, save, smoke, reserve=0):
    """Only rolling restart files use the A800's separate persistent system SSD.

    Both copies of a ~6 GiB atomic save cannot coexist with EMA winners on
    the 50 GiB volume. Keep a stable link at the normal WORK_ROOT location.
    """
    if smoke:
        return save/"latest.pt"
    space(root, .25)
    sub = save.relative_to(root/"checkpoints")
    base = Path("/root/t2s_m9_2_rolling")
    actual = base/sub/"latest.pt"
    if base.resolve() != base or actual.resolve() != actual or ".." in sub.parts:
        raise ValueError("Unsafe resume path")
    actual.parent.mkdir(parents=True, exist_ok=True)
    save.mkdir(parents=True, exist_ok=True)
    if base.stat().st_dev == root.stat().st_dev:
        raise OSError("Expected an independent remote SSD for rolling saves")
    link = save/"latest.pt"
    if not link.is_symlink() and not link.exists():
        link.symlink_to(actual)
    if not link.is_symlink() or link.resolve() != actual:
        raise ValueError("Wrong rolling link")
    tmp = actual.with_suffix(".pt.tmp")
    if tmp.is_symlink():
        raise ValueError("Unexpected temporary file")
    free = shutil.disk_usage(base).free + (tmp.stat().st_size if tmp.exists() else 0)
    if reserve and free < reserve + (1 << 30):
        raise OSError("Remote system SSD restart reserve exhausted")
    return actual


def shuffle_clauses(text, rng):
    # The terminal stop belongs to the caption, not to the last clause.
    body = text.removesuffix(".")
    sentences = body.split(". ")
    if len(sentences) < 3 or not all(sentences):
        return text
    tail = sentences[1:]
    rng.shuffle(tail)
    return ". ".join([sentences[0], *tail]) + text[len(body):]


def schedule(c, phase, epoch):
    spec = c["phases"][phase]
    if not 1 <= epoch <= spec["epochs"]:
        raise ValueError("Epoch out of range")
    if phase == "broad":
        return spec["p_aug"], 0., spec["label_smoothing"]
    return next(tuple(row[1:]) for row in reversed(spec["stages"]) if epoch >= row[0])


def generator(teacher, align, data, c):
    """Bind the existing dimension-polymorphic decoder without invalidating M8's code seal."""
    if teacher.max_len != c["max_mol_len"] or data.tok.pad_id != 0:
        raise ValueError("M9 requires the native position table and right padding ID zero")
    net = DualSpaceChemGenerator(teacher, deepcopy(align.text), data.cfg["alignment"]["text_in_dim"],
                                 data.mean, data.std, c["chem_drop_prob"], c["max_mol_len"]).to(data.device)
    if not data.smoke:
        layers = net.text.backbone.encoder.layer
        dims = (len(layers), net.text_proj[1].in_features, *net.bridge.mol_queries.shape,
                net.bridge.out[-1].out_features, len(net.decoder.layers), net.pos_emb.num_embeddings,
                net.decoder.layers[0].self_attn.num_heads, net.decoder.layers[0].linear1.out_features,
                net.token_emb.num_embeddings)
        if (dims != (24, 1024, 1, 64, 640, 32, 8, 384, 8, 2560, 950)
                or not all(p.requires_grad for p in layers.parameters())
                or not torch.equal(net.pos_emb.weight, teacher.pos_emb.weight)):
            raise ValueError(f"Expected unfrozen native Large, got {dims}")
    return net


class Run:
    inputs = M8.inputs
    smiles = M8.smiles
    dataset = M8.dataset

    def __init__(self, root, smoke=False, fold=None):
        self.fold, self.c = fold, config(smoke, fold)
        self.run = SFT if not fold else FOLD+fold
        self.save = root/"checkpoints"/self.run
        self.report = root/"runs"/self.run/"metrics.json"
        vae.set_seed(self.c["seed"])
        if smoke:
            d = Inputs(root, True)
            d.rows.update(retention_m7=d.rows["retention"], retention_m9=d.rows["retention"])
            for rows in d.rows.values():
                for r in rows:
                    r["text"] = r["description"]
            self.align = AlignmentV5(d).eval().requires_grad_(False)
        else:
            os.environ["HF_HUB_OFFLINE"] = "1"
            space(root, .5)
            for path, pin in PINS.items():
                if sha(root/path) != pin:
                    raise ValueError("Upstream mismatch: " + path)
            self.align = load_aligner(root, "cuda")
            d = self.align.data
            d.limit = d.cfg["data"]["max_mol_len"]
            d.vae_path, stats, d.stage2, _ = (root/p for p in PINS)
            d.stats = read_pt(stats)
            if d.stats["stage1_sha256"] != PINS[next(iter(PINS))]:
                raise ValueError("Stale normalization")
            d.mean = d.stats["z_mean"].to(d.device)
            d.std = d.stats["z_std"].clamp_min(1e-3).to(d.device)
            d.tok = vae.MoleculeTokenizer.load(root/CORPUS/VOCAB)
            d.train, info = enum.load(root, d.tok)
            d.deny = set(json.loads((root/enum.CACHE/"blocked.json").read_bytes()))
            d.source = dict(pins=PINS, enum_sha256=sha(root/enum.CACHE/"manifest.json"),
                            overlap=info["overlap"], deep=info["deep"], broad_chebi=info["broad_chebi"],
                            amp=str(d.dtype), tf32=d.tf32)
            d.rows = {}
            for name in ("val_len256", *RET):
                rows = list(read_rows(root, name))
                for r in rows:
                    r.update(description=r["text"], ids=d.tok.encode(r["selfies"], max_len=d.limit))
                    if len(r["ids"]) != r["length"]:
                        raise ValueError("Truncated validation")
                d.rows[name] = rows
            d.val = d.rows["val_len256"]
            d.rows.update(val_256=d.val[:256], val_512=d.val[:512])
        self.data = d
        d.train_keys = {r["inchikey"] for r in d.train}
        if d.deny & d.train_keys:
            raise ValueError("Held identity in Deep")
        d.proj = self.align.project.chem_proj
        self.teacher = encoder(d.tok, d.cfg, d.device, d.vae_path)
        self.net = generator(self.teacher, self.align, d, self.c)
        self.train_ids = [i for i, r in enumerate(d.train) if fold_of(r["inchikey"]) != fold]
        self.source = dict(d.source, selection=RULE, held_out_fold=fold, update_rows=len(self.train_ids),
                           indices_sha256=digest_json(self.train_ids),
                           implementation={p: sha(vae.ROOT/p) for p in (
                               "src/t2s/models/dual_space_generator.py", "src/t2s/models/hybrid_decoder.py",
                               "scripts/train_m8_2.py", "scripts/train_m9_2.py", "scripts/train_align_v5.py",
                               "scripts/train_hybrid_v3.py", "scripts/train_hybrid_v2.py", "configs/m9_2.yaml")})
        if fold:
            report = restore(self, "broad")
            self.source.update(broad_sha256=report["leaders"]["broad"]["sha256"],
                               scope="Deep-only OOF; Broad and upstream models shared")

    @torch.no_grad()
    def validate(self, model, rows):
        if model.training:
            raise ValueError("Expected eval EMA")
        d, tok = self.data, self.data.tok
        ds = self.dataset(rows)
        pred, loss, count = [], 0., 0
        for idx in vae.batches(range(len(rows)), 64):
            args = self.inputs(ds, idx)
            gold = padded([ds["targets"][i] for i in idx], d.device)
            with d.amp():
                logits = model(*args, gold[:, :-1])
                loss += F.cross_entropy(logits.float().flatten(0, 1), gold[:, 1:].reshape(-1),
                                        ignore_index=tok.pad_id, reduction="sum").item()
                seq = model.decode_greedy(*args, tok.bos_id, tok.eos_id)
            count += sum(len(ds["targets"][i])-1 for i in idx)
            pred.extend(self.smiles(s) for s in seq.tolist())
        scores = vae.evaluate_smiles_predictions(pred, ds["refs"], compute_fcd=False)
        return dict(count=len(pred), nll=loss/count, exact=scores["exact_match"],
                    morgan=scores["morgan_fts"]*scores["validity"], validity=scores["validity"])


def restore(h, phase="deep"):
    root = h.data.root
    report = json.loads((root/"runs"/SFT/"metrics.json").read_bytes())
    leader = report["leaders"][phase]
    if (not report["training_complete"] or report["best_sha256"] != report["leaders"]["deep"]["sha256"]
            or report["config"] != config(h.data.smoke)
            or any(report["source"].get(k) != v for k, v in h.data.source.items())
            or report["source"]["implementation"] != h.source["implementation"]
            or not leader["guard_pass"]):
        raise ValueError("Stale or unguarded generator")
    state = read_pt(recover_best(root/"checkpoints"/SFT, phase, leader["sha256"]))
    if (state["extra"]["source"] != report["source"] or state["config"] != report["config"]
            or state["epoch"] != leader["epoch"] or state["extra"]["phase"] != phase):
        raise ValueError("Changed generator provenance")
    h.net.load_state_dict(state["model"])
    return report


class Curriculum:
    def __init__(self, h, need_broad):
        self.h = h
        d = h.data
        self.deep = [d.train[i] for i in h.train_ids]
        self.deep_tokens = h.align.tokenize(self.deep)
        if d.smoke:
            self.broad = d.train + d.rows["external"]
        else:
            from train_vae_m9 import views
            emit(run=h.run, phase="prepare", step="verified_views")
            alt = {k: ids.tolist() for k, ids in views(d.root)}
            if len(alt) != 1048908:
                raise ValueError("View membership changed")
            self.broad = []
            for r in read_rows(d.root, "paired"):
                if not need_broad and r["source"] != "pubchem":
                    continue
                ids = d.tok.encode(r["selfies"], max_len=d.limit)
                key = r["inchikey"]
                if len(ids) != r["length"] or d.tok.unk_id in ids or key in d.deny:
                    raise ValueError("Ineligible Broad row")
                self.broad.append(dict(text=r["text"], source=r["source"], ids=ids,
                                       aug=[alt[key]] if key in alt and alt[key] != ids else [],
                                       inchikey=key))
            del alt
            if need_broad and len(self.broad) != 1075000:
                raise ValueError("Missing Broad pairs")
        self.pool = [i for i, r in enumerate(self.broad) if r["source"] == "pubchem"
                     and r["inchikey"] not in d.train_keys]
        if not d.smoke and len(self.pool) != 574543:
            raise ValueError(f"Replay pool drift: {len(self.pool)}")
        random.Random(h.c["seed"]).shuffle(self.pool)
        self.quota = max(1, round(len(self.deep)*h.c["replay_fraction"]/(1-h.c["replay_fraction"])))
        emit(run=h.run, phase="prepare", step="tokenize", pairs=len(self.broad), replay=self.quota)
        self.tokens = h.align.tokenize(self.broad) if need_broad else None

    def epoch(self, phase, epoch):
        h = self.h
        p, pt, smooth = schedule(h.c, phase, epoch)
        rng = random.Random(h.c["seed"]+(epoch if phase == "deep" else 1000+epoch))
        replay = []
        if phase == "broad":
            rows, tokens = self.broad, self.tokens
        else:
            start = (epoch-1)*self.quota
            replay = [self.pool[i % len(self.pool)] for i in range(start, start+self.quota)]
            ext = [self.broad[i] for i in replay]
            rows = self.deep + ext
            tokens = self.deep_tokens + h.align.tokenize(ext)
        targets, canonical, modes, changed = [], [], [], {}
        for i, row in enumerate(rows):
            views = row["aug"]
            aug = bool(views) and rng.random() < p
            modes.append(int(aug))
            canonical.append(row["ids"])
            targets.append(rng.choice(views) if aug else row["ids"])
            if pt and i < len(self.deep) and rng.random() < pt:
                text = shuffle_clauses(row["text"], rng)
                if text != row["text"]:
                    changed[i] = dict(text=text)
        if changed:
            for i, t in zip(changed, h.align.tokenize(list(changed.values())), strict=True):
                tokens[i] = t
        if any(len(t) > h.data.limit for t in canonical + targets):
            raise ValueError("Missing native anchor or overlength view")
        return dict(tokens=tokens, targets=targets, canonical=canonical, modes=modes), dict(
            p_aug=p, p_text_aug=pt, text_changed=len(changed), augmented=sum(modes), anchor_rows=len(rows),
            label_smoothing=smooth, replay=len(replay),
            replay_sha256=digest_json([self.broad[i]["inchikey"] for i in replay]))


def preflight(h, p):
    d, net = h.data, h.net.train()
    rng = _rng(True)

    def probe(n):
        ids = torch.ones(n, h.align.limit, device=d.device, dtype=torch.long)
        target = ids.new_full((n, d.limit), d.tok.bos_id)
        with d.amp():
            z, valid = net.canonical_targets(h.teacher, target)
            loss = net.compute_loss(ids, ids, target, z, valid)["loss"]
        loss.backward()

    try:
        for micro in (128, 64):
            torch.cuda.reset_peak_memory_stats()
            try:
                probe(micro)
                # Account for Adam's two lazily allocated FP32 moments.
                peak = memory(d)["peak_vram_mb"] + sum(t.numel()*8 for t in net.parameters())/2**20
            except torch.cuda.OutOfMemoryError:
                peak = 81920
            net.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if peak > h.c["checkpoint_threshold_mib"] and not p["checkpointed"]:
                checkpoint_text(net)
                p["checkpointed"] = True
            emit(run=h.run, preflight=micro, projected_mib=peak, checkpointed=p["checkpointed"])
            if peak < 70*1024:
                p.update(micro_batch=micro, preflight_mib=peak)
                return
        raise MemoryError("Neither 128 nor 64 passed preflight")
    finally:
        _restore(rng)


def guarded(ret, baseline, tolerance):
    return all(ret[name]["nll"] <= baseline[name]["nll"]+tolerance for name in RET)


def train(root, smoke=False, auto=False, fold=None, resume=None):
    h = Run(root, smoke, fold)
    c, d, net = h.c, h.data, h.net
    latest = rolling(root, h.save, smoke)
    if auto and latest.exists():
        resume = latest
    if not resume and (latest.exists() or h.report.exists() and not auto):
        raise FileExistsError("Use --auto-resume")
    if auto and h.report.exists() and not fold:
        old = json.loads(h.report.read_bytes())
        if old.get("training_complete"):
            restore(h, "broad")
            return restore(h)
    start = time.monotonic()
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
    reserve = sum(t.numel()*16 for t in net.parameters()) + (64 << 20)
    for phase, spec in c["phases"].items():
        if phase == "broad" and p["phase"] == "deep":
            continue
        if phase != p["phase"]:
            net.load_state_dict(read_pt(recover_best(h.save, "broad", p["leaders"]["broad"]["sha256"]))["model"])
            p.update(phase=phase, epoch=0)
        ema = deepcopy(net).eval().requires_grad_(False)
        if not smoke and not p["global_step"]:
            preflight(h, p)
        if corpus is None and p["epoch"] < spec["epochs"]:
            corpus = Curriculum(h, phase == "broad")
        if p["epoch"] < spec["epochs"]:
            n = len(corpus.broad) if phase == "broad" else len(corpus.deep)+corpus.quota
            p.update(planned_epochs=spec["epochs"], steps_per_epoch=math.ceil(n/c["batch_size"]))
        steps = p["steps_per_epoch"]
        emit(run=h.run, phase=phase, planned_epochs=spec["epochs"], steps_per_epoch=steps,
             resume_step=p["global_step"], amp=str(d.dtype), tf32=d.tf32, micro=p["micro_batch"])
        optim = optimization(h, phase, steps, p, scale=d.scale)
        if state:
            ema.load_state_dict(state["ema"])
            for obj, key in zip(optim, ("optimizer", "scheduler", "scaler"), strict=True):
                obj.load_state_dict(state[key])
            state = None

        def publish(checkpoint):
            p.update(elapsed=time.monotonic()-start)
            part = p["partial"]
            if checkpoint or (part and phase == "deep" and part["batch"] < steps
                              and part["batch"] % c["deep_save_every"] == 0):
                rolling(root, h.save, smoke, reserve)
                p["free_gib"] = shutil.disk_usage(root).free/2**30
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
                val = h.validate(ema, d.rows["val_256"])
                row.update(val_exact_256=val["exact"], val_morgan_256=val["morgan"], val=val)
            if epoch in spec["retention"]:
                ret = row["retention"] = {k: h.validate(ema, d.rows[k]) for k in RET}
                ref = (p["leaders"]["broad"]["retention"] if phase == "deep" else
                       p["history"][0]["retention"] if p["history"] else ret)
                row["guard_pass"] = guarded(ret, ref, c["retention_nll_tolerance"])
                score = [row["val_exact_256"], row["val_morgan_256"]]
                if row["guard_pass"] and (phase not in p["leaders"] or score > p["leaders"][phase]["score"]):
                    if not smoke:
                        space(root, 2)
                    best = h.save/("broad_best.pt" if phase == "broad" else "best.pt")
                    pending = best.with_suffix(".pending.pt")
                    vae.save_checkpoint(pending, ema, epoch=epoch, global_step=p["global_step"], best_metric=score[0],
                                        config=c, extra=dict(source=h.source, phase=phase, score=score))
                    p["leaders"][phase] = dict(epoch=epoch, score=score, sha256=sha(pending),
                                               guard_pass=True, retention=ret)
            p.update(epoch=epoch)
            p["history"].append(row)
            emit(run=h.run, **row)
            publish(True)
            if pending:
                pending.replace(best)
        del optim
    p.pop("rng", None)
    if not fold:
        if "deep" not in p["leaders"]:
            raise ValueError("No Deep EMA passed both retention guards")
        leader = p["leaders"]["deep"]
        recover_best(h.save, "deep", leader["sha256"])
        p.update(best_epoch=leader["epoch"], best_sha256=leader["sha256"])
    p.update(config=c, training_complete=True)
    vae.write_json(h.report, p)
    emit(run=h.run, complete=True, global_step=p["global_step"], leaders=p["leaders"])
    return (h, ema, p) if fold else p


def smoke(root):
    result = train(root, smoke=True)
    assert result["global_step"] == 2 and train(root, smoke=True, auto=True) == result
    assert train(root, smoke=True, resume=root/"checkpoints"/SFT/"latest.pt") == result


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
            smoke(Path(tmp))
    else:
        root = Path(os.environ["WORK_ROOT"])
        with exclusive(root, SFT):
            train(root, auto=args.auto_resume, resume=args.resume)
