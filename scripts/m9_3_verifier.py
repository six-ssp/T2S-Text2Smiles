"""PCDes 2-fold Broad descendants and matched, training-only listwise verifiers."""
import argparse
from collections import Counter
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch

import m7_groups as lists
import m9_2_verifier as parent
import prepare_m9_3_pcdes as pc
import train_m9_3 as sft
import train_verifier as recipe
from m6_fold_bank import _check, digest_json, generate_bank
from m9_backbone import large
from m9_data import read_rows, sha, space
from prepare_m9_3_pcdes import read
from stage2_data import atomic_save, read_pt, vae
from stage3 import emit
from train_hybrid_v3 import _rng
from train_m8_2 import exclusive
from t2s.models.verifier import encode_prompt, token_hash
from t2s.utils.config import enable_tf32
from t2s.utils.symbolic import V2, V2_SCHEMA_HASH

RUN = "stage9_3_verifier_pcdes"
SMILES, NEURO = ARMS = ("smiles_only_pcdes", "neuro_symbolic_pcdes")
SOURCES = ("deep_oof", "typed_pcdes")


def paths(root, fold):
    if fold not in ("A", "B"):
        raise ValueError("Bad fold")
    return root/"runs"/(sft.FOLD+fold), root/pc.CACHE/("groups_"+fold+".jsonl")


def check_fold(root, fold):
    folder, groups_path = paths(root, fold)
    seal = folder/"seal.json"
    report = read(seal)
    n = report["anchors"]
    if (sha(seal) != seal.with_suffix(".sha256").read_text().strip() or not 0 < n <= 3072
            or report["fold"] != fold or report["counts"] != dict.fromkeys(SOURCES, n)
            or any(report["overlap"].values()) or report["schema"] != V2_SCHEMA_HASH
            or report["bank_sha256"] != sha(folder/"bank.pt") or report["groups_sha256"] != sha(groups_path)
            or report["metrics_sha256"] != sha(folder/"metrics.json")
            or report["builder"] != sha(Path(__file__)) or report["assembler"] != sha(Path(lists.base.__file__))
            or report["enum"] != sha(root/pc.CACHE/"manifest.json")):
        raise ValueError("PCDes group or bank seal drift")
    teacher = read(folder/"metrics.json")
    if (teacher["source"]["broad_sha256"] != pc.BROAD_SHA or not teacher["training_complete"]
            or teacher["epoch"] != 22 or teacher["source"]["held_out_fold"] != fold
            or teacher["source"]["enum_sha256"] != report["enum"]
            or teacher["source"]["implementation"] != sha(Path(sft.__file__))):
        raise ValueError("Wrong OOF lineage")
    bank = read_pt(folder/"bank.pt")
    _check(bank, n, 16, .6)
    if (bank["identity"] != report["identity"] or len(set(bank["indices"])) != n
            or bank["identity"]["indices"] != digest_json(bank["indices"])
            or bank["identity"]["teacher"] != report["restart_sha256"]):
        raise ValueError("Wrong held half")
    return report


def eligible(rows, tok, fold, workers):
    unique = lists.base.unique_anchors({"pcdes": rows}, rows)["pcdes"]
    prompts = {r["index"]: encode_prompt(tok, r["text"]) for r in unique}
    counts = Counter(map(tuple, prompts.values()))
    keys = {r["index"]: i for i, r in enumerate(rows)}
    ranked = [(keys[r["index"]], prompts[r["index"]]) for r in unique
              if counts[tuple(prompts[r["index"]])] == 1 and sft.fold_of(r["inchikey"]) == fold]
    jobs = [(rows[i]["smiles"], rows[i]["inchikey"], len(prompt)) for i, prompt in ranked]
    return [item for item, ok in zip(ranked, lists.base.parallel(lists._fits, jobs, workers), strict=True) if ok]


def assemble(jobs, workers, neighbors, denied, paired):
    return lists.base.parallel(lists.base._one, jobs, workers, neighbors, denied, paired,
                               lists.tokens, "deep_oof", 4, 382)


def build(root, fold, workers):
    folder, dest = paths(root, fold)
    space(root, .8)
    h, ema, p = sft.train(root, fold=fold, auto=True)
    d, tok = h.data, h.align.tokenizer
    tok.t2s_text_length = 384
    ranked = eligible(d.train, tok, fold, workers)
    features = [(r["smiles"], r["inchikey"]) for r in d.train]
    neighbors = lists.base.Neighbors(lists.base.parallel(lists.base._features, features, workers),
                                     exhaustive=True)
    paired = {r["inchikey"] for r in read_rows(root, "paired")} | d.train_keys
    # Choose anchors by typed eligibility BEFORE generating any beams. Use each
    # anchor twice: a mined list and a separate no-beam, typed-edit list.
    candidates = []
    for i, prompt in ranked:
        r = d.train[i]
        item = {k: r[k] for k in ("description", "smiles", "inchikey")}
        candidates.append((dict(item, source=SOURCES[1], cid="pcdes:"+str(r["index"])), prompt, None))
    selected, typed, chosen = [], [], []
    for (i, _), job, result in zip(ranked, candidates, assemble(candidates, workers, neighbors, d.deny, paired),
                                    strict=True):
        group = result[0]
        if group and any(f in lists.base.edits.FAMILIES for f in group["audit"]["families"]):
            selected.append(job)
            typed.append(result)
            chosen.append(i)
        if len(chosen) == h.c["oof"]["per_fold"]:
            break
    n = len(chosen)
    anchors = [d.train[i] for i in chosen]
    seen = {d.train[i]["inchikey"] for i in h.train_ids}
    if (not n or seen & {r["inchikey"] for r in anchors} or seen & d.deny
            or p["source"]["indices_sha256"] != digest_json(h.train_ids)):
        raise ValueError("OOF overlap")
    emit(run=RUN, fold=fold, anchors=n, eligible=len(ranked))
    identity = dict(fold=fold, width=16, alpha=.6, teacher=sha(h.save/"latest.pt"), indices=digest_json(chosen))
    with get_context("forkserver").Pool(workers) as pool:
        bank = generate_bank(h, ema.eval(), dict(tokens=h.align.tokenize(anchors)), n,
                             beam=16, progress=folder/"beam.progress.json",
                             identity=identity, workers=pool, slots=1024)
    bank.update(identity=identity, indices=chosen)
    atomic_save(bank, folder/"bank.pt")
    _check(read_pt(folder/"bank.pt"), n, 16, .6)
    jobs = [(row, prompt, b) for (row, prompt, _), b in zip(selected, bank["groups"], strict=True)]
    results = assemble(jobs, workers, neighbors, d.deny, paired)
    audits = {}
    with dest.with_suffix(".tmp").open("wb") as stream:
        for name, records, generated in zip(SOURCES, (jobs, selected), (results, typed)):
            tmp = dest.with_suffix("."+name+".tmp")
            audit = lists._write(tmp, records, generated, d.deny, paired, {name:n})
            audit["retention_proof"] = "M9-1 held union plus PCDes validation"
            audits[name] = audit
            with tmp.open("rb") as source:
                shutil.copyfileobj(source, stream)
            tmp.unlink()
    dest.with_suffix(".tmp").replace(dest)
    seal = folder/"seal.json"
    vae.write_json(seal, dict(fold=fold, anchors=n, eligible=len(ranked), groups=2*n, counts=dict.fromkeys(SOURCES,n),
                   audits=audits, overlap=dict(held=0, deep_updates=0), identity=identity, schema=V2_SCHEMA_HASH,
                   builder=sha(Path(__file__)), assembler=sha(Path(lists.base.__file__)),
                   enum=d.source["enum_sha256"], metrics_sha256=sha(folder/"metrics.json"),
                   restart_sha256=identity["teacher"], bank_sha256=sha(folder/"bank.pt"), groups_sha256=sha(dest)))
    seal.with_suffix(".sha256").write_text(sha(seal)+"\n")


def mine(root, fold, workers):
    folder, _ = paths(root, fold)
    if not (folder/"seal.sha256").exists():
        build(root, fold, workers)
    report = check_fold(root, fold)
    save = root/"checkpoints"/(sft.FOLD+fold)
    latest = save/"latest.pt"
    if latest.exists() or latest.is_symlink():
        actual = sft.rolling(root, save, False)
        if actual.exists():
            if sha(actual) != report["restart_sha256"]:
                raise ValueError("Will not prune changed OOF restart")
            actual.unlink()
        latest.unlink()
    emit(run=RUN, fold=fold, verified=True, groups=report["counts"], rolling_pruned=not latest.exists())


def groups(root, smoke):
    if smoke:
        return parent.v2._synthetic(), dict(smoke=True, schema=V2_SCHEMA_HASH)
    train, _, _, deny, _ = pc.load(root, False)
    rows, seals = [], {}
    for fold in "AB":
        report = check_fold(root, fold)
        folder, path = paths(root, fold)
        seals[fold] = sha(folder/"seal.json")
        teacher = read(folder/"metrics.json")["source"]
        seen = [i for i, r in enumerate(train) if sft.fold_of(r["inchikey"]) != fold]
        if teacher["indices_sha256"] != digest_json(seen):
            raise ValueError("Deep complement changed")
        idx = read_pt(folder/"bank.pt")["indices"]
        expected = [train[i]["inchikey"] for i in idx]
        found = {name: [] for name in SOURCES}
        for r in vae.read_rows(path):
            keys = r["audit"]["keys"]
            if (len(keys) != 8 or len(set(keys)) != 8 or deny.intersection(keys)
                    or sft.fold_of(keys[0]) != fold or r["positive"] != 0 or not 0 < len(r["prompt_ids"]) <= 382
                    or len(r["smiles_ids"]) != 8 or len(r["symbol_ids"]) != 8 or recipe.joint_length(r) > 512):
                raise ValueError("Incomplete, leaking or oversized PCDes group")
            found[r["source"]].append((keys[0], r["prompt_ids"]))
            rows.append({k:r[k] for k in ("positive", "prompt_ids", "smiles_ids", "symbol_ids", "source")})
        if (found[SOURCES[0]] != found[SOURCES[1]] or report["groups"] != 2*len(idx)
                or [key for key, _ in found[SOURCES[0]]] != expected):
            raise ValueError("Unpaired training bank")
    return rows, dict(seals=seals, groups=len(rows), pairs=len(rows)*8, schema=V2_SCHEMA_HASH,
                      overlap=0, backbone=large(root))


def config(arm, smoke=False):
    c = parent.config(parent.ARMS[ARMS.index(arm)], smoke)
    c.update(export_arm=arm, max_text_len=384)
    return c


def build_model(root, c, smoke):
    tok, model = parent.build(root, c, smoke)
    tok.t2s_text_length = c["max_text_len"]
    return tok, model


def export(save, model, p, c, source, smoke):
    # Keep the data SSD above 14 GiB without deleting any previous experiment.
    best = save/"best.pt"
    actual = best if smoke else Path("/root/t2s_m93_winners")/RUN/c["export_arm"]/"best.pt"
    if not smoke:
        if (actual.resolve() != actual or actual.with_suffix(".pt.tmp").is_symlink()
                or shutil.disk_usage("/").free < 3*2**30):
            raise OSError("Unsafe or insufficient A800 system SSD")
        actual.parent.mkdir(parents=True, exist_ok=True)
    vae.save_checkpoint(actual, model, epoch=p["epoch"], global_step=p["global_step"],
                        config=c, extra=dict(source=source))
    if actual != best:
        if not best.exists() and not best.is_symlink():
            best.symlink_to(actual)
        if best.resolve() != actual:
            raise ValueError("Wrong verifier export link")


def fit(root, arm, smoke=False, auto=False, resume=None, stop=None):
    c = config(arm, smoke)
    save = root/"checkpoints"/RUN/arm
    report = root/"runs"/RUN/arm/"metrics.json"
    best = save/"best.pt"
    latest = sft.rolling(root, save, smoke)
    rows, source = groups(root, smoke)
    vae.set_seed(c["seed"])
    device = torch.device("cpu" if smoke else "cuda")
    dtype, scale = vae.resolve_amp_dtype(c["precision"], device)
    tok, model = build_model(root, c, smoke)
    source.update(initial=recipe._model_hash(model), tokens=token_hash(V2), tf32=enable_tf32(device),
                  recipe=sha(Path(recipe.__file__)), implementation=sha(Path(__file__)))
    if auto and report.exists():
        old = read(report)
        if old["training_complete"]:
            if old["config"] != c or old["source"] != source or sha(best) != old["best_sha256"]:
                raise ValueError("Changed verifier")
            return old
    if auto and latest.exists():
        resume = latest
    if not resume and (latest.exists() or best.exists()):
        raise FileExistsError("Use --auto-resume")
    batch = c["batch_size"]*c["grad_accum"]
    steps = (len(rows)+batch-1)//batch
    if c["gradient_checkpointing"]:
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device).train()
    opt, scheduler = recipe.optimizer_for(model, c, steps*c["epochs"], not smoke)
    scaler = torch.amp.GradScaler("cuda", enabled=scale)
    p = dict(source=source, epoch=0, global_step=0, cursor=0, partial=None, history=[],
             steps_per_epoch=steps, planned_epochs=c["epochs"], elapsed=0., micro_batch=c["batch_size"], amp_retries=0)
    if resume:
        p = recipe._resume(resume, model, opt, scheduler, scaler, c, source, steps, smoke)
    start = time.monotonic()-p["elapsed"]

    def publish(checkpoint):
        p["elapsed"] = time.monotonic()-start
        if checkpoint:
            sft.rolling(root, save, smoke, 4 << 30)
            vae.save_checkpoint(latest, model, opt, scheduler, scaler, epoch=p["epoch"],
                                global_step=p["global_step"], config=c, extra=dict(p, rng=_rng(not smoke)))
        vae.write_json(report, dict(p, training_complete=False, config=c))

    while p["epoch"] < c["epochs"]:
        epoch = p["epoch"]+1
        order = recipe.epoch_order(rows, epoch, c)
        digest = digest_json(order)
        if not p["partial"]:
            p["partial"] = dict(order_sha256=digest, sums=[0.]*5)
        part = p["partial"]
        if part["order_sha256"] != digest:
            raise ValueError("Changed PCDes order")
        for i in range(p["cursor"], steps):
            stats, _ = recipe._update(rows, order[i*batch:(i+1)*batch], tok, model,
                                      opt, scaler, dtype, device, c, p)
            scheduler.step()
            for j, column in enumerate(zip(*stats, strict=True)):
                part["sums"][j] += sum(column)
            p["global_step"] += 1
            p["cursor"] = i+1
            if (i+1) % 25 == 0 or i+1 == steps:
                names = ("loss", "list_loss", "pair_loss", "rank", "gap")
                p["live"] = dict(epoch=epoch, batch=i+1, steps=steps, global_step=p["global_step"],
                                 **dict(zip(names, [s/min(len(rows), (i+1)*batch) for s in part["sums"]])))
                emit(run=RUN, arm=arm, **p["live"])
                if i+1 < steps:
                    publish((i+1) % 400 == 0)
            if stop == p["global_step"] and i+1 < steps:
                publish(True)
                return p
        p["history"].append(dict(p["live"], order_sha256=digest))
        p.update(epoch=epoch, partial=None, cursor=0)
        publish(True)
    export(save, model, p, c, source, smoke)
    result = dict(p, config=c, training_complete=True, best_sha256=sha(best))
    vae.write_json(report, result)
    return result


def load_models(root, smoke):
    reports = {arm: read(root/"runs"/RUN/arm/"metrics.json") for arm in ARMS}
    a, b = reports.values()
    if a["source"] != b["source"] or any(not r["training_complete"] for r in reports.values()) or (
            [r["order_sha256"] for r in a["history"]] != [r["order_sha256"] for r in b["history"]]):
        raise ValueError("Unmatched verifier arms")
    if not smoke:
        for fold in "AB":
            check_fold(root, fold)
            if a["source"]["seals"][fold] != sha(paths(root, fold)[0]/"seal.json"):
                raise ValueError("Changed verifier groups")
    models = {}
    for arm, report in reports.items():
        path = root/"checkpoints"/RUN/arm/"best.pt"
        c = config(arm, smoke)
        if (report["best_sha256"] != sha(path) or report["config"] != c or report["epoch"] != c["epochs"]
                or report["source"]["implementation"] != sha(Path(__file__))):
            raise ValueError("Wrong PCDes checkpoint")
        state = read_pt(path)
        if state["config"] != c or state["extra"]["source"] != report["source"]:
            raise ValueError("Wrong PCDes provenance")
        tok, model = build_model(root, c, smoke)
        model.load_state_dict(state["model"])
        models[c["arm"]] = model.eval().requires_grad_(False).to("cpu" if smoke else "cuda")
    return tok, models, reports


def smoke_test(root):
    for arm in ARMS:
        assert fit(root, arm, True, stop=1)["global_step"] == 1
        assert fit(root, arm, True, auto=True)["global_step"] == 2
    load_models(root, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--mine", choices=("A", "B"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--workers", type=int, default=20)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--auto-resume", action="store_true")
    group.add_argument("--resume", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke_test(Path(tmp))
    else:
        root = Path(os.environ["WORK_ROOT"])
        with exclusive(root, RUN):
            if args.mine:
                with exclusive(root, sft.FOLD+args.mine):
                    mine(root, args.mine, args.workers)
            elif args.arm:
                fit(root, args.arm, auto=args.auto_resume, resume=args.resume)
            else:
                load_models(root, False)
