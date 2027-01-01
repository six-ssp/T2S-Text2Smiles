"""Same-generation Deep OOF banks, typed groups and matched Large v3 cross-encoders."""
import argparse
from collections import Counter
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
import time

import torch

import m7_groups as lists
import train_m9_2 as sft
import train_verifier as recipe
import train_verifier_v2 as v2
from m6_fold_bank import _check, digest_json, generate_bank
from m9_backbone import LARGE, large
from m9_data import CORPUS, VOCAB, read_rows, sha, space
from stage2_data import atomic_save, read_pt, vae
from stage3 import emit
from train_hybrid_v3 import _rng
from t2s.models.verifier import CandidateVerifier, TinyTokenizer, build_verifier, token_hash
from t2s.utils.config import enable_tf32
from t2s.utils.symbolic import V2, V2_SCHEMA_HASH

RUN = "stage9_verifier_v3"
SMILES, NEURO = ARMS = ("smiles_only_v3", "neuro_symbolic_v3")
COUNTS = dict(deep_oof=4096, chebi=4096)


def read(path):
    return json.loads(path.read_bytes())


def paths(root, fold):
    if fold not in ("A", "B"):
        raise ValueError("Expected a held-out half")
    folder = root/"runs"/(sft.FOLD+fold)
    return folder, root/"cache/m9_2_enum"/("groups_"+fold+".jsonl")


def ranking(train, tok, root, workers):
    # Unique full keys, normalized text, truncated WordPieces and eligible
    # joint lengths before any beam search. Assign by key, not source row.
    eligible = lists.eligible_oof(root, train, [], tok, workers=workers)
    return sorted(eligible, key=lambda i: hashlib.sha256(
        ("m92:42:"+train[i]["inchikey"]).encode()).digest())


def check_fold(root, fold):
    folder, groups = paths(root, fold)
    seal = folder/"seal.json"
    report = read(seal)
    if (sha(seal) != seal.with_suffix(".sha256").read_text().strip()
            or report["fold"] != fold or report["counts"] != COUNTS
            or any(report["overlap"].values()) or report["schema"] != V2_SCHEMA_HASH
            or report["bank_sha256"] != sha(folder/"bank.pt") or report["groups_sha256"] != sha(groups)
            or report["metrics_sha256"] != sha(folder/"metrics.json")
            or report["builder"] != sha(Path(__file__))
            or report["enum"] != sha(root/sft.enum.CACHE/"manifest.json")):
        raise ValueError("OOF group or bank seal drift")
    teacher = read(folder/"metrics.json")
    broad = read(root/"runs"/sft.SFT/"metrics.json")["leaders"]["broad"]["sha256"]
    if (teacher["source"]["broad_sha256"] != broad or not teacher["training_complete"]
            or teacher["epoch"] != 20 or teacher["source"]["held_out_fold"] != fold
            or teacher["source"]["enum_sha256"] != report["enum"]):
        raise ValueError("Wrong OOF lineage")
    bank = read_pt(folder/"bank.pt")
    _check(bank, 4096, 16, .6)
    if (bank["identity"] != report["identity"] or len(set(bank["indices"])) != 4096
            or bank["identity"]["indices"] != digest_json(bank["indices"])
            or bank["identity"]["teacher"] != report["restart_sha256"]):
        raise ValueError("Wrong held half")
    return report


def mine(root, fold, workers):
    folder, groups = paths(root, fold)
    seal = folder/"seal.json"
    save = root/"checkpoints"/(sft.FOLD+fold)
    latest = save/"latest.pt"
    if not seal.with_suffix(".sha256").exists():
        space(root, 1)
        h, ema, p = sft.train(root, fold=fold, auto=True)
        d = h.data
        cfg = h.c["oof"]
        tok = h.align.tokenizer
        ranked = ranking(d.train, tok, root, workers)
        half = [i for i in ranked if sft.fold_of(d.train[i]["inchikey"]) == fold]
        n = cfg["per_fold"]
        chosen = half[:n]
        seen = {d.train[i]["inchikey"] for i in h.train_ids}
        anchors = [d.train[i] for i in chosen]
        if (len(half) < 2*n or seen & {r["inchikey"] for r in anchors}
                or p["source"]["indices_sha256"] != digest_json(h.train_ids)):
            raise ValueError("Incomplete or overlapping OOF split")
        identity = dict(fold=fold, width=16, alpha=.6, teacher=sha(latest), indices=digest_json(chosen))
        with get_context("forkserver").Pool(workers) as pool:
            bank = generate_bank(h, ema.eval(), dict(tokens=h.align.tokenize(anchors)), n,
                                 beam=cfg["beam"], progress=folder/"beam.progress.json",
                                 identity=identity, workers=pool, slots=cfg["slots"])
        bank.update(identity=identity, indices=chosen)
        atomic_save(bank, folder/"bank.pt")
        _check(read_pt(folder/"bank.pt"), n, 16, .6)
        jobs = [lists._job(r, tok, "chebi", b) for r, b in zip(anchors, bank["groups"], strict=True)]
        jobs.extend(lists._job(d.train[i], tok, "chebi") for i in half[n:2*n+512])
        # Reject edits matching *any* M0 or Broad positive. Real negatives
        # come only from eligible ChEBI training examples.
        paired = {r["inchikey"] for r in read_rows(root, "paired")}
        paired.update(r["inchikey"] for r in vae.read_rows(root/sft.enum.TRAIN))
        if paired & d.deny:
            raise ValueError("Blocked train key")
        base = lists.base
        features = [(r["smiles"], r["inchikey"]) for r in d.train]
        neighbors = base.Neighbors(base.parallel(base._features, features, workers), exhaustive=True)
        tmp = groups.with_suffix(".tmp")
        results = lists._lists(jobs, workers, neighbors, d.deny, paired)
        audit = lists._write(tmp, jobs, results, d.deny, paired, COUNTS)
        tmp.replace(groups)
        audit.update(retention_proof="both panels included in M9-2 full-key deny union",
                     fold=fold, identity=identity, schema=V2_SCHEMA_HASH, builder=sha(Path(__file__)),
                     enum=d.source["enum_sha256"], metrics_sha256=sha(folder/"metrics.json"),
                     restart_sha256=identity["teacher"], bank_sha256=sha(folder/"bank.pt"),
                     groups_sha256=sha(groups), held_out_keys_in_deep_updates=0)
        vae.write_json(seal, audit)
        seal.with_suffix(".sha256").write_text(sha(seal)+"\n")
    audit = check_fold(root, fold)
    # A crash between removing the target and unlinking the symlink is safe.
    if latest.exists() or latest.is_symlink():
        actual = sft.rolling(root, save, False)
        if actual.exists():
            if sha(actual) != audit["restart_sha256"]:
                raise ValueError("Will not prune changed OOF restart")
            actual.unlink()
        latest.unlink()
    emit(run=RUN, fold=fold, verified=True, groups=audit["counts"], rolling_pruned=not latest.exists())


def groups(root, smoke):
    if smoke:
        return v2._synthetic(), dict(smoke=True, schema=V2_SCHEMA_HASH)
    tok = vae.MoleculeTokenizer.load(root/CORPUS/VOCAB)
    train, _ = sft.enum.load(root, tok)
    deny = set(read(root/sft.enum.CACHE/"blocked.json"))
    rows, positives, prompts, seals = [], set(), set(), {}
    for fold in "AB":
        report = check_fold(root, fold)
        folder, path = paths(root, fold)
        seals[fold] = sha(folder/"seal.json")
        teacher = read(folder/"metrics.json")["source"]
        assigned = [sft.fold_of(r["inchikey"]) for r in train]
        seen = [i for i, f in enumerate(assigned) if f != fold]
        if teacher["indices_sha256"] != digest_json(seen):
            raise ValueError("Deep complement changed")
        idx = read_pt(folder/"bank.pt")["indices"]
        oof, counts = [], Counter()
        for r in vae.read_rows(path):
            keys = r["audit"]["keys"]
            key = keys[0]
            encoded = tuple(r["prompt_ids"])
            if (len(keys) != 8 or len(set(keys)) != 8 or deny.intersection(keys)
                    or sft.fold_of(key) != fold or key in positives or encoded in prompts
                    or r["positive"] != 0 or not 0 < len(encoded) <= 222
                    or len(r["smiles_ids"]) != 8 or len(r["symbol_ids"]) != 8
                    or recipe.joint_length(r) > 512):
                raise ValueError("Incomplete, duplicate, leaking or oversized v3 list")
            positives.add(key)
            prompts.add(encoded)
            counts[r["source"]] += 1
            if r["source"] == "deep_oof":
                oof.append(key)
            rows.append({k: r[k] for k in ("positive", "prompt_ids", "smiles_ids", "symbol_ids", "source")})
        if (counts != COUNTS or report["groups"] != sum(counts.values())
                or oof != [train[i]["inchikey"] for i in idx]):
            raise ValueError("Unpaired training bank")
    return rows, dict(seals=seals, groups=len(rows), pairs=len(rows)*8, schema=V2_SCHEMA_HASH,
                      overlap=0, backbone=large(root))


def config(arm, smoke=False):
    # v2 arm names select the exact existing collator layouts, not checkpoints.
    c = v2.config(v2.ARMS[ARMS.index(arm)], smoke)
    c.update(export_arm=arm, gradient_checkpointing=not smoke)
    if not smoke:
        c["text_model_name"] = LARGE
    return c


def build(root, c, smoke):
    if smoke:
        tok = TinyTokenizer()
        return tok, build_verifier(c, tok)
    from transformers import AutoTokenizer, BertModel
    pin = large(root)
    where = dict(revision=pin["text_model_revision"], local_files_only=True, cache_dir=str(root/"hf_cache/hub"))
    tok = AutoTokenizer.from_pretrained(LARGE, **where)
    backbone = BertModel.from_pretrained(LARGE, add_pooling_layer=False, **where)
    if (backbone.config.hidden_size, len(backbone.encoder.layer), tok.pad_token_id) != (1024, 24, 0):
        raise ValueError("Expected fresh Large")
    torch.manual_seed(c["seed"])
    model = CandidateVerifier(backbone, c["freeze_layers"], c["dropout"], V2)
    model.initialize_chemical(tok, c["seed"])
    return tok, model


def audit_inputs(root, workers):
    """CPU rehearsal during Broad. No teacher, negatives or held-out prompts."""
    space(root, 1)
    cfg = config(NEURO)
    tok, model = build(root, cfg, False)
    initial = recipe._model_hash(model)
    del model
    vocab = vae.MoleculeTokenizer.load(root/CORPUS/VOCAB)
    train, _ = sft.enum.load(root, vocab)
    ids = ranking(train, tok, root, workers)
    eligible = Counter(sft.fold_of(train[i]["inchikey"]) for i in ids)
    if min(eligible[k] for k in "AB") < sum(COUNTS.values()):
        raise ValueError("Not enough unique eligible anchors per fold")
    report = dict(initial=initial, eligible=eligible, train=len(train), ranking_sha256=digest_json(ids),
                  fold_counts=Counter(sft.fold_of(r["inchikey"]) for r in train))
    vae.write_json(root/"runs"/RUN/"preflight.json", report)
    emit(run=RUN, **report)


def fit(root, arm, smoke=False, auto=False, resume=None):
    c = config(arm, smoke)
    save = root/"checkpoints"/RUN/arm
    report = root/"runs"/RUN/arm/"metrics.json"
    best = save/"best.pt"
    latest = sft.rolling(root, save, smoke)
    rows, source = groups(root, smoke)
    vae.set_seed(c["seed"])
    device = torch.device("cpu" if smoke else "cuda")
    dtype, scale = vae.resolve_amp_dtype(c["precision"], device)
    tok, model = build(root, c, smoke)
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
    steps, remainder = divmod(len(rows), batch)
    if remainder:
        raise ValueError("Partial group accumulation")
    if c["gradient_checkpointing"]:
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device).train()
    opt, scheduler = recipe.optimizer_for(model, c, steps*c["epochs"], not smoke)
    scaler = torch.amp.GradScaler("cuda", enabled=scale)
    p = dict(source=source, epoch=0, global_step=0, cursor=0, partial=None, history=[],
             elapsed=0., micro_batch=c["batch_size"], amp_retries=0)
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
            raise ValueError("Changed v3 order")
        for i in range(p["cursor"], steps):
            stats, _ = recipe._update(rows, order[i*batch:(i+1)*batch], tok, model,
                                      opt, scaler, dtype, device, c, p)
            scheduler.step()
            for j, column in enumerate(zip(*stats, strict=True)):
                part["sums"][j] += sum(column)
            p["global_step"] += 1
            p["cursor"] = i+1
            if (i+1) % 50 == 0 or i+1 == steps:
                names = ("loss", "list_loss", "pair_loss", "rank", "gap")
                p["live"] = dict(epoch=epoch, batch=i+1, steps=steps, global_step=p["global_step"],
                                 **dict(zip(names, [s/((i+1)*batch) for s in part["sums"]])))
                emit(run=RUN, arm=arm, **p["live"])
                if i+1 < steps:
                    publish((i+1) % 400 == 0)
        p["history"].append(dict(p["live"], order_sha256=digest))
        p.update(epoch=epoch, partial=None, cursor=0)
        publish(True)
    if not smoke:
        space(root, 1.5)
    vae.save_checkpoint(best, model, epoch=p["epoch"], global_step=p["global_step"],
                        config=c, extra=dict(source=source))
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
            raise ValueError("Wrong v3 checkpoint")
        state = read_pt(path)
        if state["config"] != c or state["extra"]["source"] != report["source"]:
            raise ValueError("Wrong v3 provenance")
        tok, model = build(root, c, smoke)
        model.load_state_dict(state["model"])
        models[c["arm"]] = model.eval().requires_grad_(False).to("cpu" if smoke else "cuda")
    return tok, models, reports


def smoke_test(root):
    for arm in ARMS:
        result = fit(root, arm, True)
        assert result["global_step"] == 2 and fit(root, arm, True, auto=True) == result
    load_models(root, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--audit-inputs", action="store_true")
    parser.add_argument("--mine", choices=("A", "B"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--workers", type=int, default=24)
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
        with sft.exclusive(root, RUN):
            if args.audit_inputs:
                audit_inputs(root, args.workers)
            elif args.mine:
                with sft.exclusive(root, sft.FOLD+args.mine):
                    mine(root, args.mine, args.workers)
            elif args.arm:
                fit(root, args.arm, auto=args.auto_resume, resume=args.resume)
            else:
                load_models(root, False)
