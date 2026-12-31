"""M8-1: seal a validation-only decision, then score a single resumable held-out trace."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

import torch

from m6_fold_bank import digest_json, generate_bank
from m6_metrics import compare, generation, oracle, quick
from m6_panels import probes
from m6_runtime import LOCK, read
from m7_banks import Tower
from m7_fusion import SYMBOLS, _pick, choose
from stage3 import emit, read_pt, vae
from train_align import retrieval
from train_hybrid_v4_clean import CLEAN
from train_verifier_v2 import RUN as M7

RUN = "stage8_m8_1"
RL = ("exact_only", "tiered")
STAGES = {"sft": CLEAN, **{k: "stage8_grpo_" + k for k in RL}}
PURE = {"greedy": 1, "raw5": 5, "raw10": 10, "raw16": 16}
# Overall scale is unidentifiable. Sweep only the LM/cosine ratio on independent B16.
GRID = [dict(a=a, b=1.) for a in (.0625, .125, .25, .5, 1.)]
CRITERION = ("GRPO only; maximize strict isomeric Exact count, then bit Morgan; "
             "ties prefer greedy, B5, B10, B16, space, then exact_only. "
             "Space: a*length-normalized LM + b*v4 cosine; grid ties favor smaller a.")
SFT = "b6ded8aed60bb78dbfac68567b5a9850265f072461be1b4a5cfb14e3d799e2fa"
M7_LOCK = "30c1413f723a4c10038e1c3de3ed16732d76ce44398063f82aae7b75c19b4ba6"
M7_REPORT = "5d1b6e1dd41308785791fa81cff03d45a987a528d2fcc078bc847f535b61070a"
# M7's locked "ensemble" was the SMILES track (1117), not the requested RDKit arm.
HISTORICAL = {"greedy": 1035, "raw": 1070, "control": 1093, SYMBOLS: 1126, "ensemble_neuro": 1145}


def code_hash():
    from eval_m7_2 import code_hash as upstream
    files = ("scripts/eval_m8_1.py", "scripts/train_m8_grpo.py", "configs/m8_1_grpo.yaml",
             "configs/m7_1.yaml", "scripts/m7_priors.py", "scripts/m7_backbone.py")
    return digest_json([upstream(), *(vae.digest(vae.ROOT / f) for f in files)])


def headroom(rt):
    if not rt.smoke and shutil.disk_usage(rt.root).free < 13 * 2**30:
        raise OSError("Need 12 GiB free plus 1 GiB for evaluation outputs")


def matched(reports):
    def design(mode):
        report = reports[mode]
        cfg = dict(report["config"])
        if (not report["training_complete"] or cfg.pop("mode") != mode
                or report["step"] != report["global_step"] or report["step"] != cfg["total_steps"]
                or report["optimizer_steps"] != 2 * report["step"]):
            raise ValueError("Incomplete GRPO trajectory: " + mode)
        cfg.pop("weights")
        return cfg, report["source"]
    if design("tiered") != design("exact_only"):
        raise ValueError("Unmatched training schedule, seed, replay or provenance")


def sealed(path, value=None, seal=None):
    """Publish digest first. A crash between renames can only recover the matching pending file."""
    seal = seal or path.with_suffix(".sha256")
    pending = path.with_suffix(".pending.json")
    if value is not None:
        if path.exists() or seal.exists():
            raise FileExistsError(path)
        vae.write_json(pending, value)
        tmp = seal.with_suffix(".tmp")
        tmp.write_text(vae.digest(pending) + "\n", encoding="ascii")
        tmp.replace(seal)
    if not seal.is_file():
        raise ValueError("Unsealed result: " + path.name)
    expected = seal.read_text().strip()
    if not path.exists() and pending.is_file() and vae.digest(pending) == expected:
        pending.replace(path)
    if not path.is_file() or vae.digest(path) != expected:
        raise ValueError("Changed sealed result: " + path.name)
    return read(path), expected


class Experiment:
    def __init__(self, root, workers=None, smoke=False):
        self.root, self.workers, self.smoke = root, workers, smoke
        self.folder = root / "runs" / RUN
        self.path, self.seal = self.folder / "weights.json", self.folder / "weights.lock.sha256"
        headroom(self)
        # The frozen aligner in Tower is distinct from the text weights in h.net.
        self.tower = Tower(root, self.folder, "clean", workers, smoke)
        self.data, self.h = self.tower.data, self.tower.h
        self.reports = {m: root / "runs" / run / "metrics.json" for m, run in STAGES.items()}
        reports = {m: read(p) for m, p in self.reports.items()}
        matched(reports)
        checkpoints = {m: r["best_sha256"] for m, r in reports.items()}
        if (checkpoints["sft"] != self.tower.source["sha256"]
                or not smoke and checkpoints["sft"] != SFT
                or self.h.c["length_penalty"] != .6):
            raise ValueError("Wrong M7-2 clean baseline or length penalty")
        self.source = dict(checkpoints=checkpoints, reports=self.report_hashes(), frozen=self.tower.source,
                           code=code_hash(), smoke=smoke, m7_lock=M7_LOCK, m7_report=M7_REPORT,
                           versions={k: version(k) for k in ("torch", "numpy", "rdkit", "selfies")})
        if not smoke:
            self.source["versions"]["transformers"] = version("transformers")
        for mode in RL:
            self.activate(mode)

    def report_hashes(self):
        return {m: vae.digest(p) for m, p in self.reports.items()}

    def activate(self, mode):
        from train_m8_grpo import load_grpo
        if mode == "sft":
            path = self.root / "checkpoints" / CLEAN / "best.pt"
            sha = vae.digest(path)
            if sha != self.source["checkpoints"][mode]:
                raise ValueError("SFT checkpoint changed")
            self.h.net.load_state_dict(read_pt(path)["model"])
        elif mode not in RL or load_grpo(self.h, mode)["best_sha256"] != self.source["checkpoints"][mode]:
            raise ValueError("GRPO checkpoint changed")
        self.h.net.eval().requires_grad_(False)

    def checked(self, expected):
        if not expected or not self.seal.exists() or self.seal.read_text().strip() != expected:
            raise ValueError("Missing or unauthorized M8-1 validation lock")
        lock, sha = sealed(self.path, seal=self.seal)
        if (sha != expected or lock["source"] != self.source or code_hash() != self.source["code"]
                or self.report_hashes() != self.source["reports"]
                or vae.digest(self.folder / "validation.json") != lock["validation_sha256"]):
            raise ValueError("M8-1 validation dependencies changed")
        val = read(self.folder / "validation.json")
        for key, digest in val["cursors"].items():
            path = self.folder / f"val_{key}.progress.json"
            if vae.digest(path) != digest:
                raise ValueError("Changed validation cursor")
            for i, chunk in enumerate(read(path)["parts"]):
                if vae.digest(path.with_name(f"{path.stem}_{i}.pt")) != chunk["sha256"]:
                    raise ValueError("Changed validation predictions")
        return lock

    def search(self, mode, split, ds, sha=None):
        """No reference inputs. Never approximate a narrower beam by truncating B16."""
        if split == "val":
            if self.seal.exists() or self.path.exists():
                raise FileExistsError("Cannot regenerate sealed validation")
        elif mode in RL and split in ("chebi", "pcdes", "probes"):
            self.checked(sha)
        else:
            raise ValueError("Unexpected corpus or generator")
        self.activate(mode)
        n = len(ds["tokens"])
        outputs, cursors, sixteen = {}, {}, None
        for decoder, width in PURE.items():
            headroom(self)
            key = mode + "_" + decoder
            identity = dict(split=split, mode=mode, count=n, width=width, alpha=.6, lock=sha,
                            tokens=digest_json(ds["tokens"]), source=digest_json(self.source))
            path = self.folder / f"{split}_{key}.progress.json"
            bank = generate_bank(self.h, self.h.net, {"tokens": ds["tokens"]}, n, beam=width,
                                 drop=True, progress=path, identity=identity, workers=self.workers,
                                 slots=self.tower.slots)
            cursors[key] = vae.digest(path)
            outputs[key] = [g[0] for g in bank["groups"]]
            if width == 16:
                sixteen = bank
            emit(split=split, model=mode, decoder=decoder, seconds=bank["decode_seconds"])
        return outputs, sixteen, cursors


def add_cosine(rt, bank, ds):
    bank["cos"], mask = rt.tower.cosine(bank, ds)
    if not torch.equal(mask, bank["scorable"]):
        raise ValueError("Candidate re-encoding eligibility drift")


def space(bank, rule):
    return _pick(bank, rule["a"] * bank["logp"].float() + rule["b"] * bank["cos"].float())


def quality(row):
    return row["exact_count"], row["morgan_fts"]


def select(scores, rules, pure=False):
    # Fixed iteration order for every tie, independent of JSON object ordering.
    decoders = list(PURE) + ([] if pure else ["space"])
    options = [(mode, decoder) for decoder in decoders for mode in RL]
    model, decoder = max(options, key=lambda pair: quality(scores["_".join(pair)]))
    rule = rules[model] if decoder == "space" else {}
    return dict(model=model, decoder=decoder, **rule)


def verifier_ceiling(rt):
    """Optional validation diagnostic only; never competes for a lock."""
    from m6_runtime import _consensus
    from m7_verifier import describe_bank, encode_prompt, load_models, verify
    path = rt.root / "runs" / M7 / "weights.json"
    if vae.digest(path) != M7_LOCK:
        raise ValueError("Changed M7 verifier lock")
    lock = read(path)
    rule = lock["single"]["locked"][SYMBOLS]
    tokenizer, models, reports = load_models(rt.root, rt.data.device)
    if (lock["single"]["width"] != 16 or rule["arm"] != SYMBOLS
            or lock["source"]["arms"][SYMBOLS] != reports[SYMBOLS]["best_sha256"]):
        raise ValueError("M7-2 verifier incompatible with B16")

    def apply(bank, descriptions):
        prompts = [encode_prompt(tokenizer, d) for d in descriptions]
        chem = describe_bank(bank, rt.workers)
        scores, stats = verify(bank, prompts, chem, models[SYMBOLS], tokenizer, SYMBOLS)
        votes = (rt.workers.map(_consensus, bank["groups"], 8) if rt.workers
                 else list(map(_consensus, bank["groups"])))
        return choose(dict(bank, mbr=torch.tensor(votes)), rule, scores), dict(rule=rule, inference=stats)
    return apply


def outcomes(rt, pred, refs, excluded=0):
    result, cache = {}, {}
    for key, values in pred.items():
        identity = tuple(values)
        if identity not in cache:
            score = generation(values, refs, rt.data.train_smiles, rt.data.union, smoke=rt.smoke)
            cache[identity] = dict(score, excluded=excluded)
        result[key] = cache[identity]
    return result


@torch.no_grad()
def publish(rt, ceiling=False):
    if (rt.path.exists() or rt.seal.exists() or (rt.folder / "metrics.json").exists()
            or any(any(rt.folder.glob(prefix + "*")) for prefix in ("chebi", "pcdes", "probes"))):
        raise FileExistsError("Already selected or held-out trace exists")
    rows = rt.data.val[:512]
    descriptions, refs = ([r[k] for r in rows] for k in ("description", "smiles"))
    ds = rt.tower.inputs(descriptions)
    if not rt.smoke:
        _, cached = rt.data.pooled("val_len256")
        if len(rows) != 512 or not torch.equal(ds["text"], cached[:512]):
            raise ValueError("Validation IDs or frozen v4 text features changed")
    diagnostic = verifier_ceiling(rt) if ceiling else None
    val = dict(count=len(rows), split="val_len256[:512]", ids=[r["cid"] for r in rows], oracle={},
               generation={}, space_grid={}, rules={}, cursors={}, verifier_ceiling={})
    for mode in STAGES:
        pred, bank, cursors = rt.search(mode, "val", ds)
        add_cosine(rt, bank, ds)
        grid = [dict(rule, **quick(space(bank, rule), refs)) for rule in GRID]
        best = max(grid, key=quality)
        val["space_grid"][mode] = grid
        rule = val["rules"][mode] = dict(a=best["a"], b=best["b"])
        pred[mode + "_space"] = space(bank, rule)
        val["cursors"].update(cursors)
        val["oracle"][mode] = oracle(bank["groups"], refs)
        stats = outcomes(rt, pred, refs)
        val["generation"].update(stats)
        if diagnostic:
            values, info = diagnostic(bank, descriptions)
            val["verifier_ceiling"][mode] = dict(info, **quick(values, refs))
        emit(validation=mode, exact={k: v["exact_count"] for k, v in stats.items()},
             oracle=val["oracle"][mode]["exact_count"], space=rule)
    val["retrieval"] = retrieval(ds["text"], rt.tower.chemicals(rows))
    val["production"] = select(val["generation"], val["rules"])
    val["pure_single"] = select(val["generation"], val["rules"], pure=True)
    path = rt.folder / "validation.json"
    vae.write_json(path, val)
    lock = dict(source=rt.source, production=val["production"], pure_single=val["pure_single"],
                rules=val["rules"], criterion=CRITERION, grid=GRID, widths=PURE, alpha=.6,
                validation_sha256=vae.digest(path), validation_ids=val["ids"], test_previously_seen=True,
                ablations="Both GRPO arms, independent greedy/5/10/16, plus production if space",
                verifier_ceiling=ceiling, utc=datetime.now(timezone.utc).isoformat())
    _, sha = sealed(rt.path, lock, rt.seal)
    rt.checked(sha)
    emit(weights_sha256=sha, production=lock["production"], pure_single=lock["pure_single"])
    return sha


def trace(rt, sha, corpus, descriptions):
    """Exactly one prompt-only trace per corpus. Share it across *all* denominators."""
    lock = rt.checked(sha)
    path = rt.folder / (corpus + "_predictions.json")
    identity = dict(weights_sha256=sha, prompts_sha256=digest_json(descriptions), corpus=corpus)
    ds = rt.tower.inputs(descriptions)
    if path.exists() or path.with_suffix(".sha256").exists():
        record, digest = sealed(path)
    else:
        draws, banks, hashes = {}, {}, {}
        prod = lock["production"]
        for mode in RL:
            pred, bank, cursors = rt.search(mode, corpus, ds, sha)
            if prod["model"] == mode and prod["decoder"] == "space":
                add_cosine(rt, bank, ds)
                pred[mode + "_space"] = space(bank, prod)
            draws.update(pred)
            banks[mode] = dict(groups=bank["groups"], scorable=bank["scorable"].tolist())
            hashes.update(cursors)
        record, digest = sealed(path, dict(identity=identity, predictions=draws, banks=banks, cursors=hashes))
    if record["identity"] != identity:
        raise ValueError("Wrong locked prompts or weights")
    return record, ds["text"], dict(identity, trace_sha256=digest, cursors=record["cursors"])


def historical(rt, sha, rows):
    """Use archived row-wise M7-2 outcomes, never infer a paired test from marginal counts."""
    rt.checked(sha)
    if rt.smoke:
        return {"m7_" + k: [""] * len(rows) for k in HISTORICAL}
    folder = rt.root / "runs" / M7
    report, path = folder / "metrics.json", folder / "chebi_predictions.json"
    if vae.digest(report) != M7_REPORT or vae.digest(folder / "weights.json") != M7_LOCK:
        raise ValueError("Changed M7-2 report or weights")
    saved, digest = read(path), vae.digest(path)
    stamp = read(report)["chebi_trace"]
    if (digest != path.with_suffix(".sha256").read_text().strip() or stamp["trace_sha256"] != digest
            or saved["info"]["weights_sha256"] != M7_LOCK
            or saved["info"]["hashes"]["prompts"] != digest_json([r["description"] for r in rows])):
        raise ValueError("Unpaired M7-2 ChEBI predictions")
    pred = saved["predictions"]
    refs = [r["smiles"] for r in rows]
    for key, hits in HISTORICAL.items():
        if quick(pred[key], refs)["exact_count"] != hits:
            raise ValueError("Wrong historical arm: " + key)
    return {"m7_" + k: pred[k] for k in HISTORICAL}


def panel(rt, rows, record, index, *, missing=(), archive=None):
    full = [rows[i] for i in index] + list(missing)
    refs, prompts = ([r[k] for r in full] for k in ("smiles", "description"))

    def subset(values):
        if len(values) != len(rows):
            raise ValueError("Unpaired predictions")
        return [values[i] for i in index] + [""] * len(missing)

    pred = {k: subset(v) for k, v in record["predictions"].items()}
    stats = outcomes(rt, pred, refs, len(missing))
    ceiling = {m: oracle([b["groups"][i] for i in index] + [[] for _ in missing], refs)
               for m, b in record["banks"].items()}
    paired, cache = {}, {}
    if archive:
        contrasts = [(key, base) for key in pred for base in archive]
        contrasts.extend(("tiered_" + d, "exact_only_" + d) for d in PURE)
        pred.update({k: subset(v) for k, v in archive.items()})
        for a, b in contrasts:
            key = (tuple(pred[a]), tuple(pred[b]))
            if key not in cache:
                cache[key] = compare(pred[a], pred[b], refs, prompts)
            paired[a + "_vs_" + b] = cache[key]
    return dict(count=len(refs), excluded=len(missing), generation=stats, oracle=ceiling, paired=paired)


def chebi(rt, sha):
    rt.checked(sha)
    if rt.smoke:
        rows = rt.data.val
        missing = [dict(smiles="CC", description="excluded")]
    else:
        path = rt.data.folder / "test_rdkit.jsonl"
        if vae.digest(path) != LOCK["data/chebi20/test_rdkit.jsonl"]:
            raise ValueError("Changed ChEBI test source")
        raw = list(vae.read_rows(path))
        _, rows = vae.encode_rows(rt.data.tok, [], [r for r in raw if r["selfies"]], 256)
        missing = [r for r in raw if r.get("ids") is None]
        keys = {r["inchikey"] for r in raw}
        if len(rows) != 3273 or len(missing) != 27 or not keys <= rt.data.deny or keys & rt.data.train_keys:
            raise ValueError("ChEBI denominator or firewall changed")
    record, text, stamp = trace(rt, sha, "chebi", [r["description"] for r in rows])
    archive = historical(rt, sha, rows)
    result = dict(chebi_trace=stamp, oracle={}, paired={}, historical_exact=HISTORICAL if not rt.smoke else {},
                  retrieval=dict(test_len256=retrieval(text, rt.tower.chemicals(rows))))
    for split, extra in (("test_len256", []), ("test_rdkit", missing)):
        out = panel(rt, rows, record, list(range(len(rows))), missing=extra, archive=archive)
        result[split] = out["generation"]
        for key in ("oracle", "paired"):
            result[key][split] = out[key]
        emit(split=split, exact={k: v["exact_count"] for k, v in result[split].items()})
    return result


def handwritten(rt, sha):
    prod = rt.checked(sha)["production"]
    if rt.smoke:
        rows = [dict(rt.data.val[i % len(rt.data.val)], name=str(i)) for i in range(8)]
    else:
        from eval_hybrid_v2 import PROMPTS, TARGETS
        rows = [dict(name=k, smiles=sm, description=desc)
                for (k, sm), desc in zip(TARGETS, PROMPTS, strict=True)]
    if len(rows) != 8:
        raise ValueError("Changed probe count")
    record, _, stamp = trace(rt, sha, "probes", [r["description"] for r in rows])
    pred = record["predictions"]
    bank = record["banks"][prod["model"]]
    result = probes(pred, bank["groups"], torch.tensor(bank["scorable"]), rows)
    for mode, bank in record["banks"].items():
        coverage = probes({"greedy": pred[mode + "_greedy"]}, bank["groups"], torch.tensor(bank["scorable"]), rows)
        for item, row in zip(result, coverage, strict=True):
            item[mode + "_in_bank"] = row["reference_in_bank"]
            item[mode + "_scorable"] = row["reference_scorable"]
    return dict(probes=result, probe_trace=stamp,
                probe_hits={k: sum(r[k]["exact_match"] for r in result) for k in pred},
                probe_bank_hits={m: sum(r[m + "_in_bank"] for r in result) for m in RL})


def pcdes(rt, sha):
    lock = rt.checked(sha)
    if rt.smoke:
        rows, strict, info = rt.data.val, [0, 1], {}
    else:
        from eval_m6_2 import external_rows
        # Keep the historical eligibility vocabulary for the 583/570 row manifest;
        # use the v4 vocabulary only for frozen retrieval, never for subsetting.
        key = "data/stage1_unlabeled/" + vae.VOCAB
        if vae.digest(rt.root / key) != LOCK[key]:
            raise ValueError("Changed PCDes eligibility vocabulary")
        legacy = SimpleNamespace(tok=vae.MoleculeTokenizer.load(rt.root / key))
        overlap = {k: len({r["inchikey"] for r in rt.data.rows[k]} & rt.data.deny)
                   for k in ("train_no_leak", "external")}
        rows, strict, info = external_rows(SimpleNamespace(root=rt.root, data=legacy, audit={"overlap": overlap}))
        _, rows = vae.encode_rows(rt.data.tok, [], rows, 256)
        if len(rows) != 583 or len(strict) != 570 or not {r["inchikey"] for r in rows} <= rt.data.deny:
            raise ValueError("Changed PCDes denominators or firewall")
        info["v4_oov_rows"] = sum(rt.data.tok.unk_id in r["ids"] for r in rows)
    record, text, stamp = trace(rt, sha, "pcdes", [r["description"] for r in rows])
    mol = rt.tower.chemicals(rows)
    result = dict(production=lock["production"], retuned=False, trace=stamp, **info)
    for name, index in (("paired_disjoint", list(range(len(rows)))), ("all_disjoint", strict)):
        out = panel(rt, rows, record, index)
        result[name] = dict(out, retrieval=retrieval(text[index], mol[index]))
        emit(split=name, exact={k: v["exact_count"] for k, v in out["generation"].items()})
    return dict(result, complete=True)


@torch.no_grad()
def final(rt, sha):
    lock = rt.checked(sha)
    final_path = rt.folder / "metrics.json"
    if final_path.exists():
        raise FileExistsError("M8-1 held-out evaluation is already complete")
    start = time.monotonic()
    result = dict(weights_sha256=sha, production=lock["production"], pure_single=lock["pure_single"],
                  source=rt.source, seed=42, smoke=rt.smoke, test_previously_seen=True,
                  ablations=lock["ablations"], val_512=read(rt.folder / "validation.json"),
                  novelty_reference="train_no_leak; novelty_union also includes m7_paired_clean",
                  metrics_note="Strict canonical isomeric Exact; InChI separate. Sparse Morgan over valid pairs.",
                  paired_note="First minus second. 10k normalized-caption cluster resamples, two-sided exact McNemar.")
    for corpus, name, key, process in (("chebi", "chebi", "chebi_trace", chebi),
                                       ("probes", "probes", "probe_trace", handwritten),
                                       ("pcdes", "pcdes_zeroshot", "trace", pcdes)):
        rt.checked(sha)
        path = rt.folder / (name + ".json")
        if path.exists() or path.with_suffix(".sha256").exists():
            output, digest = sealed(path)
        else:
            output, digest = sealed(path, dict(process(rt, sha), weights_sha256=sha))
        _, trace_sha = sealed(rt.folder / (corpus + "_predictions.json"))
        if (output["weights_sha256"] != sha or output[key]["weights_sha256"] != sha
                or output[key]["trace_sha256"] != trace_sha):
            raise ValueError("Wrong locked report or prediction trace")
        if corpus == "pcdes":
            result["pcdes_sha256"] = digest
        else:
            result.update(output)
    rt.checked(sha)
    result.update(complete=True, final_seconds=time.monotonic() - start)
    vae.write_json(final_path, result)
    emit(complete=True, metrics_sha256=vae.digest(final_path), pcdes_sha256=result["pcdes_sha256"])
    return result


def smoke(root):
    from train_hybrid_v4 import train, data_v4
    from train_hybrid_v4_clean import Clean, fit, load_clean
    from train_m8_grpo import fit as grpo
    train(data_v4(root, True))
    fit(Clean(data_v4(root, True)))
    for mode in RL:
        h, _ = load_clean(data_v4(root, True))
        grpo(h, mode)
    rt = Experiment(root, smoke=True)
    sha = publish(rt)
    result = final(rt, sha)
    assert result["test_rdkit"]["tiered_greedy"]["excluded"] == 1 and len(result["probes"]) == 8
    return rt, sha


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    phase = p.add_mutually_exclusive_group(required=True)
    phase.add_argument("--smoke-test", action="store_true")
    phase.add_argument("--validation-only", action="store_true")
    phase.add_argument("--final", metavar="WEIGHTS_SHA256")
    p.add_argument("--verifier-ceiling", action="store_true", help="Validation diagnostic only (no retuning)")
    p.add_argument("--workers", type=int, default=32, choices=range(1, 49))
    args = p.parse_args()
    if args.verifier_ceiling and not args.validation_only:
        p.error("Verifier diagnostic is restricted to validation")
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as d:
            smoke(Path(d))
    else:
        import fcntl
        root = Path(os.environ["WORK_ROOT"])
        folder = root / "runs" / RUN
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "eval.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with get_context("fork").Pool(args.workers) as workers, torch.no_grad():
                vae.set_seed(42)
                rt = Experiment(root, workers)
                if args.validation_only:
                    publish(rt, args.verifier_ceiling)
                else:
                    final(rt, args.final)
