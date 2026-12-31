"""M8-2: prompt-only banks, a validation seal, then one resumable held-out trace.

The graph marginal uses sequence log probabilities, not length-penalized
beam scores. A second, validation-only diagnostic quantifies that distinction.
"""
from __future__ import annotations

import argparse
from copy import copy, deepcopy
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
import math
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

import eval_m8_1 as legacy
from cache_latents_v3 import features, tokenizer_hash
from eval_onmanifold_rerank import reencode
from m6_fold_bank import digest_json, generate_bank
from m6_metrics import canonical, compare, oracle, quick
from m6_panels import probes
from m6_runtime import LOCK, Runtime, read
from stage3 import emit, vae
from train_align import retrieval

RUN = "stage8_m8_2"
MODES = ("sft", "rpo")
# The B10 draws for each mode are independent searches, NOT B16 prefixes.
# Values: width, memory mode, bridge dropped.
SEARCH = dict(greedy=(1, 0, False), raw10=(10, 0, False), raw16=(16, 0, False),
              aug10=(10, 1, False), aug16=(16, 1, False))
DROP = dict(dropped_greedy=(1, 0, True), dropped_raw16=(16, 0, True))
PURE = ("greedy", "raw10", "raw16", "aug16", "marginal")
ALPHA, SLOTS = .6, 1280
CRITERION = ("Within each track maximize val_512 canonical isomeric Exact count, then bit Morgan. "
             "Ties prefer greedy, raw10, raw16, aug16, marginal, then SFT before RPO. "
             "Production is pure; frozen v4 cosine and M7-2 RDKit v2 are separate tracks. "
             "Space: a*LM/length**0.6+b*cos over canon B16; grid ties favor smaller a. "
             "Marginal: canon B10 + aug B10 equal root priors, sum raw sequence probabilities "
             "by canonical isomer, no within-bank renormalization; ties by first occurrence.")
M81_LOCK = "1c2df4233e99c2535aa102a53bf990fe830398bc9d9b86f02dd47c14bf6052ba"
M81_REPORT = "60fde781eb385e67da8a9f7eb225be9434247f4947992f790ccf13bd2f40033b"
M81_HITS = dict(tiered_greedy=1048, tiered_raw10=1073, exact_only_space=1095)
sealed = legacy.sealed


def graph_masses(spellings, logps):
    """Stable logsumexp per canonical graph. Invalid draws have no graph."""
    masses = {}
    for smiles, lp in zip(spellings, logps, strict=True):
        if not math.isfinite(lp):
            raise ValueError("Nonfinite log probability")
        graph = canonical(smiles)
        if graph:
            masses[graph] = float(np.logaddexp(masses.get(graph, -math.inf), lp))
    return masses


def _marginal_row(pair):
    masses = graph_masses(*pair)
    return max(masses, key=masses.get, default="")


def marginalize(canon, aug, workers=None, *, length_scaled=False):
    """A draw in each root counts twice: the conditionals are disjoint events.

    The common -log(2) root-prior offset cancels in argmax. No probability
    is redistributed from discarded or invalid draws to the surviving ones.
    """
    key = "logp" if length_scaled else "raw_logp"
    for bank in (canon, aug):
        if bank[key].shape != (len(bank["groups"]), 10) or any(len(g) != 10 for g in bank["groups"]):
            raise ValueError("Expected two full B10 root banks")
    scores = torch.cat([canon[key], aug[key]], 1).tolist()
    rows = [(a + b, lp) for a, b, lp in zip(canon["groups"], aug["groups"], scores, strict=True)]
    return workers.map(_marginal_row, rows, 16) if workers else list(map(_marginal_row, rows))


def select(scores, rules, ceiling):
    """No verifier, Oracle, dropped bridge, or scaled marginal in production."""
    def best(decoders):
        options = ((mode, d) for d in decoders for mode in MODES)
        mode, d = max(options, key=lambda item: legacy.quality(scores["_".join(item)]))
        return dict(model=mode, decoder=d, **(rules[mode] if d == "space" else {}))
    pure = best(PURE)
    return dict(production=pure, pure_single=pure, dual_space=best(["space"]),
                rdkit_ceiling=best(["rdkit"]) if ceiling else None)


def code_hash(*, decode_only=False):
    # Training-only Stage B sources are not dependencies of the earlier SFT
    # diagnostic. Include them in the later validation and held-out seal.
    paths = ["configs/m8_2.yaml", "configs/verifier_v2.yaml", "scripts/train_hybrid_decoder.py",
             "scripts/prepare_views.py", "scripts/eval_m8_2.py", "scripts/train_m8_2.py",
             "scripts/prepare_m8_2_enum.py"]
    if not decode_only:
        paths.extend(["scripts/m8_2_oof_pairs.py", "scripts/train_m8_2_rpo.py"])
    return digest_json([legacy.code_hash(), {p: vae.digest(vae.ROOT / p) for p in paths}])


def headroom(rt):
    if not rt.smoke:
        from train_m8_2 import space
        space(rt.root, reserve_gib=2)


def verify_cursors(folder, hashes):
    for key, digest in hashes.items():
        path = folder / f"val_{key}.progress.json"
        if vae.digest(path) != digest:
            raise ValueError("Changed validation cursor")
        for i, piece in enumerate(read(path)["parts"]):
            if vae.digest(path.with_name(f"{path.stem}_{i}.pt")) != piece["sha256"]:
                raise ValueError("Changed validation predictions")


def retention_guard(report, sft_sha256):
    start = report["history"][0]["retention"]["val_nll_256"]
    selected = report["leaders"]["deep"]["retention"]["val_nll_256"]
    tolerance = report["config"]["rpo"]["retention_tolerance"]
    if (report["source"]["sft_sha256"] != sft_sha256 or tolerance != .15
            or not math.isfinite(start) or not math.isfinite(selected) or selected > start + tolerance):
        raise ValueError("Changed SFT parent or failed RPO retention guard")
    return dict(step0_nll=start, selected_nll=selected, tolerance=tolerance)


def check_rpo(report, guard):
    """A completed guard-passing export must also be the validation winner."""
    history, leader = report["history"], report["leaders"]["deep"]
    candidates = [r for r in history if r["retention"]["val_nll_256"] <= guard["step0_nll"] + guard["tolerance"]]
    best = max(candidates, key=lambda r: (r["val_exact_256"], r["val_morgan_256"]))
    if (len(history) != 1 + 2*report["config"]["rpo"]["epochs"]
            or [r["step"] for r in history] != report["source"]["checkpoints"]
            or history[0]["step"] != 0 or history[-1]["step"] != report["global_step"]
            or leader["step"] != best["step"] or leader["retention"] != best["retention"]
            or report["source"]["rpo_sha256"] != vae.digest(vae.ROOT / "scripts/train_m8_2_rpo.py")):
        raise ValueError("Incomplete RPO validation trajectory or stale selection")


class Experiment:
    chemicals = Runtime.chemicals

    def __init__(self, root, workers=None, smoke=False, *, diagnostic=False, ceiling=True):
        from train_m8_2 import SFT, RPO, load_best, restore
        self.root, self.workers, self.smoke = root, workers, smoke
        self.folder = root / "runs" / RUN
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path, self.seal = self.folder / "weights.json", self.folder / "weights.lock.sha256"
        self.diag = self.folder / "diagnostic.json"
        headroom(self)
        self.models, self.reports = {}, {}
        checkpoints, guard = {}, None
        for mode, run in zip(MODES, (SFT, RPO), strict=True):
            if diagnostic and mode == "rpo":
                break
            if mode == "sft":
                h, report = load_best(root, run=run, smoke=smoke)
                self.h, self.data, self.align = h, h.data, h.align
            else:
                # Reuse the validated enum pool and frozen towers. Never share
                # the live generator's parameters or change SFT in place.
                h = copy(self.h)
                h.net = deepcopy(self.h.net)
                report = restore(h, run, "deep")
                guard = retention_guard(report, checkpoints["sft"])
                check_rpo(report, guard)
            if not report["training_complete"] or h.c["length_penalty"] != ALPHA:
                raise ValueError("Incomplete run or wrong length penalty")
            if not smoke and (h.c["max_mol_len"], h.data.cfg["data"]["max_mol_len"]) != (384, 256):
                raise ValueError("Incompatible generator or VAE")
            self.models[mode] = h.net.eval().requires_grad_(False)
            self.reports[mode] = root / "runs" / run / "metrics.json"
            checkpoints[mode] = report["best_sha256"]

        self.verify = legacy.verifier_ceiling(self) if ceiling and not diagnostic and not smoke else None
        versions = {k: version(k) for k in ("torch", "numpy", "rdkit", "selfies")}
        if not smoke:
            from prepare_m8_2_enum import load_manifest
            self.indices = load_manifest(root)["indices"]
            versions["transformers"] = version("transformers")
        self.source = dict(checkpoints=checkpoints, reports=self.report_hashes(), retention=guard,
                           code=code_hash(), decode_code=code_hash(decode_only=True),
                           slots=SLOTS, versions=versions, smoke=smoke, tokenizer=tokenizer_hash(self.align),
                           indices_sha256=None if smoke else digest_json(self.indices),
                           m7_lock=legacy.M7_LOCK, m7_report=legacy.M7_REPORT,
                           m8_1_lock=M81_LOCK, m8_1_report=M81_REPORT, ceiling=bool(self.verify))

    def report_hashes(self):
        return {m: vae.digest(p) for m, p in self.reports.items()}

    def identity(self, mode):
        # The SFT-only cursor is immutable across Stage B. RPO has a separate identity.
        s = self.source
        return digest_json(dict(checkpoint=s["checkpoints"][mode], report=s["reports"][mode],
                                **{k: s[k] for k in ("decode_code", "slots", "versions", "smoke",
                                                     "tokenizer", "indices_sha256")}))

    def unsealed(self):
        if (self.seal.exists() or self.path.exists() or (self.folder / "metrics.json").exists()
                or any(any(self.folder.glob(k + "*")) for k in ("chebi", "pcdes", "probes"))):
            raise FileExistsError("Validation already sealed or held-out trace exists")

    def checked(self, expected):
        if not expected or not self.seal.exists() or self.seal.read_text().strip() != expected:
            raise ValueError("Missing or unauthorized M8-2 lock")
        lock, sha = sealed(self.path, seal=self.seal)
        path = self.folder / "validation.json"
        if (sha != expected or self.source != lock["source"] or code_hash() != self.source["code"]
                or self.report_hashes() != self.source["reports"]
                or vae.digest(path) != lock["validation_sha256"]
                or sealed(self.diag)[1] != lock["diagnostic_sha256"]):
            raise ValueError("M8-2 validation dependencies changed")
        verify_cursors(self.folder, read(path)["cursors"])
        return lock

    def inputs(self, descriptions):
        tokens = self.align.tokenize([dict(description=s) for s in descriptions])
        text = torch.cat([b["e_text"] for b in features(self.align, self.data, tokens)])
        return dict(tokens=tokens, text=text)

    def search(self, mode, split, ds, sha=None):
        if split == "val":
            self.unsealed()
        elif split in ("chebi", "probes", "pcdes"):
            self.checked(sha)
        else:
            raise ValueError("Unknown corpus")
        plan = dict(SEARCH)
        if split == "val" and mode == "sft":
            plan.update(DROP)
        banks, cursors = {}, {}
        n = len(ds["tokens"])
        for name, (width, root, drop) in plan.items():
            headroom(self)
            key = mode + "_" + name
            path = self.folder / f"{split}_{key}.progress.json"
            identity = dict(split=split, key=key, width=width, mode_id=root, drop_bridge=drop,
                            alpha=ALPHA, max_len=self.h.c["max_mol_len"], lock=sha,
                            tokens=digest_json(ds["tokens"]), source=self.identity(mode))
            net = self.models[mode]
            decoder = SimpleNamespace(training=net.training,
                                      decode_beam=partial(net.decode_beam, mode_id=root, drop_bridge=drop))
            banks[name] = generate_bank(self.h, decoder, dict(tokens=ds["tokens"]), n,
                                        beam=width, drop=drop, progress=path, identity=identity,
                                        workers=self.workers, slots=SLOTS)
            cursors[key] = vae.digest(path)
            emit(split=split, decoder=key, seconds=banks[name]["decode_seconds"])
        pred = {k: [row[0] for row in b["groups"]] for k, b in banks.items() if k != "aug10"}
        for scaled in ([False, True] if split == "val" else [False]):
            key = "marginal_scaled" if scaled else "marginal"
            pred[key] = marginalize(banks["raw10"], banks["aug10"], self.workers, length_scaled=scaled)
        return {mode+"_"+k: v for k, v in pred.items()}, banks["raw16"], cursors

    def rerank(self, bank, ds):
        # Decoder can now exceed 256, but the *frozen* Stage-1 encoder cannot.
        # Recompute its eligibility without truncation; never drop prompt rows.
        cos, mask = reencode(self.data, bank["groups"], ds["text"].to(self.data.device), workers=self.workers)
        if (mask & ~bank["scorable"]).any():
            raise ValueError("Inconsistent VAE eligibility")
        bank.update(cos=cos, scorable=mask)


def validation_rows(rt):
    rows = rt.data.val[:512]
    if not rt.smoke and (len(rows) != 512 or rt.indices["val_512"] != rt.indices["val_len256"][:512]
                         or [r["source_idx"] for r in rows] != rt.indices["val_512"]):
        raise ValueError("Validation row order drift")
    return [dict(r, ids=torch.as_tensor(r["ids"], dtype=torch.long)) for r in rows]


@torch.no_grad()
def diagnostic(rt):
    """Immediately after SFT; no RPO, verifier, protected labels or selection."""
    rt.unsealed()
    rows = validation_rows(rt)
    identity = dict(split="val_len256[:512]", count=len(rows), ids=[r["cid"] for r in rows],
                    source=rt.identity("sft"))
    if rt.diag.exists() or rt.diag.with_suffix(".sha256").exists():
        result, sha = sealed(rt.diag)
    else:
        ds = rt.inputs([r["description"] for r in rows])
        pred, bank, cursors = rt.search("sft", "val", ds)
        refs = [r["smiles"] for r in rows]
        result, sha = sealed(rt.diag, dict(identity=identity, cursors=cursors,
                                          generation={k: quick(v, refs) for k, v in pred.items()},
                                          oracle=oracle(bank["groups"], refs)))
    if result["identity"] != identity:
        raise ValueError("Stale SFT diagnostic")
    verify_cursors(rt.folder, result["cursors"])
    emit(diagnostic_sha256=sha, exact={k: r["exact_count"] for k, r in result["generation"].items()})
    return result, sha


@torch.no_grad()
def publish(rt):
    rt.unsealed()
    diag, digest = diagnostic(rt)
    rows = validation_rows(rt)
    desc, refs = ([r[k] for r in rows] for k in ("description", "smiles"))
    ds = rt.inputs(desc)
    val = dict(split="val_len256[:512]", count=len(rows), ids=[r["cid"] for r in rows], generation={},
               rules={}, oracle={}, cursors={}, space_grid={}, verifier={}, diagnostic_sha256=digest)
    for mode in MODES:
        pred, bank, cursors = rt.search(mode, "val", ds)
        if mode == "sft" and (diag["cursors"] != cursors or
                              diag["generation"] != {k: quick(v, refs) for k, v in pred.items()}):
            raise ValueError("SFT diagnostic did not replay")
        rt.rerank(bank, ds)
        grid = [dict(rule, **quick(legacy.space(bank, rule), refs)) for rule in legacy.GRID]
        best = max(grid, key=legacy.quality)
        rule = val["rules"][mode] = dict(a=best["a"], b=best["b"])
        val["space_grid"][mode] = grid
        pred[mode + "_space"] = legacy.space(bank, rule)
        if rt.verify:
            pred[mode + "_rdkit"], val["verifier"][mode] = rt.verify(bank, desc)
        val["oracle"][mode] = oracle(bank["groups"], refs)
        val["cursors"].update(cursors)
        stats = legacy.outcomes(rt, pred, refs)
        val["generation"].update(stats)
        emit(validation=mode, exact={k: v["exact_count"] for k, v in stats.items()}, space=rule)
    val["retrieval"] = retrieval(ds["text"], rt.chemicals(rows))
    selection = select(val["generation"], val["rules"], rt.verify)
    val.update(selection)
    path = rt.folder / "validation.json"
    vae.write_json(path, val)
    ablations = [*PURE, "space"] + (["rdkit"] if rt.verify else [])
    lock = dict(source=rt.source, **selection, criterion=CRITERION, grid=legacy.GRID, alpha=ALPHA,
                rules=val["rules"], verifier_rules={k: v["rule"] for k, v in val["verifier"].items()},
                modes=list(MODES), ablations=ablations, searches=SEARCH, test_previously_seen=True,
                validation_ids=val["ids"], validation_sha256=vae.digest(path), diagnostic_sha256=digest,
                utc=datetime.now(timezone.utc).isoformat())
    _, sha = sealed(rt.path, lock, rt.seal)
    rt.checked(sha)
    emit(weights_sha256=sha, **selection)
    return sha


def trace(rt, sha, corpus, descriptions):
    """One immutable trace per corpus, including all predeclared comparisons."""
    lock = rt.checked(sha)
    if corpus not in ("chebi", "probes", "pcdes"):
        raise ValueError("Unexpected held-out corpus")
    path = rt.folder / (corpus + "_predictions.json")
    identity = dict(weights_sha256=sha, prompts_sha256=digest_json(descriptions), corpus=corpus)
    ds = rt.inputs(descriptions)
    if path.exists() or path.with_suffix(".sha256").exists():
        record, digest = sealed(path)
    else:
        draws, banks, hashes, telemetry = {}, {}, {}, {}
        for mode in lock["modes"]:
            pred, bank, cursors = rt.search(mode, corpus, ds, sha)
            rt.rerank(bank, ds)
            pred[mode + "_space"] = legacy.space(bank, lock["rules"][mode])
            telemetry[mode] = dict(valid=int(bank["valid"].sum()), scorable=int(bank["scorable"].sum()),
                                   no_scorable_prompts=int((~bank["scorable"].any(1)).sum()))
            if rt.verify:
                pred[mode + "_rdkit"], info = rt.verify(bank, descriptions)
                if info["rule"] != lock["verifier_rules"][mode]:
                    raise ValueError("RDKit ceiling coefficients changed")
                telemetry[mode]["verifier"] = info["inference"]
            draws.update(pred)
            banks[mode] = dict(groups=bank["groups"], scorable=bank["scorable"].tolist())
            hashes.update(cursors)
        record, digest = sealed(path, dict(identity=identity, predictions=draws, banks=banks,
                                          cursors=hashes, telemetry=telemetry))
    expected = {m+"_"+d for m in lock["modes"] for d in lock["ablations"]}
    if record["identity"] != identity or set(record["predictions"]) != expected:
        raise ValueError("Wrong locked prompts or comparisons")
    return record, ds["text"], dict(identity, trace_sha256=digest, cursors=record["cursors"],
                                    telemetry=record["telemetry"])


def historical(rt, sha, rows):
    """Check both prior seals, ordered prompts and named hits. No aggregate-only pairing."""
    archive = legacy.historical(rt, sha, rows)
    if rt.smoke:
        return dict(archive, **{"m8_1_" + k: [""] * len(rows) for k in M81_HITS})
    folder = rt.root / "runs" / legacy.RUN
    report = folder / "metrics.json"
    if vae.digest(report) != M81_REPORT or vae.digest(folder / "weights.json") != M81_LOCK:
        raise ValueError("Changed M8-1 weights or report")
    saved, digest = sealed(folder / "chebi_predictions.json")
    stamp = read(report)["chebi_trace"]
    expected = dict(weights_sha256=M81_LOCK, corpus="chebi",
                    prompts_sha256=digest_json([r["description"] for r in rows]))
    if stamp["trace_sha256"] != digest or saved["identity"] != expected:
        raise ValueError("Unpaired M8-1 predictions")
    refs = [r["smiles"] for r in rows]
    for key, hits in M81_HITS.items():
        values = saved["predictions"][key]
        if quick(values, refs)["exact_count"] != hits:
            raise ValueError("Wrong archived M8-1 arm: " + key)
        archive["m8_1_" + key] = values
    return archive


def expand_archive(archive, indices, count):
    """Place historical blank outcomes at their true source positions, not at the tail."""
    if not indices or sorted(set(indices)) != indices or not 0 <= indices[0] <= indices[-1] < count:
        raise ValueError("Bad historical index mapping")
    result = {}
    for key, values in archive.items():
        expanded = result[key] = [""] * count
        for i, value in zip(indices, values, strict=True):
            expanded[i] = value
    return result


def panel(rt, rows, record, index, archive=None):
    def subset(values):
        if len(values) != len(rows):
            raise ValueError("Mismatched paired denominator")
        return [values[i] for i in index]

    refs, prompts = (subset([r[k] for r in rows]) for k in ("smiles", "description"))
    pred = {k: subset(v) for k, v in record["predictions"].items()}
    stats = legacy.outcomes(rt, pred, refs)
    ceiling = {m: oracle(subset(b["groups"]), refs) for m, b in record["banks"].items()}
    paired = {}
    if archive is not None:
        contrasts = [(k, base) for k in pred for base in archive]
        contrasts.extend((k, "sft_" + k[4:]) for k in pred if k.startswith("rpo_"))
        pred.update({k: subset(v) for k, v in archive.items()})
        cache = {}
        for a, b in contrasts:
            key = tuple(pred[a]), tuple(pred[b])
            if key not in cache:
                cache[key] = compare(pred[a], pred[b], refs, prompts)
            paired[a + "_vs_" + b] = cache[key]
    return dict(count=len(index), excluded=0, generation=stats, oracle=ceiling, paired=paired)


def chebi(rt, sha):
    rt.checked(sha)
    if rt.smoke:
        rows = validation_rows(rt)
        rows.insert(1, dict(smiles="CC", description="extra long", selfies=None))
        short = [i for i in range(len(rows)) if i != 1]
        eligible384 = list(range(len(rows)))
    else:
        path = rt.root / "data/chebi20/test_rdkit.jsonl"
        if vae.digest(path) != LOCK["data/chebi20/test_rdkit.jsonl"]:
            raise ValueError("Changed ChEBI audit source")
        rows = list(vae.read_rows(path))
        short, eligible384 = (rt.indices[k] for k in ("test_len256", "test_len384"))
        if ((len(rows), len(short), len(eligible384)) != (3300, 3273, 3290)
                or rt.indices["test_rdkit"] != list(range(3300))
                or not {r["inchikey"] for r in rows} <= rt.data.deny):
            raise ValueError("Changed ChEBI denominators or firewall")
    # No reference eligibility, length or ordering signal enters search. Decode
    # ALL RDKit rows, even molecules with no encodable canonical SELFIES.
    record, text, stamp = trace(rt, sha, "chebi", [r["description"] for r in rows])
    if not rt.smoke:
        from prepare_m8_2_enum import eligible
        if short != eligible(rows, rt.data.tok, 256) or eligible384 != eligible(rows, rt.data.tok, 384):
            raise ValueError("Changed ChEBI reference length mapping")
    paired_rows = [rows[i] for i in short]
    archive = expand_archive(historical(rt, sha, paired_rows), short, len(rows))
    # Post-seal retrieval is a separate diagnostic of the frozen v4 aligner.
    # It never supplies generator or reranking features.
    _, paired_rows = vae.encode_rows(rt.data.tok, [], paired_rows, 256)
    selection = dict(test_len256=short, test_len384=eligible384, test_rdkit=list(range(len(rows))))
    result = dict(chebi_trace=stamp, oracle={}, paired={},
                  membership={k: dict(count=len(v), indices_sha256=digest_json(v)) for k, v in selection.items()},
                  historical_exact={k: quick([v[i] for i in short],
                                              [rows[i]["smiles"] for i in short])["exact_count"]
                                    for k, v in archive.items()},
                  retrieval=dict(test_len256=retrieval(text[short], rt.chemicals(paired_rows))))
    for split in ("test_len256", "test_rdkit"):
        out = panel(rt, rows, record, selection[split], archive)
        result[split] = out["generation"]
        for key in ("oracle", "paired"):
            result[key][split] = out[key]
        emit(split=split, exact={k: v["exact_count"] for k, v in result[split].items()})
    extra = sorted(set(selection["test_rdkit"]) - set(short))
    result["beyond_len256"] = {k: quick([v[i] for i in extra], [rows[i]["smiles"] for i in extra])
                               for k, v in record["predictions"].items()}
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
        raise ValueError("Changed handwritten probe count")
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
                probe_bank_hits={m: sum(r[m + "_in_bank"] for r in result) for m in MODES})


def pcdes(rt, sha):
    lock = rt.checked(sha)
    if rt.smoke:
        rows, strict, info = validation_rows(rt), [0, 1], {}
    else:
        from eval_m6_2 import external_rows
        key = "data/stage1_unlabeled/" + vae.VOCAB
        if vae.digest(rt.root / key) != LOCK[key]:
            raise ValueError("Changed PCDes eligibility vocabulary")
        data = SimpleNamespace(tok=vae.MoleculeTokenizer.load(rt.root / key))
        overlap = {k: len({r["inchikey"] for r in rt.data.rows[k]} & rt.data.deny)
                   for k in ("train_no_leak", "external")}
        rows, strict, info = external_rows(SimpleNamespace(root=rt.root, data=data, audit={"overlap": overlap}))
        if (len(rows) != 583 or len(strict) != 570 or not {r["inchikey"] for r in rows} <= rt.data.deny
                or [r["index"] for r in rows] != rt.indices["pcdes_583"]
                or [rows[i]["index"] for i in strict] != rt.indices["pcdes_570"]):
            raise ValueError("Changed PCDes denominators or firewall")
    record, text, stamp = trace(rt, sha, "pcdes", [r["description"] for r in rows])
    if not rt.smoke:
        _, rows = vae.encode_rows(rt.data.tok, [], rows, 256)
        if len(rows) != 583:
            raise ValueError("Unexpected v4 retrieval denominator")
        info["v4_oov_rows"] = sum(rt.data.tok.unk_id in r["ids"] for r in rows)
    mol = rt.chemicals(rows)
    result = dict(production=lock["production"], dual_space=lock["dual_space"],
                  rdkit_ceiling=lock["rdkit_ceiling"], retuned=False, trace=stamp, **info)
    for name, index in (("paired_disjoint", list(range(len(rows)))), ("all_disjoint", strict)):
        out = panel(rt, rows, record, index)
        result[name] = dict(out, retrieval=retrieval(text[index], mol[index]))
        emit(split=name, exact={k: v["exact_count"] for k, v in out["generation"].items()})
    return dict(result, complete=True)


@torch.no_grad()
def final(rt, sha):
    lock = rt.checked(sha)
    path = rt.folder / "metrics.json"
    if path.exists():
        raise FileExistsError("M8-2 held-out evaluation is already complete")
    start = time.monotonic()
    result = dict(weights_sha256=sha, seed=42, smoke=rt.smoke, test_previously_seen=True,
                  val_512=read(rt.folder / "validation.json"),
                  novelty_reference="train_no_leak; novelty_union also includes m7_paired_clean",
                  metrics_note="Strict canonical isomeric Exact; InChI separate. Sparse Morgan over valid pairs.",
                  paired_note="First minus second. 10k normalized-caption cluster resamples, two-sided exact "
                              "McNemar. Archived full RDKit panels used blank predictions outside len256. "
                              "M8-2 decodes every RDKit prompt independently of reference eligibility.")
    for k in ("production", "pure_single", "dual_space", "rdkit_ceiling", "source", "ablations"):
        result[k] = lock[k]
    for corpus, name, key, process in (("chebi", "chebi", "chebi_trace", chebi),
                                       ("probes", "probes", "probe_trace", handwritten),
                                       ("pcdes", "pcdes_zeroshot", "trace", pcdes)):
        rt.checked(sha)
        headroom(rt)
        dst = rt.folder / (name + ".json")
        if dst.exists() or dst.with_suffix(".sha256").exists():
            output, digest = sealed(dst)
        else:
            output, digest = sealed(dst, dict(process(rt, sha), weights_sha256=sha))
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
    vae.write_json(path, result)
    emit(complete=True, metrics_sha256=vae.digest(path), pcdes_sha256=result["pcdes_sha256"])
    return result


def smoke(root):
    from train_m8_2_rpo import smoke as train
    train(root)
    diagnostic(Experiment(root, smoke=True, diagnostic=True))
    rt = Experiment(root, smoke=True)
    sha = publish(rt)
    result = final(rt, sha)
    assert len(result["probes"]) == 8 and result["test_rdkit"]["sft_greedy"]["excluded"] == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--smoke-test", action="store_true")
    phase.add_argument("--diagnostic", action="store_true", help="Quick val_512 after SFT, before OOF")
    phase.add_argument("--validation-only", action="store_true")
    phase.add_argument("--final", metavar="WEIGHTS_SHA256")
    parser.add_argument("--no-verifier", action="store_true", help="Omit the optional frozen M7-2 ceiling")
    parser.add_argument("--workers", type=int, default=32, choices=range(1, 49))
    args = parser.parse_args()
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
                rt = Experiment(root, workers, diagnostic=args.diagnostic, ceiling=not args.no_verifier)
                if args.diagnostic:
                    diagnostic(rt)
                elif args.validation_only:
                    publish(rt)
                else:
                    final(rt, args.final)
