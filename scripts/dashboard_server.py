"""Read-only T2S training dashboard. Run with --help for connection options."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import threading


INDEX = Path(__file__).resolve().parents[1] / "dashboard" / "index.html"
ARTIFACTS = Path(r"E:\t2s_artifacts")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError, OverflowError):
        return None


def decode(raw):
    # NaNs from an unstable run must not break JSON.parse in the browser.
    return json.loads(raw, parse_float=number, parse_constant=lambda _: None)


def disk_health():
    result = {}
    for drive in ("C:", "E:"):
        try:
            total, used, free = shutil.disk_usage(drive + "\\")
            gb = free / 2**30
            result[drive] = dict(free_gb=round(gb, 2), used_pct=round(100 * used / total, 1),
                                 status="critical" if gb < 15 else "warn" if gb < 25 else "ok")
        except (OSError, ZeroDivisionError):
            result[drive] = dict(free_gb=None, used_pct=None, status="unknown")
    return result


ALIASES = {
    "exact_match": ("val_exact_512", "val_exact_256", "val_exact", "exact"),
    "morgan_fts": ("val_morgan_512", "val_morgan_256", "val_morgan", "morgan"),
    "maccs_fts": ("val_maccs_512", "val_maccs_256", "val_maccs", "maccs"),
    "validity": ("val_valid_512", "val_valid_256", "val_valid", "valid"),
    "val_mse": ("val_mse_full",),
    **{f"t2m_r@{k}": (f"r@{k}", f"recall@{k}", f"t2m_r{k}", f"val_t2m_r@{k}")
       for k in (1, 5, 10)},
    **{f"m2t_r@{k}": () for k in (1, 5, 10)},
    **{key: () for key in ("loss", "recon_loss", "inv_loss", "flow_loss", "kl_raw",
                           "mu_std", "active_dims", "lr", "global_step", "epoch",
                           "retention_exact", "retention_nll", "val_nll_256",
                           "loss_ce", "loss_anchor", "bridge_cos", "p_aug", "loss_pref", "delta_r")}
}


def metrics(row):
    """Canonical plot and comparison keys. Never use train_512 for validation."""
    values = {str(k).lower(): v for k, v in row.items()}
    for group in ("metrics", "retrieval", "t2m", "latent", "validation", "val",
                  "val_len256", "val_all", "test"):
        obj = values.get(group)
        if isinstance(obj, dict):
            values.update({k.lower(): v for k, v in obj.items()})
    result = {}
    for key, aliases in ALIASES.items():
        for field in (key, *aliases):
            if field in values and number(values[field]) is not None:
                result[key] = number(values[field])
                break
    # Retention is diagnostic only. Never alias its exact rate to validation exact.
    panel = section(row, "retention")
    for name, key in (("retention_exact", "val_exact_256"), ("retention_nll", "val_nll_256")):
        if number(panel.get(key)) is not None:
            result[name] = number(panel[key])
    return result


def summarize(report, history):
    summary = {}
    normalized = []
    for row in history:
        point = metrics(row)
        normalized.append({**row, **point})
        summary.update(point)
        if any(key in point for key in ("exact_match", "t2m_r@1", "morgan_fts")):
            summary.update(eval_epoch=row.get("epoch"), eval_phase=row.get("phase"))
    summary.update(metrics(report))
    pairs = []
    for key in ("failures", "samples"):
        examples = report.get(key)
        if isinstance(examples, list):
            pairs.extend(x for x in examples if isinstance(x, dict))
    scope = next((k for k in ("test", "val_all", "val_len256", "validation", "val")
                  if isinstance(report.get(k), dict)), None)
    return dict(history=normalized, latest=normalized[-1] if normalized else {}, summary=summary,
                samples=pairs, best_epoch=report.get("best_epoch"), scope=scope)


def m5_comparison(report):
    """Keep paired beam scores, full retrieval and best-MLP validation separate."""
    def section(*path):
        row = report
        for key in path:
            row = row.get(key)
            if not isinstance(row, dict):
                return {}
        return row

    def scores(*path):
        row = section(*path)
        result = metrics(row)
        for key in ("count", "latent_mse"):
            value = number(row.get(key))
            if value is not None:
                result[key] = value
        return result

    def weights(arm):
        row = section("beam", "val_len256", arm)
        return {key: number(row.get(key)) for key in ("lm", "align", "mbr")}

    splits = ("val_len256", "test_len256")
    return dict(
        retrieval={s: scores("retrieval", "v2", s, "full") for s in splits},
        beam={s: {v: scores("beam", s, v) for v in ("v1", "v2_fixed", "v2")} for s in splits},
        weights=dict(fixed=weights("fixed_weights"), tuned=weights("weights")),
        mlp={v: scores("mlp_" + v, "val_len256") for v in ("v1", "v2")},
    )


def section(data, *path):
    for key in path:
        data = data.get(key) if isinstance(data, dict) else None
    return data if isinstance(data, dict) else {}


def scores(data, *path):
    row = section(data, *path)
    out = metrics(row)
    for key in ("count", "exact_count"):
        if number(row.get(key)) is not None:
            out[key] = number(row[key])
    return out


def hybrid_comparison(run, report, external):
    """Keep the ChEBI headline separate from both PCDes populations and val_256."""

    def populated(rows):
        return all("exact_match" in row for row in rows.values())

    arms = ("greedy", "beam8_raw", "beam8_weighted", "beam10_raw", "beam10_weighted")
    chebi = run["chebi"] = {
        split: {arm: scores(report, split, arm) for arm in arms}
        for split in ("test_len256", "test_rdkit")
    }
    headline = chebi["test_len256"]["beam10_weighted"]
    if not headline:  # Older compact reports had only a flat summary.
        headline = scores(report, "test") or scores(report, "test_len256")
    if "exact_match" in headline:
        run.update(summary=dict(headline, loss=run["latest"].get("loss")), scope="test_len256")
    run["planned_epochs"] = run["latest"].get("planned_epochs", report.get("planned_epochs"))
    run["pcdes"] = {}
    run["complete"] = False
    if not external:
        return
    pcdes = {}
    for split in ("paired_disjoint", "all_disjoint"):
        count = scores(external, split).get("count")
        generation = {k: scores(external, split, "generation", k)
                      for k in ("m4b", "greedy", "beam10_raw", "beam10_weighted")}
        retrieval = {k: scores(external, split, "retrieval", k) for k in ("v1", "v2")}
        if count == 0 and split == "all_disjoint":
            generation, retrieval = {}, {}
        elif not count or not populated(generation):
            return
        elif count == 1:  # No non-matching retrieval candidates.
            retrieval = {}
        elif not all("t2m_r@1" in r and "m2t_r@1" in r for r in retrieval.values()):
            return
        pcdes[split] = dict(count=count, generation=generation, retrieval=retrieval)
    run["pcdes"] = pcdes
    run["complete"] = all(populated(rows) for rows in chebi.values())


def m61_validation(run, report):
    """The sealed T4 archive contains no ChEBI test or PCDes generation."""
    run.update(complete=False, summary={}, scope=None)
    if not report.get("validation_only") or report.get("prior_lineage") != "m5_v2":
        return
    run["banks"] = {
        name: {arm: scores(report, "val_512", "banks", name, arm)
               for arm in ("raw", "weighted", "oracle")}
        for name in ("prefix8", "beam10", "beam16")
    }
    headline = run["banks"]["beam10"]["weighted"]
    if headline.get("count") == 512 and "exact_match" in headline:
        run.update(scope="val_512", summary=dict(headline, loss=run["latest"].get("loss")),
                   complete=bool(report.get("complete")))


def verifier_curves(run, report, arms):
    """Compare corresponding epochs of the controls; never connect separate jobs."""
    points = {}
    for arm in arms:
        history = section(report, "training", arm).get("history")
        for row in history if isinstance(history, list) else []:
            if isinstance(row, dict) and isinstance(row.get("epoch"), int):
                point = points.setdefault(row["epoch"], {"epoch": row["epoch"]})
                for metric in ("loss", "peak_vram_mb", "pairs_per_second"):
                    point[f"{arm.removesuffix('_v2')}_{metric}"] = number(row.get(metric))
    run["verifier"] = True
    run["history"] = [points[k] for k in sorted(points)]
    run["latest"] = run["history"][-1] if points else {}


def m62_comparison(run, report, external):
    """The headline must follow the validation lock, even if an ablation wins on test."""
    arms = ("greedy", "raw", "control", "smiles_only", "neuro_symbolic", "oracle")
    selected = section(report, "production")
    run.update(complete=False, summary={}, scope=None, pcdes={}, verifier=True)
    if selected.get("arm") not in ("control", "neuro_symbolic") or selected.get("width") not in (10, 16):
        return
    run["production"] = {key: selected.get(key) for key in ("arm", "width", "b", "d")}
    run["banks"] = {width: {arm: scores(report, "val_512", width, arm) for arm in arms}
                    for width in ("beam10", "beam16")}
    verifier_curves(run, report, ("smiles_only", "neuro_symbolic"))

    def valid(rows, count):
        return all(row.get("count") == count and "exact_match" in row for row in rows.values())

    run["chebi"] = {}
    for split, count in (("test_len256", 3273), ("test_rdkit", 3300)):
        rows = {arm: scores(report, split, arm) for arm in arms}
        if not valid(rows, count):
            return
        run["chebi"][split] = rows
    run.update(scope="test_len256", summary=run["chebi"]["test_len256"][selected["arm"]])
    pcdes = {}
    for split, count in (("paired_disjoint", 583), ("all_disjoint", 570)):
        rows = {arm: scores(external, split, "generation", arm) for arm in arms}
        if not valid(rows, count):
            return
        pcdes[split] = dict(count=count, generation=rows)
    run.update(pcdes=pcdes, complete=bool(report.get("complete") and external.get("complete")))


def m7_corpus(meta):
    summary = {k: number(meta.get(k)) for k in ("paired_count", "unlabeled_count", "vocab_size")}
    summary["oov"] = number(section(meta, "oov").get("token_rate"))
    blocked = ("val", "test_rdkit", "pcdes", "retention", "train_no_leak")
    overlaps = [number(section(meta, "overlap", group).get(key))
                for group in ("paired", "unlabeled") for key in blocked]
    summary["overlaps"] = sum(overlaps) if None not in overlaps else None
    return summary


def m7_artifacts(folder, read, errors):
    """Read individual verified pulls while training, then the consolidated M7 report.

    Use a validation-only allowlist; do not inherit historical test headlines.
    A phase's optimization can finish before the selected checkpoint has been scored.
    """
    archive = read(folder / "metrics.json") or {}

    def report(name):
        filename = "manifest.json" if name == "corpus" else name + "_metrics.json"
        return section(archive, name) or read(folder / filename) or {}

    runs = {}
    corpus = report("corpus")
    if corpus:
        summary = m7_corpus(corpus)
        ok = summary["overlaps"] == 0 and all(summary[k] for k in ("paired_count", "unlabeled_count", "vocab_size"))
        runs["m7_corpus"] = dict(summarize({}, []), complete=bool(ok), summary=summary, scope="corpus")
    for name, key in (("vae", "m7_vae_large"), ("align", "m7_align_v4"),
                      ("mlp", "m7_mlp_v4"), ("hybrid", "m7_hybrid_v4")):
        data = report(name)
        if not data:
            continue
        rows = data.get("history")
        rows = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
        if name == "mlp":
            rows = [{**r, **metrics(section(r, "selection_val")), "val_mse": r.get("val_mse")} for r in rows]
        selected = data.get("best_epoch")
        run = runs[key] = summarize(dict(best_epoch=selected), rows)
        run.update(complete=bool(data.get("training_complete", data.get("complete"))),
                   planned_epochs=run["latest"].get("planned_epochs"),
                   elapsed=number(data.get("elapsed")), peak_vram_mb=number(data.get("peak_vram_mb")))
        if name == "hybrid":
            leader = section(data, "leaders", "deep")
            val = next((r for r in rows if r.get("phase") == "deep" and r.get("epoch") == selected), {})
            if val:
                run["summary"].update(metrics(val))
                run["summary"].update(metrics(dict(retention=section(leader, "retention"))))
                run["scope"] = "val_256"
            continue
        scope = "val_512" if name == "mlp" else "val_len256"
        val = section(data, scope)
        if val:
            run["scope"] = scope
            run["summary"].update(metrics(val))
        if name == "vae":
            run["summary"].update(metrics(section(data, "latent")))
        elif name == "align":
            run["backbone"] = section(data, "config", "alignment").get("text_model_name")
            run["replay_rows"] = number(data.get("online_bit_exact_rows"))
        elif number(val.get("val_mse_full")) is not None:
            run["summary"]["val_mse"] = number(val["val_mse_full"])
    evaluation = report("evaluation")
    if not evaluation:
        return runs
    hybrid_sha = report("hybrid").get("best_sha256")
    val = section(evaluation, "val_512")
    if (not evaluation.get("validation_only") or val.get("count") != 512
            or val.get("split") != "val_len256" or hybrid_sha and evaluation.get("best_sha256") != hybrid_sha):
        errors.append("m7_1/evaluation_metrics.json: validation scope or checkpoint mismatch")
        return runs

    def arm(row):
        return {**scores(row), **{k: number(row.get(k)) for k in ("inchi_exact_count", "sparse_morgan")}}

    banks = {width: {key: arm(section(val, "banks", width, key))
                     for key in ("raw", "weighted", "oracle", "scorable_oracle")}
             for width in ("prefix8", "beam10", "beam16")}
    greedy = {key: arm(section(val, key)) for key in ("greedy", "prior_dropped")}
    complete = bool(evaluation.get("complete")) and all(
        "exact_match" in row and row.get("count") == 512
        for rows in (*banks.values(), greedy) for row in rows.values())
    runs["m7_1"] = dict(summarize({}, []), summary=banks["beam10"]["weighted"], banks=banks,
                        **greedy, complete=complete, scope="val_512", validation_only=True)
    return runs


M72_ARMS = ("smiles_only_v2", "neuro_symbolic_v2")


def m72_artifacts(folder, report, read, errors):
    """Show the two locked predictions, not the best-looking test ablation."""
    if not report.get("complete"):
        return None
    digest = hashlib.sha256()
    lock = read(folder / "weights.json", digest)
    production = section(report, "production")
    single, ensemble = (section(production, key) for key in ("single", "ensemble"))
    if (not lock or report.get("weights_sha256") != digest.hexdigest()
            or section(lock, "production") != production or single.get("width") not in (10, 16)
            or any(rule.get("arm") not in ("control", *M72_ARMS) for rule in (single, ensemble))):
        errors.append("m7_2/metrics.json: weights or production mismatch")
        return None

    def panel(data, count):
        result = {}
        for key in ("production_single", "ensemble"):
            row = section(data, key)
            score = scores(row)
            hits = score.get("exact_count")
            if (score.get("count") != count or hits is None or not hits.is_integer()
                    or not 0 <= hits <= count
                    or not math.isclose(score.get("exact_match", -1.), hits/count, abs_tol=1e-6)):
                return None
            result[key] = dict(score, **{k: number(row.get(k)) for k in
                                         ("inchi_exact_count", "sparse_morgan", "fcd")})
        return result

    chebi = {split: panel(section(report, split), n) for split, n in
             (("test_len256", 3273), ("test_rdkit", 3300))}
    if not all(chebi.values()):
        errors.append("m7_2/metrics.json: missing locked scores or wrong ChEBI population")
        return None
    hits = {key: number(section(report, "probe_hits").get(key)) for key in chebi["test_len256"]}
    if any(v is None or not v.is_integer() or not 0 <= v <= 8 for v in hits.values()):
        errors.append("m7_2/metrics.json: invalid probe counts")
        return None
    rules = {label: {k: rule.get(k) for k in ("arm", "width", "b", "d")}
             for label, rule in (("single", single), ("ensemble", ensemble))}
    run = dict(summarize({}, []), summary=chebi["test_len256"]["production_single"],
               scope="test_len256", production=rules, weights_sha256=digest.hexdigest(),
               chebi=chebi, probe_hits=hits, pcdes={}, complete=False)
    verifier_curves(run, report, M72_ARMS)

    digest = hashlib.sha256()
    external = read(folder / "pcdes_zeroshot.json", digest)
    if not external or not external.get("complete"):
        return run
    if (external.get("weights_sha256") != run["weights_sha256"] or external.get("retuned")
            or report.get("pcdes_sha256", digest.hexdigest()) != digest.hexdigest()):
        errors.append("m7_2/pcdes_zeroshot.json: weights or external report mismatch")
        return run
    pcdes = {}
    for split, count in (("paired_disjoint", 583), ("all_disjoint", 570)):
        generation = panel(section(external, split, "generation"), count)
        retrieval = scores(external, split, "retrieval")
        oracle = {key: scores(external, split, "oracle", key) for key in ("single", "ensemble")}
        if (not generation or retrieval.get("count") != count
                or not all(0 <= retrieval.get(f"{d}_r@{k}", -1) <= 1 for d in ("t2m", "m2t") for k in (1, 5, 10))
                or any(row.get("count") != count or "exact_count" not in row for row in oracle.values())):
            errors.append("m7_2/pcdes_zeroshot.json: missing scores or wrong PCDes population")
            return run
        pcdes[split] = dict(count=count, generation=generation, retrieval=retrieval, oracle=oracle)
    run.update(pcdes=pcdes, complete=True)
    return run


GRPO_RUNS = ("stage8_grpo_tiered", "stage8_grpo_exact_only")
M81 = "stage8_m8_1"
M82_SFT, M82_RPO = "stage8_2_dualspace_aug", "stage8_2_rpo"
M82_TRAIN = (M82_SFT, "stage8_2_oof_A", "stage8_2_oof_B", M82_RPO)
M82 = "stage8_m8_2"


def m82_run(report, name):
    """Separate in-flight batches from completed epochs or half-epoch evaluations."""
    points = {}
    rpo = name == M82_RPO
    rows = report.get("history")
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        step = row.get("step", row.get("global_step"))
        index = number(step if rpo else row.get("epoch"))
        if index is None:
            continue
        phase = str(row.get("phase", "rpo" if rpo else "deep"))
        # A resumed log can repeat a half epoch; do not deduplicate RPO by epoch.
        while points:
            prev_phase, prev_index = next(reversed(points))
            if prev_phase != phase or prev_index < index:
                break
            points.popitem()
        points[phase, index] = dict(row, step=step, phase=phase)
    run = summarize(report, list(points.values()))
    live = section(report, "live") or section(report, "progress")
    if report.get("training_complete") or report.get("complete"):
        live = {}
    progress = dict(live, total_batches=live.get("steps", live.get("total_batches"))) if live else None
    summary = run["summary"]
    summary.update(metrics(live))
    if rpo:
        baseline = next((row for row in run["history"] if row["step"] == 0), {})
        if number(baseline.get("retention_nll")) is not None:
            summary["retention_limit"] = baseline["retention_nll"] + .15
    run.update(m82=True, rpo=rpo, scope="val_256", best_step=report.get("best_step"),
               complete=bool(report.get("training_complete") or report.get("complete")),
               phase=live.get("phase", report.get("phase", run["latest"].get("phase"))),
               planned_epochs=report.get("planned_epochs"), progress=progress)
    return run


def m82_artifacts(folder, read, errors):
    """Show sealed held-out results only when both upstream training reports match."""
    runs, digests = {}, {}
    for name in M82_TRAIN:
        digest = hashlib.sha256()
        report = read(folder / name / "metrics.json", digest)
        if report:
            runs[name] = m82_run(report, name)
            digests[name] = digest.hexdigest()
    path = folder / M82
    report = read(path / "metrics.json")
    if not report or not report.get("complete"):
        return runs

    def result(row, count):
        score = scores(row)
        hits = score.get("exact_count")
        if (score.get("count") != count or hits is None or not hits.is_integer()
                or not 0 <= hits <= count or not math.isclose(score.get("exact_match", -1), hits/count, abs_tol=1e-6)):
            raise ValueError("wrong population or exact count")
        return score

    try:
        seal, val_hash, pc_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        lock = read(path / "weights.json", seal)
        val = read(path / "validation.json", val_hash)
        external = read(path / "pcdes_zeroshot.json", pc_hash)
        modes = {"sft": M82_SFT, "rpo": M82_RPO}
        if (not lock or not val or not external or not external.get("complete")
                or external.get("retuned") is not False
                or (path / "weights.lock.sha256").read_text(encoding="ascii").strip() != seal.hexdigest()
                or report.get("weights_sha256") != seal.hexdigest()
                or external.get("weights_sha256") != seal.hexdigest()
                or report.get("pcdes_sha256") != pc_hash.hexdigest()
                or lock.get("validation_sha256") != val_hash.hexdigest()
                or any(name not in runs or not runs[name]["complete"]
                       or section(lock, "source", "reports").get(k) != digests[name] for k, name in modes.items())):
            raise ValueError("weights, training, validation or external report mismatch")
        pure = ("greedy", "raw10", "raw16", "aug16", "marginal")
        decoders = [*pure, "space"]
        if lock.get("rdkit_ceiling"):
            decoders.append("rdkit")
        if "sft_marginal_scaled" in section(val, "generation"):
            decoders.append("marginal_scaled")  # diagnostic only, not a production candidate
        keys = {mode+"_"+decoder for mode in modes for decoder in decoders}
        keys.update(("sft_dropped_greedy", "sft_dropped_raw16"))
        panel = {k: result(section(val, "generation", k), 512) for k in sorted(keys)}
        locked = {}
        for track, choices in (("production", pure), ("dual_space", ("space",)), ("rdkit_ceiling", ("rdkit",))):
            rule = section(lock, track)
            if track == "rdkit_ceiling" and not rule:
                continue
            if (rule.get("model") not in modes or rule.get("decoder") not in choices
                    or section(report, track) != rule or section(external, track) != rule):
                raise ValueError("invalid locked track")
            key = rule["model"] + "_" + rule["decoder"]
            held = {split: result(section(report, split, key), n)
                    for split, n in (("test_len256", 3273), ("test_rdkit", 3300))}
            for split, n in (("paired_disjoint", 583), ("all_disjoint", 570)):
                held[split] = result(section(external, split, "generation", key), n)
            hits = number(section(report, "probe_hits").get(key))
            if hits is None or not hits.is_integer() or not 0 <= hits <= 8:
                raise ValueError("invalid probe count")
            locked[track] = dict(held, key=key, probe_hits=hits)
    except (OSError, ValueError) as exc:
        errors.append(f"m8_2/metrics.json: {exc}")
        return runs
    runs[M82] = dict(summarize({}, []), complete=True, locked=locked, val_512=panel,
                     weights_sha256=seal.hexdigest(), scope="test_len256",
                     summary=locked["production"]["test_len256"])
    return runs


def grpo_run(report):
    """Rollout validity/Exact are not validation scores. Preserve the SFT step 0."""
    rows = report.get("history")
    points = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        step = row.get("step", row.get("global_step"))
        if not isinstance(step, int) or step < 0:
            continue
        # A resumed append-only log may replay steps after the saved checkpoint.
        while points and next(reversed(points)) >= step:
            points.popitem()
        points[step] = dict(row, step=step)
    run = summarize({}, list(points.values()))
    summary = run["summary"]
    summary.pop("validity", None)
    for row in run["history"]:
        row["validity"] = number(points[row["step"]].get("validity"))
        for key in ("reward_total", "r_space", "r_tanimoto", "r_comp", "r_stereo", "r_exact",
                    "pg_loss", "kl", "entropy", "clip_frac", "active_group_frac", "peak_vram_mb",
                    "elapsed", "seconds_per_step"):
            if number(row.get(key)) is not None:
                summary[key] = number(row[key])
        if number(row.get("val_exact_256")) is not None:
            summary["eval_step"] = row["step"]
            if number(row.get("val_valid_256")) is not None:
                summary["validity"] = number(row["val_valid_256"])
        if number(row.get("retention_nll")) is not None and row["step"] == 0:
            summary["retention_limit"] = row["retention_nll"] + .15
    run.update(grpo=True, scope="val_256", total_steps=report.get("total_steps"),
               best_step=report.get("best_step", run["latest"].get("best_step")),
               complete=report.get("status") == "completed" or bool(report.get("complete")))
    return run


def m81_artifacts(folder, read, errors):
    """Display locked scores only for matching training reports and PCDes seal."""
    runs, digests = {}, {}
    for name in GRPO_RUNS:
        digest = hashlib.sha256()
        train = read(folder / name / "metrics.json", digest)
        if train:
            runs[name] = grpo_run(train)
            digests[name.removeprefix("stage8_grpo_")] = digest.hexdigest()
    report = read(folder / M81 / "metrics.json")
    if not report or not report.get("complete"):
        return runs
    seal, external = hashlib.sha256(), hashlib.sha256()
    lock = read(folder / M81 / "weights.json", seal)
    pcdes = read(folder / M81 / "pcdes_zeroshot.json", external)
    rule = section(report, "production")
    model, decoder = rule.get("model"), rule.get("decoder")
    modes = ("tiered", "exact_only")
    choices = ("greedy", "raw5", "raw10", "raw16", "space")
    if (model not in modes or decoder not in choices or not lock or not pcdes
            or section(lock, "production") != rule or section(pcdes, "production") != rule
            or report.get("weights_sha256") != seal.hexdigest()
            or any(section(lock, "source", "reports").get(k) != digests.get(k) or k not in digests for k in modes)
            or not pcdes.get("complete") or pcdes.get("retuned") is not False
            or pcdes.get("weights_sha256") != seal.hexdigest() or report.get("pcdes_sha256") != external.hexdigest()):
        errors.append("m8_1/metrics.json: weights, training or external report mismatch")
        return runs
    key = f"{model}_{decoder}"

    def result(row, count):
        score = scores(row)
        hits = score.get("exact_count")
        if (score.get("count") != count or hits is None or not hits.is_integer()
                or not 0 <= hits <= count or not math.isclose(score.get("exact_match", -1), hits/count, abs_tol=1e-6)):
            raise ValueError("wrong population or exact count")
        return dict(score, inchi_exact_count=number(row.get("inchi_exact_count")))

    try:
        val = {mode: {d: result(section(report, "val_512", "generation", f"{mode}_{d}"), 512)
                      for d in choices} for mode in ("sft", *modes)}
        for mode in val:
            val[mode]["oracle"] = result(section(report, "val_512", "oracle", mode), 512)
        locked = {split: result(section(report, split, key), n)
                  for split, n in (("test_len256", 3273), ("test_rdkit", 3300))}
        for split, n in (("paired_disjoint", 583), ("all_disjoint", 570)):
            locked[split] = result(section(pcdes, split, "generation", key), n)
    except ValueError as exc:
        errors.append(f"m8_1/metrics.json: {exc}")
        return runs
    runs[M81] = dict(summarize({}, []), complete=True, production=rule, val_512=val, locked=locked,
                     weights_sha256=seal.hexdigest(), scope="test_len256", summary=locked["test_len256"])
    return runs


M9_CORPUS, M9_VAE, M9_ALIGN = "stage9_corpus", "stage9_vae_xl", "stage9_align_v5"
M9_FILES = {M9_CORPUS: "manifest.json", M9_VAE: "vae_metrics.json", M9_ALIGN: "align_metrics.json"}
M9_PANELS = ("val_len256", "val_len384", "retention_m9")


def m9_run(name, report):
    """Use only native-384 validation for headlines; preserve the 256 and retention panels."""
    if name == M9_CORPUS:
        summary = {k: number(report.get(k)) for k in
                   ("paired_count", "natural_count", "iupac_count", "unlabeled_count")}
        overlaps = [number(section(report, "overlap", group).get(k))
                    for group in ("paired", "unlabeled") for k in ("inchikeys", "connectivity", "cids")]
        summary["overlaps"] = sum(overlaps) if None not in overlaps else None
        clean = all(v == 0 for v in overlaps) and summary["paired_count"] and summary["unlabeled_count"]
        return dict(summarize({}, []), summary=summary, complete=bool(report.get("complete") and clean),
                    m9key=name, scope="corpus")

    def point(row):
        # Do not let generic metrics() flatten val_len256 or test over val_len384.
        kept = {k: row[k] for k in ("epoch", "phase", "phase_epoch", "planned_epochs", "global_step",
                                     "loss", "recon_loss", "inv_loss", "kl_raw", "active_dims", "mu_std",
                                     "loss_base", "loss_rank", "lr", "lr_text", "lr_proj", "peak_vram_mb",
                                     "gradient_checkpointing", "batch", "batches", "total_batches", "seconds") if k in row}
        for key in M9_PANELS:
            panel = scores(row, key)
            if panel:
                kept[key] = panel
        for field, value in metrics(section(row, "latent")).items():
            kept.setdefault(field, value)
        kept.update(metrics(section(row, "val_len384")))
        return kept

    rows = report.get("history")
    epochs = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or number(row.get("epoch")) is None or row.get("run", name) != name:
            continue
        epochs[str(row.get("phase", "")), number(row["epoch"])] = point(row)
    history = list(epochs.values())
    latest = history[-1] if history else {}
    complete = bool(report.get("training_complete") or report.get("complete"))
    progress = {} if complete else point(section(report, "progress"))
    if progress:
        progress["total_batches"] = progress.get("total_batches", progress.get("batches"))
    summary, panels = {}, {}
    for row in [*history, point(report), progress]:
        panels.update({key: row[key] for key in M9_PANELS if key in row})
        summary.update({k: v for k, v in row.items() if k not in M9_PANELS and number(v) is not None})
    alignment = section(report, "config", "alignment") if name == M9_ALIGN else {}
    return dict(m9key=name, history=history, latest=latest, summary=summary, panels=panels, samples=[],
                backbone=alignment.get("text_model_name"), revision=alignment.get("text_model_revision"),
                complete=complete, scope="val_len384", phase=(progress or latest).get("phase"),
                progress=progress or None, planned_epochs=(progress or latest).get("planned_epochs"),
                best_epoch=report.get("best_epoch") or section(report, "winner").get("epoch"))


def m9_archive(folder, runs, read, errors):
    """Expose held-out aggregates only from a finished, locally verified pull."""
    reports, hashes = {}, {}
    for name in (*M9_FILES.values(), "eval_m9_1.json"):
        digest = hashlib.sha256()
        report = read(folder / name, digest)
        if report:
            reports[name], hashes[name] = report, digest.hexdigest()
    for stage, name in M9_FILES.items():
        if name in reports:
            runs[stage] = m9_run(stage, reports[name])
    final = reports.get("eval_m9_1.json")
    if not final:
        return None

    # SHA256SUMS is published last. Rehash the four small JSONs on refresh,
    # not the model files already verified by pull_m9_1.sh.
    try:
        sums = (folder / "SHA256SUMS").read_text(encoding="ascii")
        sealed = {name: digest for digest, name in re.findall(r"^([0-9a-f]{64})  (\S+)$", sums, re.M)}
        if (not all(runs.get(stage, {}).get("complete") for stage in M9_FILES)
                or final.get("complete") is not True or final.get("smoke") is not False
                or final.get("retuned") is not False
                or any(sealed.get(name) != digest for name, digest in hashes.items())
                or any(final.get(Path(name).stem + "_sha256") != hashes[name] for name in M9_FILES.values())
                or any(final.get(key) != sealed[name] for key, name in (
                    ("vae_sha256", "vae_xl_best.pt"), ("align_sha256", "align_v5_best.pt"),
                    ("stats_sha256", "latent_stats.pt")))
                or section(reports["manifest.json"], "sha256").get("vocab_selfies_m9.json")
                != sealed["vocab_selfies_m9.json"]):
            raise ValueError("评估报告与本地归档不一致")
        counts = section(reports["manifest.json"], "split_counts")
        cache = section(final, "text_cache")
        if (not section(cache, "dims").get("e_text") or not section(cache, "counts")
                or cache.get("online_bit_exact_rows") != counts.get("val_len384")):
            raise ValueError("文本缓存未通过验证")
        for split in ("val_len256", "val_len384", "test_len256", "test_len384", "pcdes_583", "pcdes_570"):
            groups = ("retrieval",) if split == "pcdes_583" else ("retrieval", "reconstruction")
            if not counts.get(split) or any(section(final, g, split).get("count") != counts[split] for g in groups):
                raise ValueError("评估样本数与语料清单不一致")
    except (KeyError, OSError, ValueError) as exc:
        errors.append(f"m9_1/eval_m9_1.json: {exc}")
        return None
    return {k: section(final, k) for k in ("reconstruction", "retrieval", "comparison_m7_2_v4", "text_cache")}


M92_TRAIN = ("stage9_2_dualspace_large", "stage9_2_oof_A", "stage9_2_oof_B")
M92_VER, M92_EVAL = "stage9_verifier_v3", "stage9_m9_2"
M92_FILES = {key: key + "/metrics.json" for key in M92_TRAIN}
M92_ARMS = ("neuro_symbolic_v3", "smiles_only_v3")
M92_FILES.update({M92_VER + "_" + arm: M92_VER + "/" + arm + "/metrics.json" for arm in M92_ARMS})
M92_FILES[M92_EVAL] = M92_EVAL + "/status.json"
M92_TRACKS = {"pure": "纯生成", "space": "空间重排", "neuro": "神经符号", "smiles": "仅 SMILES"}
M92_COUNTS = {"test_len256": 3273, "test_rdkit": 3300, "pcdes_583": 583, "pcdes_570": 570}


def m92_point(row):
    point = {k: number(row[k]) for k in (
        "epoch", "batch", "steps", "global_step", "seconds", "loss", "loss_ce", "loss_anchor",
        "bridge_cos", "val_exact_256", "val_morgan_256", "planned_epochs", "list_loss", "pair_loss") if k in row}
    if row.get("phase"):
        point["phase"] = row["phase"]
    for panel in ("retention_m7", "retention_m9"):
        nll = number(section(row, "retention", panel).get("nll", row.get(panel + "_nll")))
        if nll is not None:
            point[panel + "_nll"] = nll
    return point


def m92_summary(key, report):
    """Small progress-only view; never send captions, beam rows or optimizer state."""
    if key == M92_EVAL:
        result = {k: report.get(k) for k in ("phase", "decoder", "weights_sha256", "complete", "smoke")}
        if report.get("complete") is True:
            result["scores"] = {k: {arm: number(section(report, "scores", k).get(arm))
                                    for arm in M92_TRACKS} for k in M92_COUNTS}
        return result
    rows = [m92_point(r) for r in report.get("history") or [] if isinstance(r, dict)]
    last = section(report, "live") or section(report, "progress") or (rows[-1] if rows else report)
    result = m92_point(last)
    result.update(complete=report.get("training_complete", report.get("complete", False)),
                  best_epoch=report.get("best_epoch"),
                  history=rows, elapsed=number(report.get("elapsed")), phase=last.get("phase", report.get("phase")),
                  per_fold=number(section(report, "config", "oof").get("per_fold")),
                  planned_epochs=report.get("planned_epochs") or last.get("planned_epochs")
                  or section(report, "config").get("epochs"))
    for row in reversed(rows):
        if row.get("val_exact_256") is not None:
            result.update(exact=row["val_exact_256"], val_epoch=row.get("epoch"), val_phase=row.get("phase"))
            break
    return result


def m92_archive(folder, read, errors):
    """Validate pull_m9_2.sh's inventory and lock; never load any prediction traces."""
    if not (folder / "SHA256SUMS").is_file():
        return {}

    def verified(name):
        digest = hashlib.sha256()
        report = read(folder / "runs" / name, digest)
        if not report or pins.get("runs/" + name) != digest.hexdigest():
            raise ValueError("unverified report: " + name)
        return report

    try:
        lines = (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines()
        pins = {path: h for h, path in (line.split() for line in lines)}
        reports = {key: m92_summary(key, verified(name)) for key, name in M92_FILES.items()}
        final = verified(M92_EVAL + "/metrics.json")
        weights = verified(M92_EVAL + "/weights.json")
        status = reports[M92_EVAL]
        if (final.get("complete") is not True or section(weights, "source").get("smoke") is not False
                or not all(r.get("complete") for r in reports.values()) or not locked_result(status)
                or final.get("weights_sha256") != status["weights_sha256"]
                or pins["runs/" + M92_EVAL + "/weights.json"] != status["weights_sha256"]
                or any(section(final, panel).get("count") != n for panel, n in M92_COUNTS.items())
                or any(section(final, panel, "generation", arm).get("exact_match") != status["scores"][panel][arm]
                       for panel in M92_COUNTS for arm in M92_TRACKS)):
            raise ValueError("终评与封存清单不一致")
        status["details"] = {}
        for arm in M92_TRACKS:
            row = section(final, "test_len256", "generation", arm)
            status["details"][arm] = dict(
                inchi=number(row.get("inchi_exact")), morgan=number(row.get("morgan_fts")),
                fcd=number(row.get("fcd")), full_fcd=number(section(final, "test_rdkit", "generation", arm).get("fcd")),
                oracle=number(section(final, "test_len256", "oracle16").get("exact_match")),
                recall=number(section(final, "retrieval", "pcdes_570").get("t2m_r@1")))
        return reports
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"m9_2: {exc}")
        return {}


def load_artifacts(root):
    root = Path(root)
    runs, errors = {}, []

    def read(path, digest=None):
        try:
            raw = path.read_bytes()
            if digest is not None:
                digest.update(raw)
            obj = decode(raw)
            if not isinstance(obj, dict):
                raise ValueError("expected a JSON object")
            return obj
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            errors.append(f"{path.parent.name}/{path.name}: {exc}")
            return None

    stats = read(root / "m0/data_stats.json")
    diag = read(root / "m1_v2/v1_diag.json")
    for path in sorted(root.glob("*/metrics.json")):
        name = path.parent.name
        if name == "m7_1":
            continue
        digest = hashlib.sha256() if name == "m5_hybrid" else None
        report = read(path, digest)
        if report is None:
            continue
        if name == "m7_2":
            result = m72_artifacts(path.parent, report, read, errors)
            if result:
                runs[name] = result
            continue
        training = section(report, "hybrid") if name == "m6_1" else report
        rows = training.get("history", training.get("epoch_history", []))
        history = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
        run = summarize(training, history)
        run["complete"] = not ("bests" in report and "best_sha256" not in report)
        if name == "m5_align":
            comparison = run["m5"] = m5_comparison(report)
            # The aligner also writes metrics.json before the paired evaluation.
            run["complete"] = (
                all("t2m_r@1" in r for r in comparison["retrieval"].values())
                and all("exact_match" in r for split in comparison["beam"].values() for r in split.values())
                and all("latent_mse" in r for r in comparison["mlp"].values())
            )
            val = comparison["retrieval"]["val_len256"]
            if val:
                run["summary"].update(val)
                run["scope"] = "val_len256"
        elif name == "m5_hybrid":
            pcdes = read(path.with_name("pcdes_zeroshot.json"))
            if pcdes and pcdes.get("best_sha256") != report.get("best_sha256"):
                errors.append("m5_hybrid/pcdes_zeroshot.json: checkpoint mismatch")
                pcdes = None
            elif pcdes and "metrics_sha256" in pcdes and pcdes["metrics_sha256"] != digest.hexdigest():
                errors.append("m5_hybrid/pcdes_zeroshot.json: metrics mismatch")
                pcdes = None
            hybrid_comparison(run, report, pcdes)
        elif name == "m6_1":
            m61_validation(run, report)
        elif name == "m6_2":
            pcdes = read(path.with_name("pcdes_zeroshot.json"))
            locked = report.get("weights_sha256")
            weights = path.with_name("weights.json")
            digest = hashlib.sha256()
            if weights.exists() and (not read(weights, digest) or digest.hexdigest() != locked):
                errors.append("m6_2/metrics.json: weights mismatch")
                continue
            if pcdes and (not locked or pcdes.get("weights_sha256") != locked):
                errors.append("m6_2/pcdes_zeroshot.json: weights mismatch")
                pcdes = None
            m62_comparison(run, report, pcdes)
        runs[name] = run
    # pull_artifacts.sh places the v1 diagnostic beside v2, not in the v1 folder.
    if diag and "m1" in runs:
        for key, value in metrics({"latent": diag.get("latent")}).items():
            runs["m1"]["summary"].setdefault(key, value)
    runs.update(m7_artifacts(root / "m7_1", read, errors))
    runs.update(m81_artifacts(root / "m8_1" / "runs", read, errors))
    runs.update(m82_artifacts(root / "m8_2" / "runs", read, errors))
    evaluation = m9_archive(root / "m9_1", runs, read, errors)
    m92 = m92_archive(root / "m9_2", read, errors)
    m93 = m93_archive(root / "m9_3", read, errors)
    return dict(m0=stats, runs=runs, v1_diag=diag, errors=errors, m7_version=2, m9_eval=evaluation, m92=m92, m93=m93)


PROGRESS = re.compile(r"\bepoch=(\d+)(?:/(?P<epochs>\d+))?\s+batch=(?P<batch>\d+)/(?P<steps>\d+)")
HYBRID_PHASE = re.compile(r"\bphase=(broad|deep|hard)\b")
FIELD = re.compile(r"([\w@]+)=([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")
PHASE = re.compile(r"\bPhase\s+([AB])(?:\s*:\s*(\d+)\s+epochs)?", re.I)


def parse_log(lines, phase=None):
    """Keep phase-local epoch numbering; separate partial batches from history."""
    history, final, extra = [], {}, {}
    progress = planned = held_out = m9key = m92key = None
    for line in lines.splitlines() if isinstance(lines, str) else lines:
        if not isinstance(line, str):
            continue
        line = line.strip()
        if line.startswith("[") and "m92_" in line:
            header = re.search(r"\] (m92_\w+) revision=", line)
            if header and header[1] in M92_JOBS:
                m92key = M92_JOBS[header[1]]
                history, final, extra = [], {}, {}
                phase = planned = progress = None
                continue
        if line.startswith("{"):
            try:
                row = decode(line)
            except ValueError:
                continue  # e.g. grep saw a partially written line
            if not isinstance(row, dict):
                continue
            # m92_suite multiplexes both folds, both verifier arms and evaluation.
            # A beam record has no run name, and its "batch" is a chunk size.
            key = m92_key(row)
            if key and key != m92key:
                m92key = key
                history, final, extra = [], {}, {}
                phase = planned = progress = None
            if key == M92_EVAL and row.get("decoder"):
                extra = dict(decoder=row["decoder"], count=number(row.get("count")))
            if key in M92_TRAIN and "steps_per_epoch" in row:
                extra.clear()
            # The m9_1 tmux session runs both trainers sequentially.
            if row.get("run") in (*M9_FILES, "stage9_m9_1") and row["run"] != m9key:
                m9key = row["run"]
                history, final, extra = [], {}, {}
                phase = planned = progress = None
            if m9key == M9_CORPUS and "paired_count" in row:
                final = row
                continue
            # m82_suite appends the SFT diagnostic, both folds, RPO and evaluation
            # to one log. A stale validation decoder must not mask fold mining.
            if row.get("run") in M82_TRAIN:
                for field in ("split", "decoder", "beam", "decoded", "count"):
                    extra.pop(field, None)
            if row.get("held_out") in ("A", "B") and row.get("held_out") != held_out:
                held_out = row["held_out"]
                for field in ("beam", "decoded", "count"):
                    extra.pop(field, None)
            if row.get("arm") in ("smiles_only", "neuro_symbolic", *M72_ARMS):
                row.setdefault("phase", row["arm"])
            if row.get("phase") and row["phase"] != phase:
                phase, planned, progress = row["phase"], None, None
            planned = row.get("planned_epochs", planned)
            total = row.get("steps", row.get("total_batches", row.get("batches")))
            epoch_row = row.get("run") in (*M82_TRAIN, *M92_TRAIN) and ("samples" in row or "val_exact_256" in row)
            if "batch" in row and number(total) and not epoch_row:
                progress = dict(row, phase=phase, total_batches=total)
                continue
            if "paired_unique" in row or "unlabeled_unique" in row:
                for key in ("paired", "unlabeled"):
                    if key + "_unique" in row:
                        extra[key + "_count"] = number(row[key + "_unique"])
                continue
            manifest = section(row, "corpus") or section(row, "reused")
            if "paired_count" in manifest:
                extra.update(m7_corpus(manifest))
                continue
            if row.get("beam") and row.get("decoded") is not None:
                extra.update({k: number(row.get(k)) for k in ("beam", "decoded", "count")})
                extra["beam_seconds"] = number(row.get("seconds"))
                if m92key:
                    progress = None
                continue
            if row.get("split") and str(row.get("decoder", "")).startswith(("sft_", "rpo_")):
                extra.update(split=row["split"], decoder=row["decoder"])
                continue
            if row.get("model") in ("sft", "tiered", "exact_only", "rpo") and row.get("decoder"):
                extra.update({k: row.get(k) for k in ("split", "model", "decoder")})
                continue
            if row.get("run") == "stage7_m7_1":
                hits = number(section(row, "val_512", "beam10").get("weighted"))
                if hits is not None:
                    extra.update(exact_count=hits, exact_match=hits/512)
                continue
            if "best_epoch" in row:
                final.update(best_epoch=row["best_epoch"])
            if "best" in row and section(row, "best").get("epoch"):
                final.update(best_epoch=row["best"]["epoch"])
            if "candidate" in row and "val" in row and phase == "mlp_baseline":
                target = next((r for r in history if r.get("epoch") == row["candidate"]), None)
                if target:
                    target.update({k: v for k, v in metrics(section(row, "val")).items() if k != "val_mse"})
                continue
            if row.get("best_epoch") and "val_512" in row and phase == "mlp_baseline":
                final.update(metrics(section(row, "val_512")))
                continue
            if "completed_steps" in row or (isinstance(row.get("leaders"), dict) and "epoch" not in row):
                leader = section(row, "leaders", "deep") or section(row, "leaders", "hard")
                if leader:
                    final.update(best_epoch=leader.get("epoch"))
                    extra.update(metrics(dict(retention=section(leader, "retention"))))
                progress = None
                continue
            if "val_len256" in row and "epoch" not in row:
                final.update(row)
                progress = None
                continue
            if "epoch" in row or "global_step" in row or "step" in row:
                if phase:
                    row.setdefault("phase", phase)
                if str(row.get("run")).startswith("stage7_") and isinstance(row.get("epoch"), int):
                    # The stage log is append-only across --auto-resume. An
                    # interruption after emit but before save can repeat an epoch.
                    while (history and history[-1].get("run") == row["run"]
                           and history[-1].get("phase") == phase and isinstance(history[-1].get("epoch"), int)
                           and history[-1]["epoch"] >= row["epoch"]):
                        history.pop()
                history.append(row)
                progress = None
            elif metrics(row) or "failures" in row or isinstance(row.get("samples"), list):
                final.update(row)
                progress = None
            continue
        header = PHASE.search(line)
        if header:
            phase, progress = header[1].upper(), None
            planned = int(header[2]) if header[2] else None
        batch = PROGRESS.search(line)
        if batch:
            # The shared alignment loop prints phase-local text after a richer
            # JSON event containing the global epoch and optimizer step.
            if (m9key == M9_ALIGN and progress and progress.get("run") == m9key
                    and progress.get("batch") == int(batch["batch"])):
                continue
            label = HYBRID_PHASE.search(line)
            if label and label[1] != phase:
                phase, planned = label[1], None
            progress = {k: number(v) for k, v in FIELD.findall(line)}
            if batch["epochs"]:
                planned = int(batch["epochs"])
            progress.update(epoch=int(batch[1]), batch=int(batch["batch"]), total_batches=int(batch["steps"]),
                            phase=phase)
    if m9key == M9_CORPUS:
        return dict(m9_run(m9key, final), phase=final.get("phase"), planned_epochs=None, progress=None)
    if m9key in (M9_VAE, M9_ALIGN):
        return m9_run(m9key, dict(final, history=history, progress=progress))
    run = dict(**summarize(final, history), phase=phase, planned_epochs=planned, progress=progress)
    if m9key:
        run["m9key"] = m9key
    if m92key:
        run["m92key"] = m92key
    if held_out:
        run["held_out"] = held_out
    run["summary"].update(extra)
    return run


# One line across Windows -> WSL. Prefer the newest tmux-backed log, falling
# back to the most recent finished log. Nothing is written on the remote host.
ROOTS = {
    "a800": "root=${WORK_ROOT:-/root/autodl-tmp/t2s_work};",
    "colab": " ".join(line.strip() for line in r"""
root=${WORK_ROOT:-/content/t2s_work};
if [ ! -d "$root" ] && [ -z "$WORK_ROOT" ] && [ -d /content/drive/MyDrive ]; then
  root=/content/drive/MyDrive/T2S-Text2Smiles;
fi;
""".splitlines()),
}
SCAN = " ".join(line.strip() for line in r"""
echo __GPU__;
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits || exit 1;
echo __TMUX__; tmux ls 2>/dev/null || true;
echo __LOGS__;
stat -c '%Y %s %n' "$root"/logs/*.log 2>/dev/null | sort -nr;
log=; newest=;
for f in "$root"/logs/*.log; do
  [ -f "$f" ] || continue;
  if [ -z "$newest" ] || [ "$f" -nt "$newest" ]; then newest=$f; fi;
  s=${f##*/};
  if tmux has-session -t "=${s%.log}" 2>/dev/null && { [ -z "$log" ] || [ "$f" -nt "$log" ]; }; then log=$f; fi;
done;
log=${log:-$newest};
if [ "${log##*/}" = m7_pipeline.log ]; then
  stage=;
  for name in m7_vae_large m7_align_v4 m7_mlp_v4 m7_hybrid_v4 m7_eval; do
    prefix="$root/logs/$name";
    if [ -f "$prefix.log" ] && [ -f "$prefix.exit" ] && { [ -z "$stage" ] || [ "$prefix.exit" -nt "$stage.exit" ]; }; then stage=$prefix; fi;
  done;
  if [ -n "$stage" ]; then log="$stage.log"; fi;
fi;
echo __ACTIVE__; echo "$log";
echo __ROWS__; if [ -n "$log" ]; then grep -E '^\{|^Phase [AB]:' "$log" || true; fi;
echo; echo __TAIL__; if [ -n "$log" ]; then tail -n 35 "$log"; fi;
echo; echo __CHECKPOINTS__; ls -lh "$root"/checkpoints/*/* 2>/dev/null || true
""".splitlines())
REMOTE = ROOTS["colab"] + " " + SCAN  # Used by monitor_colab.py and colab_job.sh.
# Two small atomic reports restore both training curves even when tmux switches
# to evaluation or a resumed job replaces its stdout log. No held-out files.
GRPO_SCAN = "".join(f'; echo; echo __{name}__; cat "$root/runs/{name}/metrics.json" 2>/dev/null || true'
                    for name in GRPO_RUNS)
# Never request held-out rows, beam banks or predictions. The sole decoding
# cursor contains chunk offsets/digests; only consider non-val cursors after seal.
M82_SCAN = "".join(f'; echo; echo __{name}__; cat "$root/runs/{name}/metrics.json" 2>/dev/null || true'
                   for name in M82_TRAIN)
M82_SCAN += " ".join(line.strip() for line in r"""
; d="$root/runs/stage8_m8_2";
echo; echo __M82_DIAG__;
if [ -s "$d/diagnostic.json" ] && [ -s "$d/diagnostic.sha256" ] &&
   [ "$(sha256sum "$d/diagnostic.json" | cut -d' ' -f1)" = "$(cat "$d/diagnostic.sha256")" ]; then
  cat "$d/diagnostic.json";
fi;
if [ -s "$d/weights.json" ] && [ -s "$d/weights.lock.sha256" ] &&
   [ "$(sha256sum "$d/weights.json" | cut -d' ' -f1)" = "$(cat "$d/weights.lock.sha256")" ]; then
  echo; echo __M82_SEAL__; cat "$d/weights.lock.sha256";
  echo; echo __M82_LOCK__; cat "$d/weights.json";
  echo; echo __M82_VAL__; cat "$d/validation.json" 2>/dev/null || true;
  cursor=$(ls -t "$d"/*.progress.json 2>/dev/null | head -1);
else
  cursor=$(ls -t "$d"/val_*.progress.json 2>/dev/null | head -1);
fi;
echo; echo __M82_CURSOR__;
if [ -n "$cursor" ]; then cat "$cursor"; fi
""".splitlines())


def m82_remote(sections, run):
    def read(key):
        try:
            obj = decode(sections.get(key) or "{}")
        except ValueError:
            return {}
        return obj if isinstance(obj, dict) else {}

    stages = {}
    for name in M82_TRAIN:
        report = read(name)
        if report:
            stages[name] = m82_run(report, name)

    # parse_remote strips line endings; training and validation JSON writers
    # terminate each atomic report with one LF. Only publish a matched lock.
    def digest(key):
        return hashlib.sha256((sections.get(key, "") + "\n").encode()).hexdigest()

    diag = section(read("M82_DIAG"), "generation")
    seal, lock = sections.get("M82_SEAL"), read("M82_LOCK")
    if (seal and seal == digest("M82_LOCK") and lock.get("validation_sha256") == digest("M82_VAL")
            and all(stages.get(name, {}).get("complete")
                    and section(lock, "source", "reports").get(k) == digest(name)
                    for k, name in (("sft", M82_SFT), ("rpo", M82_RPO)))):
        diag = section(read("M82_VAL"), "generation")
    else:
        seal = None
    cursor = read("M82_CURSOR")
    setup, parts = section(cursor, "setup"), cursor.get("parts")
    identity = section(setup, "identity")
    progress = {}
    authorized = identity.get("split") == "val" or (seal and identity.get("lock") == seal)
    if authorized and isinstance(parts, list) and parts and isinstance(parts[-1], dict):
        progress = dict(split=identity.get("split"), decoder=identity.get("key"),
                        decoded=number(parts[-1].get("end")), count=number(setup.get("count")))
    if diag or progress:
        panel = {k: scores(v) for k, v in diag.items() if isinstance(v, dict) and v.get("count") == 512}
        stages[M82] = dict(summarize({}, []), val_512=panel, summary=progress,
                           weights_sha256=seal, complete=False)

    job = run["name"]
    if not (job.startswith("m82_") or job in (*M82_TRAIN, M82)):
        return stages
    key = {"m82_sft": M82_SFT, "m82_rpo": M82_RPO}.get(job, job)
    if key not in M82_TRAIN:
        fallback = run["latest"].get("run")
        if fallback not in M82_TRAIN or run["summary"].get("decoder") or job == M82 or seal:
            fallback = M82
        key = next((k for k in M82_TRAIN if k in stages and not stages[k]["complete"]),
                   fallback if job != "m82_enum" else job)
    run["m82key"] = key
    if key in M82_TRAIN:
        summary = run["summary"]
        run.update(stages.get(key) or m82_run(run, key))
        if "_oof_" in key and summary.get("beam") and summary.get("decoded"):
            run["summary"].update({k: summary[k] for k in ("beam", "decoded", "count")})
    elif key == M82:
        summary = run["summary"]
        run.update(stages.get(key) or summarize({}, []))
        if not run["summary"]:
            run["summary"] = summary
    return stages


M93_EVAL = "stage9_m9_3"
M93_TRAIN = ("stage9_3_align_pcdes", "stage9_3_dualspace_pcdes", "stage9_3_oof_A", "stage9_3_oof_B")
M93_FILES = {key:key+"/metrics.json" for key in M93_TRAIN}
M93_FILES.update({f"stage9_3_{arm}":f"stage9_3_verifier_pcdes/{arm}_pcdes/metrics.json"
                  for arm in ("neuro_symbolic", "smiles_only")})
M93_FILES[M93_EVAL] = M93_EVAL+"/status.json"
M93_PLAN = ("领域对齐", "生成器精调", "折外 A", "折外 B", "神经符号验证器", "仅 SMILES 验证器", "验证锁定与终评")
M93_PANELS = ("pcdes_test_eligible", "pcdes_test_2998", "pcdes_test_3000", "pcdes_570")


def m93_summary(reports):
    result = {}
    for key in M93_FILES:
        r = section(reports, key)
        if not r:
            continue
        if key == M93_EVAL:
            result[key] = {k:r.get(k) for k in ("phase", "decoder", "complete", "weights_sha256", "tables")}
            continue
        live = section(r, "live")
        epochs = positive(r.get("planned_epochs"))
        steps = positive(r.get("steps_per_epoch"))
        step = positive(r.get("global_step")) or positive(live.get("global_step"))
        row = dict(live, steps=steps, global_step=step)
        if step and positive(r.get("elapsed")) and positive(live.get("batch")):
            row["seconds"] = r["elapsed"]/step*live["batch"]
        history = r.get("history") or []
        val = next((number(v["val_exact_256"]) for v in reversed(history)
                    if isinstance(v, dict) and "val_exact_256" in v), None)
        item = batch_progress(row, epochs)
        item.update(complete=bool(r.get("training_complete")), exact=val,
                    mean_r1=number(r.get("best_metric")), elapsed=number(r.get("elapsed")))
        if key in M93_TRAIN[2:] and item["complete"] and not section(reports, key+"_seal"):
            beam = section(reports, key+"_beam")
            parts = beam.get("parts") or [{}]
            decoded = number(parts[-1].get("end")) or 0
            n = positive(section(beam,"setup").get("count")) or 3072
            item.update(batch_progress(dict(epoch=1, batch=decoded, steps=n, seconds=beam.get("seconds")), 1))
            item.update(complete=False, mining=True)
        result[key] = item
    return result


def m93_archive(folder, read, errors):
    if not (folder/"SHA256SUMS").exists():
        return {}
    try:
        pins = {path:h for h,path in (line.split() for line in
                (folder/"SHA256SUMS").read_text(encoding="ascii").splitlines())}

        def verified(name):
            path = "runs/"+name
            digest = hashlib.sha256()
            report = read(folder/path, digest)
            if not report or digest.hexdigest() != pins[path]:
                raise ValueError("unverified "+path)
            return report

        reports = {key:verified(name) for key,name in M93_FILES.items()}
        for key in M93_TRAIN[2:]:
            reports[key+"_seal"] = verified(key+"/seal.json")
        final = verified(M93_EVAL+"/metrics.json")
        status = reports[M93_EVAL]
        if (not final["complete"] or not status["complete"] or final["weights_sha256"] != status["weights_sha256"]
                or status["weights_sha256"] != pins["runs/"+M93_EVAL+"/weights.json"]
                or any(final[k]["count"] != n for k,n in zip(M93_PANELS[1:],(2998,3000,570)))):
            raise ValueError("M9-3 lock or membership mismatch")
        return m93_summary(reports)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        errors.append(f"m9_3: {exc}")
        return {}


def m93_progress(reports, data, health, fresh, at):
    keys = list(M93_FILES)
    stage = max(i for i,k in enumerate(keys) if reports.get(k))
    key = keys[stage]
    row = reports[key]
    complete = bool(section(reports, M93_EVAL).get("complete"))
    job = next((s for s in data.get("tmux", []) if s.startswith("m93_") and s != "m93_pytest"), "")
    running = bool(job) and not complete
    active = running and fresh
    # A800 full paragraphs: estimate teacher training and B16 mining separately.
    durations = [460,2060,1450,1450,1950,1950,2250]
    pct = 100. if row.get("complete") else number(row.get("phase_pct")) or 0.
    left = number(row.get("phase_eta_sec"))
    if stage in (2,3) and not row.get("complete"):
        if row.get("mining"):
            pct = 34 + .66*pct
        else:
            pct *= .34
            left = left+960 if left is not None else None
    if key == M93_EVAL and not complete:
        order = ("greedy","raw10","raw16","aug10","aug16","dropped_greedy","dropped_raw16")
        phase, decoder = row.get("phase"), row.get("decoder")
        i = order.index(decoder) if decoder in order else 0
        pct = {"val":3*i,"sealed":24,"pcdes":25+13*i,"metrics":92}.get(phase,0)
    if stage >= 5 and positive(section(reports,keys[4]).get("elapsed")):
        durations[5] = positive(reports[keys[4]]["elapsed"])
    if left is None:
        left = durations[stage]*(1-pct/100)
    parts = []
    for i,label in enumerate(M93_PLAN):
        fraction = 100 if i < stage else pct if i == stage else 0
        parts.append(dict(label=label, progress_pct=fraction, estimated_duration_sec=durations[i],
                          status="done" if fraction >= 100 else "running" if i == stage and running else "pending",
                          remaining_sec=left if i == stage and active else None))
    progress = sum(t*p["progress_pct"] for t,p in zip(durations,parts))/sum(durations)
    remaining = left+sum(durations[stage+1:]) if active else None
    finish = None
    if remaining is not None and remaining < 365*86400:
        end = at+timedelta(seconds=max(0,remaining-(health["snapshot_age_sec"] or 0)))
        finish = end.astimezone(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M")
    caption = M93_PLAN[stage]+(" · Beam-16 挖掘" if row.get("mining") else "")
    info = dict(row, milestone="M9-3", stage="eval" if key == M93_EVAL else key,
                active_run=key, job=job or "M9-3", detail=caption, running=running, fresh=fresh, complete=complete,
                remote_health=health, unit="prompt" if row.get("mining") else "batch", phase_pct=pct,
                pipeline_stages=parts, pipeline_pct=progress, pipeline_eta_sec=remaining,
                phase_eta_sec=left if active else None, estimated_finish_local=finish)
    if not active:
        info["epoch_eta_sec"] = None
    return info


M9_SCAN = '; echo; echo __M9_FREE__; df -B1 --output=avail "$root" | tail -1'
M93_SCAN = dict(M93_FILES)
for key in M93_TRAIN[2:]:
    M93_SCAN.update({key+"_seal":key+"/seal.json", key+"_beam":key+"/beam.progress.json"})
M9_SCAN += "".join(f'; echo; echo __{key}__; cat "$root/runs/{file}" 2>/dev/null || true'
                   for key,file in M93_SCAN.items())
M9_SCAN += "".join(f'; echo; echo __{key}__; cat "$root/runs/{file}" 2>/dev/null || true'
                   for key, file in M92_FILES.items())
M9_SCAN += "".join(f'; echo; echo __{key}__; cat "$root/runs/{key}/{file}" 2>/dev/null || true'
                   for key, file in ((M9_CORPUS, "manifest.json"), (M9_VAE, "metrics.json"),
                                     (M9_ALIGN, "metrics.json")))


def m9_remote(sections, run):
    stages = {}
    for key in M9_FILES:
        try:
            report = decode(sections.get(key) or "{}")
        except ValueError:
            continue
        if isinstance(report, dict) and report:
            stages[key] = m9_run(key, report)
    job = run["name"]
    key = run.get("m9key", re.sub("^m9_", "stage9_", job))
    if key not in M9_FILES:
        return stages
    log = run if run.get("m9key") == key else m9_run(key, run)
    saved = stages.get(key)
    if not saved:
        run.update(log)
    else:
        # A resumed trainer may start a new log. Keep completed epochs from
        # its atomic report and use stdout only for fresher batch telemetry.
        progress = log.get("progress")
        if (not saved["complete"] and progress and
                (number(progress.get("global_step")) or 0) > (number(saved["summary"].get("global_step")) or 0)):
            saved.update(progress=progress, phase=progress.get("phase"), planned_epochs=progress.get("planned_epochs"))
            saved["summary"].update(metrics(progress))
        run.update(saved)
    return stages


def parse_remote(output):
    parts = re.split(r"^__(GPU|TMUX|LOGS|ACTIVE|ROWS|TAIL|CHECKPOINTS|stage8_(?:grpo|2)_\w+|M82_(?:DIAG|CURSOR|LOCK|SEAL|VAL)|stage9_\w+|M9_FREE)__\r?$",
                     output, flags=re.M)
    sections = {key: val.strip("\r\n") for key, val in zip(parts[1::2], parts[2::2])}
    if not all(k in sections for k in ("GPU", "TMUX", "LOGS", "ACTIVE", "ROWS", "TAIL", "CHECKPOINTS")) or not sections["GPU"]:
        raise ValueError("Incomplete SSH telemetry")
    gpu_line = sections["GPU"].splitlines()[0]
    name, util, used, total, temp, power = map(str.strip, gpu_line.split(","))
    gpu = dict(name=name, util_pct=number(util), memory_used_mib=number(used),
               memory_total_mib=number(total), temperature_c=number(temp), power_w=number(power))
    logs = []
    for line in sections["LOGS"].splitlines():
        mtime, size, path = line.split(maxsplit=2)
        logs.append(dict(path=path, size=int(size), mtime=int(mtime)))
    sessions = [s.partition(":")[0] for s in sections["TMUX"].splitlines()]
    active_log = sections["ACTIVE"]
    run = parse_log(sections["ROWS"])
    tail = sections["TAIL"].splitlines()
    # grep and tail overlap: only use the latter to recover an unfinished batch.
    if tail:
        run["progress"] = parse_log(tail, run["phase"])["progress"]
    if run["progress"] and run["progress"].get("phase") != run["phase"]:
        run.update(phase=run["progress"].get("phase"), planned_epochs=None)
    run["name"] = Path(active_log).stem
    run["running"] = run["name"] in sessions or (
        "m7_pipeline" in sessions and run["name"].startswith("m7_"))
    grpo = {}
    for key in GRPO_RUNS:
        try:
            report = decode(sections.get(key) or "{}")
        except ValueError:
            continue
        if isinstance(report, dict) and report.get("history"):
            grpo[key] = grpo_run(report)
    if run["name"] in GRPO_RUNS:
        run.update(grpo.get(run["name"]) or grpo_run(run))
    m82 = m82_remote(sections, run)
    m9 = m9_remote(sections, run)
    m92 = {}
    for key in M92_FILES:
        try:
            report = decode(sections.get(key) or "{}")
            if isinstance(report, dict) and report:
                m92[key] = m92_summary(key, report)
        except (ValueError, KeyError, TypeError):
            continue
    m93 = {}
    for key in M93_SCAN:
        try:
            m93[key] = decode(sections.get(key) or "{}")
        except ValueError:
            continue
    return dict(gpu=gpu, tmux=sessions, logs=logs, active_log=active_log, grpo=grpo, m82=m82, m93=m93_summary(m93),
                m9=m9, m92=m92, free_bytes=number(sections.get("M9_FREE")),
                run=run, tail=tail, checkpoints=sections["CHECKPOINTS"].splitlines())


def fetch_remote(snapshot=False, remote_host="colab"):
    cmd = ["wsl", "-e", "ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
           remote_host, ROOTS[remote_host] + " " + SCAN + (GRPO_SCAN + M82_SCAN + M9_SCAN if remote_host == "a800" else "")]
    if snapshot and remote_host == "colab":
        cmd[2:2] = ["flock", "-n", "-E", "73", "/mnt/e/t2s_artifacts/.ssh.lock",
                    "timeout", "-k", "1", "15"]
    proc = subprocess.run(cmd, capture_output=True, timeout=20, encoding="utf-8", errors="replace")
    if snapshot and remote_host == "colab" and proc.returncode == 73:
        return None  # A foreground sync/transfer holds the single SSH slot.
    if snapshot and remote_host == "colab" and proc.returncode == 124:
        raise RuntimeError("SSH snapshot timed out after 15s")
    if proc.returncode:
        error = (proc.stderr or proc.stdout).replace("\0", "").strip()
        # Colab's proxy emits the useful reason before SSH's generic kex error.
        # Never take over a training monitor's connection.
        if remote_host == "colab" and ("Already-active SSH session" in error or "HTTP 429" in error):
            raise RuntimeError("Colab SSH busy (HTTP 429): another session is connected")
        raise RuntimeError(error.splitlines()[-1][:180] if error else f"SSH exit {proc.returncode}")
    return parse_remote(proc.stdout)


def merge_snapshot(base, snap):
    """Accept parse_remote output or a flat snapshot with history and log/tail."""
    if not isinstance(snap, dict):
        raise ValueError("expected a snapshot object")
    snap = snap.get("last_ok_data", snap)
    if not isinstance(snap, dict):
        raise ValueError("invalid snapshot data")
    data = dict(base or {})
    if isinstance(snap.get("grpo"), dict):
        data["grpo"] = {k: grpo_run(v) for k, v in snap["grpo"].items()
                        if k in GRPO_RUNS and isinstance(v, dict)}
    if isinstance(snap.get("m82"), dict):
        data["m82"] = {k: v for k, v in snap["m82"].items()
                       if k in (*M82_TRAIN, M82) and isinstance(v, dict)}
    if isinstance(snap.get("m9"), dict):
        data["m9"] = {k: v for k, v in snap["m9"].items() if k in M9_FILES and isinstance(v, dict)}
    if "free_bytes" in snap:
        data["free_bytes"] = number(snap.get("free_bytes"))
    if "free_gib" in snap and "free_bytes" not in snap:
        data["free_bytes"] = None
        data["free_gib"] = number(snap["free_gib"])
    m92 = m92_reports(snap)
    if isinstance(snap.get("m93"), dict):
        data["m93"] = {k:v for k,v in snap["m93"].items() if k in M93_FILES and isinstance(v,dict)}
    if m92 or "m92" in snap:
        data["m92"] = m92
    if isinstance(snap.get("gpu"), dict):
        data["gpu"] = {**(data.get("gpu") or {}), **snap["gpu"]}
    for key in ("tmux", "tail", "logs", "checkpoints"):
        value = snap.get(key, snap.get("log") if key == "tail" else None)
        if isinstance(value, str):
            value = value.splitlines()
        if isinstance(value, list):
            data[key] = value

    report = snap.get("run", snap)
    if not isinstance(report, dict):
        raise ValueError("invalid run")
    old = data.get("run", {})
    active = snap.get("active_log")
    sessions = data.get("tmux", [])
    name = report.get("name") or snap.get("run_name") or (
        Path(active).stem if active else old.get("name"))
    if name == "m7_pipeline":
        # A previous dashboard build followed tee's combined stdout. Recover
        # the current stage by mtime; never draw VAE and aligner as one curve.
        stages = {"m7_vae_large", "m7_align_v4", "m7_mlp_v4", "m7_hybrid_v4", "m7_eval"}
        candidates = [entry for entry in data.get("logs", []) if isinstance(entry, dict)
                      and Path(entry.get("path", "")).stem in stages]
        if candidates:
            active = max(candidates, key=lambda item: number(item.get("mtime")) or 0)["path"]
            name = Path(active).stem
            stage = "stage7_m7_1" if name == "m7_eval" else "stage7_" + name[3:]
            rows = [r for r in report.get("history", []) if isinstance(r, dict) and r.get("run") == stage]
            last = rows[-1] if rows else {}
            report = dict(history=rows, running=report.get("running", name in sessions),
                          phase=last.get("phase"), planned_epochs=last.get("planned_epochs"))
    if not name and len(sessions) == 1:
        name = sessions[0]
    if name != old.get("name"):
        old = {}
        data.pop("active_log", None)
        if "tail" not in snap and "log" not in snap:
            data.pop("tail", None)
    if active:
        data["active_log"] = active
    has_tail = "tail" in snap or "log" in snap
    history = report.get("history", snap.get("history", old.get("history", [])))
    if not isinstance(history, list) or not all(isinstance(row, dict) for row in history):
        raise ValueError("invalid history")
    m7 = str(name).startswith(("m7_", "stage7_"))
    if m7:
        # Older daemons put JSON batch messages in the epoch array.
        history = [r for r in history if "batch" not in r]
    phase = report.get("phase") or (history and history[-1].get("phase")) or old.get("phase")
    tail = parse_log(data.get("tail", []) if has_tail else [], phase)
    if "history" not in report and "history" not in snap:
        # A rolling tail can repeat previous epochs; replace rather than duplicate them.
        def point_id(row):
            return row.get("phase"), row.get("epoch"), row.get("global_step", row.get("step"))

        points = {point_id(row): row for row in history}
        points.update((point_id(row), row) for row in tail["history"])
        history = list(points.values())
    run = summarize(report, history)
    run["summary"] = {**old.get("summary", {}), **run["summary"],
                      **metrics(report.get("summary", {}))}
    if "samples" not in report and "failures" not in report:
        run["samples"] = old.get("samples", [])
    for key in ("phase", "planned_epochs", "best_epoch", "scope", "held_out"):
        run[key] = report.get(key, run.get(key) or old.get(key))
    run["phase"] = tail["phase"]
    run["planned_epochs"] = tail["planned_epochs"] or run["planned_epochs"]
    progress = tail["progress"] if has_tail else (
        None if "history" in report else old.get("progress"))
    run.update(name=name, progress=report.get("progress", progress),
               running=report.get("running", name in sessions))
    if report.get("m92key") or tail.get("m92key"):
        run["m92key"] = report.get("m92key") or tail["m92key"]
        for field in ("decoder", "beam", "decoded", "count", "beam_seconds"):
            for source in (section(report, "summary"), tail["summary"]):
                if field in source:
                    run["summary"][field] = source[field]
    if name in GRPO_RUNS:
        run.update(grpo_run(dict(report, history=history)))
    key = report.get("m82key", name)
    if key in M82_TRAIN:
        run.update(m82_run(dict(report, history=history), key), m82key=key)
        if "_oof_" in key:
            run["summary"].update({k: number(v) for k, v in section(report, "summary").items()
                                   if k in ("beam", "decoded", "count")})
    elif key == M82:
        run.update(m82key=key, summary=section(report, "summary"))
    if report.get("m9key") in (*M9_FILES, "stage9_m9_1"):
        # Already normalized by parse_remote; do not flatten 256 over 384.
        run.update(report)
    if m7:
        if tail["progress"]:
            run["progress"] = tail["progress"]
        for key in ("paired_count", "unlabeled_count", "vocab_size", "oov", "overlaps",
                    "beam", "decoded", "count", "exact_count"):
            value = report.get("summary", {}).get(key, tail["summary"].get(key))
            if number(value) is not None:
                run["summary"][key] = number(value)
    data["run"] = run
    return data


def apply_snapshot(root, colab):
    path = Path(root) / f"live_{colab.get('host', 'colab')}.json"
    stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    busy = "429" in (colab["error"] or "")
    if not busy and colab["last_ok_at"] and stamp <= datetime.fromisoformat(colab["last_ok_at"]):
        return
    if colab.get("snapshot_at") and stamp <= datetime.fromisoformat(colab["snapshot_at"]):
        return
    data = merge_snapshot(colab["last_ok_data"], decode(path.read_bytes()))
    colab.update(last_ok_data=data, snapshot_at=stamp.isoformat())


# Offline research ledger (docs/M6_RESEARCH.md, ChEBI-20 table; docs/RESULTS.md).
# Exact is a fraction throughout. The gap is in percentage points, not relative %.
PAPERS = (
    ("TGM-DLM (AAAI'24)", .242, "AAAI 2024 · 表 1", "冻结 SciBERT，扩散与修复"),
    ("BiMol-Diff (ACL'26)", .262, "ACL 2026 · 表 2", "冻结 SciBERT，序列化图"),
    ("MolT5-Large", .311, "EMNLP 2022 · 表 2", "SMILES，原论文 Large"),
    ("Text+Chem T5-Base", .322, "ICML 2023 · 表 4", "增强版，多任务训练"),
    ("Atomas-Base", .343, "ICLR 2025 · 表 17–18", "MolT5，全局和局部对齐"),
    ("MolBridge-Gen", .358, "EMNLP 2025 · 表 5", "Base，短语与子结构配对"),
    ("BioT5", .413, "EMNLP 2023 · 表 6–7", "SELFIES，生物医学预训练"),
    ("BioT5+", .522, "Findings ACL 2024 · 表 5", "SELFIES 与 IUPAC，多任务主模型"),
    ("LDMol (报道值)", .530, "ICML 2025 · 表 1", "任务监督的 MolT5 文本编码器"),
)


def m92_reports(data):
    """Accept both the monitor's compact map and flat legacy stage reports."""
    reports = {}
    for key in M92_FILES:
        compact = section(data, "m92", key)
        raw = section(data, key) or section(data, "m9", key)
        if raw or any(k in compact for k in ("live", "training_complete", "progress")):
            reports[key] = m92_summary(key, raw or compact)
        elif compact:
            reports[key] = compact
    return reports


def locked_result(status):
    """Descriptive maximum of the four pre-locked rules, never a new selection rule."""
    if (status.get("complete") is not True or status.get("phase") != "complete" or status.get("smoke")
            or not re.fullmatch("[0-9a-f]{64}", str(status.get("weights_sha256")))):
        return None
    panels = {k: section(status, "scores", k) for k in M92_COUNTS}
    for row in panels.values():
        for arm in M92_TRACKS:
            value = number(row.get(arm))
            if value is None or not 0 <= value <= 1:
                return None
    arm = max(M92_TRACKS, key=lambda k: number(panels["test_len256"][k]))
    return dict(name="M9-2 单模型 + " + M92_TRACKS[arm], track=arm,
                exact=number(panels["test_len256"][arm]), full=number(panels["test_rdkit"][arm]),
                pcdes=number(panels["pcdes_570"][arm]), **section(status, "details", arm))


def build_overview(local, data):
    # Verified counts on test_len256 (n=3273), except full/full_fcd (n=3300)
    # and PCDes (n=570). Missing panels must not become zeros or other beam widths.
    m82 = dict(name="M8-2 单模型 + RDKit", exact=1146/3273, full=1146/3300, inchi=1160/3273,
               morgan=.73559, fcd=.29097, full_fcd=.29092, oracle=1949/3273, pcdes=32/570, recall=.3737)
    status = section(local, "m92", M92_EVAL) or section(m92_reports(data), M92_EVAL)
    m92 = locked_result(status)
    best = m92 if m92 and m92["exact"] > m82["exact"] else m82
    papers = [dict(name=name, exact=value, source=source, protocol=protocol,
                   delta_pp=round(100*(best["exact"]-value), 2))
              for name, value, source, protocol in PAPERS]
    # M9-1 test results are representation metrics, not generation Exact.
    align = dict(chebi=.7895, delta_chebi=8.13, pcdes=.4596, delta_pcdes=8.59, vae=.9746)
    milestones = [
        dict(name="M3A · MLP", exact=45/3273, morgan=.3069, fcd=2.8177),
        dict(name="M3B · Flow ×1", exact=113/3273, morgan=.3236, fcd=3.8455),
        dict(name="M4-B · B8", exact=504/3273, morgan=.5953, fcd=.5737),
        dict(name="M5-2 · B8", exact=811/3273, morgan=.6592, fcd=.4860),
        dict(name="M6-2 · RDKit", exact=911/3273, inchi=919/3273, morgan=.6787, fcd=.4086,
             pcdes=21/570, recall=153/570),
        dict(name="M7-2 · 单模型", exact=1126/3273, inchi=1135/3273, morgan=.7278, fcd=.3291,
             oracle=1886/3273, pcdes=31/570, recall=.3737),
        dict(name="M8-1 · 空间", exact=1095/3273, inchi=1103/3273, morgan=.7232, fcd=.3562,
             oracle=1856/3273, pcdes=30/570, recall=.3737),
        m82, dict(name="M9-1 · 对齐", recall=align["pcdes"]), m92 or dict(name="M9-2 · 待终评"),
    ]
    return dict(best=best, m92=m92, milestones=milestones, alignment=align, baselines=papers,
                next_baseline=next((p for p in papers if p["delta_pp"] < 0), None))


M92_JOBS = dict(zip(("m92_sft", "m92_oof_A", "m92_oof_B"), M92_TRAIN))
M92_JOBS.update({"m92_" + a: M92_VER + "_" + a for a in M92_ARMS})
M92_JOBS.update(m92_val=M92_EVAL, m92_locked=M92_EVAL)
M92_PLAN = (
    ("broad", "Broad 预训练 (4 轮 × 107.5 万对)"),
    ("deep", "Deep 精调 (42 轮 × ~26k ChEBI + 15% 回放)"),
    ("oof", "2-Fold 折外 OOF 训练与 Beam-16 挖掘"),
    ("verifier", "M9 Verifier v3 训练"),
    ("eval", "val_512 锁优与 ChEBI 3,300 / PCDes 终评"),
)


def m92_key(row):
    name = row.get("run")
    if name == M92_VER:
        if row.get("fold") in ("A", "B"):
            return "stage9_2_oof_" + row["fold"]
        if row.get("arm") in M92_ARMS:
            return name + "_" + row["arm"]
    return name if isinstance(name, str) and name in M92_FILES else None


def remote_health(colab, at):
    data = section(colab, "last_ok_data")
    stamp = colab.get("snapshot_at") or colab.get("last_ok_at")
    try:
        age = max(0., (at - datetime.fromisoformat(stamp.replace("Z", "+00:00"))).total_seconds())
    except (ValueError, TypeError, AttributeError, OverflowError):
        age = None
    gpu = section(data, "gpu")
    free = number(data.get("free_bytes"))
    free = max(0, free)/2**30 if free is not None else number(data.get("free_gib"))
    alerts = []
    if not colab.get("online"):
        alerts.append("SSH 离线" if colab.get("enabled", True) else "本地模式 · SSH 已停用")
    if age is not None and age > 180:
        alerts.append("快照已超过 180 秒")
    if free is not None and free < 14:
        alerts.append("远端磁盘剩余不足 14 GiB")
    return dict(online=bool(colab.get("online")), error=colab.get("error"), snapshot_age_sec=age,
                gpu=dict(name=gpu.get("name"), **{k: number(gpu.get(k)) for k in (
                    "util_pct", "memory_used_mib", "memory_total_mib", "temperature_c", "power_w")}),
                free_gib=free, alerts=alerts, alert=bool(alerts))


def positive(value):
    value = number(value)
    return value if value is not None and 1e-12 <= value <= 1e12 else None


def batch_progress(row, epochs):
    """A step in a beam log is a decoded prompt, not the reported chunk size."""
    steps = positive(row.get("steps") or row.get("total_batches") or row.get("batches"))
    epoch = positive(row.get("epoch"))
    batch = number(row.get("batch"))
    if batch is not None:
        batch = min(max(0., batch), steps or 1e12)
    frac = batch/steps if steps and batch is not None else None
    epochs = positive(epochs)
    phase = min(1., (epoch-1+frac)/epochs) if epoch and epoch >= 1 and epochs and frac is not None else None
    seconds = positive(row.get("seconds"))
    rate = positive(seconds/batch) if seconds and positive(batch) else None
    per_epoch = rate*steps if steps and rate else None
    eta = (steps-batch)*rate if per_epoch and batch is not None else None
    left = eta + max(0, epochs-epoch)*per_epoch if eta is not None and epoch and epochs else None
    return dict(epoch=epoch, planned_epochs=epochs, batch=batch, steps=steps, seconds=seconds,
                batch_pct=100*frac if frac is not None else None,
                phase_pct=100*phase if phase is not None else None,
                sec_per_batch=rate, sec_per_epoch=per_epoch, epoch_eta_sec=eta, phase_eta_sec=left,
                **{k: number(row.get(k)) for k in ("global_step", "loss", "loss_ce", "loss_anchor", "bridge_cos")})


def eval_fraction(phase, decoder, batch_pct):
    # eval_m9_2.search: seven validation decoders, then five per sealed
    # corpus. Weight by prompt × beam width. 570 is a subset, not a new pass.
    widths = dict(greedy=1, raw10=10, raw16=16, aug10=10, aug16=16)
    val = dict(widths, dropped_greedy=1, dropped_raw16=16)
    plan = [("val", 512, val), ("chebi", 3300, widths), ("probes", 8, widths), ("pcdes", 583, widths)]
    total = sum(n*sum(bank.values()) for _, n, bank in plan)
    done = 0
    for split, n, bank in plan:
        if split == ("chebi" if phase == "sealed" else phase):
            if decoder in bank:
                for name, width in bank.items():
                    if name == decoder:
                        done += n*width*(batch_pct or 0)/100
                        break
                    done += n*width
            # Scoring, checks and the final seal still follow decoding.
            return min(.999, done/total)
        done += n*sum(bank.values())
    return 0.


def pipeline_progress(p, stage, reports, active, complete, fresh):
    """Estimate the five serial jobs. Keep fixed work weights so rate noise
    cannot move the progress bar backwards. ETAs, in contrast, use live rates.
    Historical priors are proxies, not M9 measurements: A800 log mtime deltas
    (live_a800.json): m82 diagnostic→OOF 4885 s less 763.5 s teacher training,
    m7_2 OOF→verifier 683 s, m82 RPO→final 3957 s. Scale by prompt/list counts.
    """
    # M9_2_RUN.md: 26,155 + 4,616, batch 128; two half-data Deep teachers.
    # 0.24 s/update is the initial Broad snapshot (1,008.43 s / 4,200).
    broad, deep, fold = 8399*4, 241*42, 121*20
    prompts = positive(section(reports, M92_TRAIN[0]).get("per_fold")) or 4096
    mine = (4885-763.5)*prompts/26174
    arm = 683/2 * (16384/12288)
    evaluation = 3957
    weights = [broad*.24, deep*.24, 2*(fold*.24+mine), 2*arm, evaluation]
    rate = p["sec_per_batch"]
    decoding = p["unit"] == "prompt"
    train_rate = rate if stage <= 2 and not decoding else None
    if not train_rate:
        sft = section(reports, M92_TRAIN[0])
        if positive(sft.get("batch")) and positive(sft.get("seconds")):
            train_rate = positive(number(sft["seconds"])/number(sft["batch"]))
    train_rate = train_rate or .24
    fraction = (p["phase_pct"] or 0)/100
    eta = p["phase_eta_sec"]
    durations = [broad*train_rate, deep*train_rate, 2*(fold*train_rate+mine), 2*arm, evaluation]
    if stage < 2:
        if p["sec_per_epoch"] and p["planned_epochs"]:
            durations[stage] = p["sec_per_epoch"]*p["planned_epochs"]
    elif stage == 2:
        second = p["active_run"] == M92_TRAIN[2]
        training = fold*train_rate
        done_work = fold*.24 + mine*fraction if decoding else fold*.24*fraction
        fraction = (int(second) + done_work/(fold*.24+mine))/2
        if decoding:
            mine = p["sec_per_epoch"] or mine
        durations[2] = 2*(training+mine)
        if eta is None and decoding:
            eta = mine*(1-(p["batch_pct"] or 0)/100)
        if eta is not None:
            eta += (0 if decoding else mine) + (0 if second else training+mine)
    elif stage == 3:
        second = p["active_run"].endswith(M92_ARMS[1])
        arm = (p["sec_per_epoch"] or arm/3)*3
        durations[3] = 2*arm
        if eta is None:
            eta = arm*(1-fraction)
        eta += 0 if second else arm
        fraction = (int(second)+fraction)/2
    elif stage == 4:
        fraction = eval_fraction(p["phase"], p.get("decoder"), p["batch_pct"])
        eta = max(eta or 0, evaluation*(1-fraction))
    stages = []
    for i, (key, label) in enumerate(M92_PLAN):
        done = complete or i < stage
        status = "done" if done else "running" if i == stage and active else "pending"
        pct = 100 if done else fraction*100 if i == stage else 0
        remaining = 0 if done else (eta if i == stage else durations[i]) if active and fresh else None
        stages.append(dict(key=key, label=label, status=status, progress_pct=pct,
                           estimated_duration_sec=durations[i], remaining_sec=remaining))
    times = [s["remaining_sec"] for s in stages]
    if decoding:
        p.update(phase_pct=stages[stage]["progress_pct"], phase_eta_sec=stages[stage]["remaining_sec"])
    # Completion is an observed state, not an estimate from floating-point durations.
    percent = 100.0 if complete else sum(s["progress_pct"]*w for s, w in zip(stages, weights))/sum(weights)
    p.update(stage=M92_PLAN[stage][0], pipeline_stages=stages,
             pipeline_pct=max(0.0, min(100.0, percent)),
             pipeline_eta_sec=sum(times) if None not in times else None)


def active_context(data, reports):
    """Resolve a single job, reconciling append-only stdout with the atomic report."""
    run = section(data, "run")
    sessions = data.get("tmux") or []
    name = Path(str(data.get("active_log") or "")).stem or run.get("name") or ""
    if not name:
        name = next((s for s in sessions if s in M92_JOBS), next(iter(sessions), ""))
    running = bool(run.get("running") or name in sessions)
    # Legacy monitor snapshots can have no m92 map at all. Conversely, after
    # resume the atomic report can precede the first JSON batch in the log.
    tail = parse_log(data.get("tail") or [], run.get("phase"))
    progress = section(run, "progress") or section(tail, "progress")
    latest = section(tail, "latest") or section(run, "latest")
    summary = {**section(run, "summary"), **tail["summary"]}
    key = (M92_JOBS.get(name) or tail.get("m92key") or run.get("m92key") or
           m92_key(progress) or m92_key(latest) or (name if name in M92_FILES else None))
    if name == "m92_suite" and run.get("m92key") and run["m92key"] != key:
        # Do not carry A's final beam offset into B before its first update.
        summary = tail["summary"]
        progress = section(tail, "progress")
        latest = section(tail, "latest")
    if not key and (not name or name.startswith("m92_")):
        key = next((k for k in reversed(M92_FILES) if reports.get(k)), None)
        if not key and name in ("m92_suite", "m92_enum", "m92_sft"):
            key = M92_TRAIN[0]
    saved = section(reports, key)
    row = progress or latest
    if key:
        running |= "m92_suite" in sessions
        if m92_key(row) not in (None, key) or (key == M92_EVAL and not row.get("decoder")):
            row = {}
        if (not row or saved.get("complete") or (number(saved.get("global_step")) or 0) >
                (number(row.get("global_step")) or 0)):
            row = saved
    else:
        for group in ("m9", "m82"):
            candidates = section(data, group)
            match = run.get(group+"key") or name
            if match not in candidates and (not name or name.startswith(group+"_")):
                match = next((k for k, r in candidates.items() if section(r, "progress")), match)
            if not progress and section(candidates, match, "progress"):
                run = section(candidates, match)
                row = run["progress"]
                name = match
        if not row and run.get("batch") is not None:
            row = run
    return name, running, key, row, summary, run, tail


def build_progress(colab, local=None, at=None):
    at = at or datetime.now(timezone.utc)
    health = remote_health(colab, at)
    age = health["snapshot_age_sec"]
    fresh = health["online"] and (age is None or age <= 180)
    data = section(colab, "last_ok_data")
    m93 = {**section(data, "m93"), **section(local, "m93")}
    if any(m93.get(k) for k in M93_FILES):
        return m93_progress(m93, data, health, fresh, at)
    reports = {**m92_reports(data), **section(local, "m92")}
    name, running, key, row, summary, run, tail = active_context(data, reports)
    saved = section(reports, key)
    phase = row.get("phase") or saved.get("phase") or tail.get("phase") or run.get("phase")
    decoder = row.get("decoder") or summary.get("decoder")
    plan = row.get("planned_epochs") or tail.get("planned_epochs") or run.get("planned_epochs")
    stage = None
    complete = False
    detail = phase or name
    if key == M92_TRAIN[0]:
        stage = int(phase == "deep" or bool(saved.get("complete")))
        phase = phase or ("deep" if stage else "broad")
        plan = [4, 42][stage]
        detail = "数据准备" if phase == "prepare" else ("Deep 精调" if stage else "Broad 预训练")
    elif key in M92_TRAIN[1:]:
        stage, plan, phase = 2, 20, "oof"
        detail = "OOF " + key[-1] + " 折"
    elif key == M92_EVAL:
        stage = 4
        complete = saved.get("complete") is True
        phase = "complete" if complete else phase or "val"
        split = {"val": "val_512 锁优", "sealed": "权重已封存", "chebi": "ChEBI 终评",
                 "pcdes": "PCDes 终评", "probes": "手写探针", "complete": "终评完成"}
        detail = split.get(phase, phase) + (" · " + str(decoder) if decoder and not complete else "")
    elif key and key.startswith(M92_VER):
        stage, plan, phase = 3, 3, "verifier"
        detail = "Verifier v3 · " + ("仅 SMILES" if key.endswith("smiles_only_v3") else "神经符号")
        # v3 publishes cumulative elapsed time rather than epoch seconds.
        if not row.get("seconds") and positive(saved.get("elapsed")) and positive(saved.get("global_step")):
            avg = number(saved["elapsed"])/number(saved["global_step"])
            row = dict(row, seconds=avg*(positive(row.get("batch")) or 0))
    mining = stage == 2 and (summary.get("decoded") is not None or saved.get("complete")
                             or saved.get("decoded") is not None)
    if stage == 2:
        detail += " · Beam-16 挖掘" if mining else " · 教师训练"
    decoding = mining or stage == 4
    if decoding:
        # Do not carry a finished training batch into the next decoder.
        row = dict(batch=summary.get("decoded", saved.get("decoded", 0)),
                   steps=summary.get("count", saved.get("count")),
                   seconds=summary.get("beam_seconds", saved.get("seconds") if stage == 4 else None),
                   epoch=1)
        plan = 1
    elif row.get("step") is not None and run.get("total_steps") and not row.get("batch"):
        row = dict(row, epoch=1, batch=row["step"], steps=run["total_steps"],
                   seconds=(positive(row.get("seconds_per_step")) or 0)*(positive(row["step"]) or 0))
        plan = 1
    p = batch_progress(row, plan)
    running = running and not complete
    p.update(active_run=key or name or None, job=name, phase=phase, detail=detail, running=running,
             complete=complete, fresh=fresh, remote_health=health, decoder=decoder,
             unit="prompt" if decoding else "batch", pipeline_stages=[], stage=phase,
             pipeline_pct=p["phase_pct"], pipeline_eta_sec=p["phase_eta_sec"], estimated_finish_local=None)
    if not fresh or not running:
        p.update(epoch_eta_sec=None, phase_eta_sec=None, pipeline_eta_sec=None)
    if stage is not None:
        pipeline_progress(p, stage, reports, running, complete, fresh)
    eta = p["pipeline_eta_sec"]
    if running and fresh and eta is not None and eta < 365*86400:
        finish = at + timedelta(seconds=max(0., eta-(age or 0)))
        p["estimated_finish_local"] = finish.astimezone(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M")
    return p


class Telemetry:
    """Single writer, immutable published snapshots. No I/O under the state lock."""

    def __init__(self, root=ARTIFACTS, interval=20, remote=True, write_snapshot=False, remote_host="colab"):
        if remote_host not in ROOTS:
            raise ValueError("Unknown SSH host")
        self.write_snapshot = write_snapshot
        self.root, self.interval = root, interval
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.poll, name="t2s-poller", daemon=True)
        self.state = dict(updated_at=None, revision=0, polling=False, disks={},
                          local=dict(m0=None, runs={}, errors=[]),
                          colab=dict(enabled=remote, host=remote_host, online=False, error=None,
                                     last_ok_at=None, last_ok_data=None, snapshot_at=None))

    def snapshot(self):
        with self.lock:
            state = self.state
        # Age changes even if an SSH poll hangs. Derive a view without
        # mutating the published snapshot or doing I/O under the state lock.
        colab = state["colab"]
        progress = build_progress(colab, state["local"])
        return dict(state, progress=progress, remote_health=progress["remote_health"],
                    overview=build_overview(state["local"], section(colab, "last_ok_data")))

    def publish(self, **changes):
        with self.lock:
            self.state = {**self.state, **changes}

    def refresh(self):
        previous = self.snapshot()
        colab = previous["colab"].copy()
        snapshot = self.root / f"live_{colab['host']}.json"
        try:
            local = load_artifacts(self.root)
        except Exception as exc:
            local = dict(previous["local"], errors=[str(exc)[:180]])
        self.publish(disks=disk_health(), local=local, polling=True)
        if colab["enabled"]:
            try:
                options = dict(remote_host=colab["host"]) if colab["host"] != "colab" else {}
                if self.write_snapshot:
                    options["snapshot"] = True
                data = fetch_remote(**options)
                if data is not None:
                    if self.write_snapshot:
                        tmp = snapshot.with_suffix(".json.tmp")
                        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
                        tmp.replace(snapshot)
                    colab.update(online=True, error=None, last_ok_at=datetime.now(timezone.utc).isoformat(),
                                 last_ok_data=data, snapshot_at=None)
            except subprocess.TimeoutExpired:
                colab.update(online=False, error="WSL SSH timed out after 20s")
            except Exception as exc:
                colab.update(online=False, error=str(exc)[:180])
        try:
            apply_snapshot(self.root, colab)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError, RecursionError):
            # The monitor may still be writing; keep the last usable data.
            local = dict(local, errors=[*local["errors"], snapshot.name])
        self.publish(local=local, colab=colab, updated_at=now(),
                     revision=previous["revision"] + 1, polling=False)

    def poll(self):
        while not self.stop.is_set():
            self.wake.clear()
            self.refresh()
            self.wake.wait(self.interval)


class Handler(BaseHTTPRequestHandler):
    def send_body(self, body, mime="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/":
            self.send_body(INDEX.read_bytes(), "text/html; charset=utf-8")
        elif path == "/health":
            self.send_body(b'{"status":"ok"}')
        elif path == "/api/state":
            snapshot = self.server.telemetry.snapshot()
            self.send_body(json.dumps(snapshot, allow_nan=False, separators=(",", ":")).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/refresh":
            return self.send_error(404)
        self.server.telemetry.wake.set()
        self.send_body(b'{"triggered":true}')


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, address, telemetry):
        self.telemetry = telemetry
        super().__init__(address, Handler)
        telemetry.thread.start()

    def server_close(self):
        super().server_close()
        self.telemetry.stop.set()
        self.telemetry.wake.set()
        if self.telemetry.thread.is_alive():
            self.telemetry.thread.join(timeout=22)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--poll-interval", type=float, default=20)
    parser.add_argument("--no-remote", action="store_true")
    parser.add_argument("--remote-host", choices=tuple(ROOTS), default="colab",
                        help="WSL SSH alias and matching workspace (default: colab)")
    parser.add_argument("--write-snapshot", action="store_true",
                        help="Use one short SSH poll and atomically publish live_<host>.json")
    parser.add_argument("--once", action="store_true",
                        help="Print one dashboard state as JSON, without binding an HTTP port")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        run = parse_log('Phase A: 2 epochs\n{"epoch":1,"loss":0.2}\nepoch=2 batch=1/5 loss=0.1')
        assert run["latest"]["loss"] == 0.2 and run["progress"]["phase"] == "A"
        assert INDEX.is_file()
        return
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        parser.error("--poll-interval must be positive and finite")
    telemetry = Telemetry(args.artifacts_dir, args.poll_interval, not args.no_remote,
                          args.write_snapshot, args.remote_host)
    if args.once:
        telemetry.refresh()
        print(json.dumps(telemetry.snapshot(), allow_nan=False))
        return
    with DashboardServer((args.host, args.port), telemetry) as server:
        print(f"Dashboard: http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
