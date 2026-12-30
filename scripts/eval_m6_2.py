"""Validate B10/B16 once, publish the lock, then score one shared trace per corpus."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
import time

import torch

from eval_m6_1_val import prefix8
from m6_fold_bank import digest_json
from m6_fusion import B, D, MASKS, SMILES, SYMBOLS, choose, decide, shuffled, surface, verify, width_gate
from m6_metrics import generation, oracle, quick
from m6_panels import panel, probes
from m6_runtime import LOCK, RUN, Runtime, read
from m6_splits import load_splits, pcdes_keys
from stage3 import emit, vae
from train_align import retrieval


def predictions(bank, signals, rules):
    selected = {"raw": [r[0] for r in bank["groups"]]}
    for arm, rule in rules.items():
        selected[arm] = choose(bank, rule["b"], rule["d"], signals.get(arm))
    return selected


def sanity(rt, bank, bundle, decision, refs):
    """No variant here is allowed to affect weights, eligibility or epoch choice."""
    signals, _, prompts, chem = bundle
    out = {}
    for arm, model in rt.models.items():
        rule = decision["locked"][arm]
        b, d = rule["b"], rule["d"]

        def summarize(v, **kw):
            return dict(fused=quick(choose(bank, b, d, v), refs),
                        standalone=quick(choose(bank, 0, 1, v, lm=0., align=0.), refs), **kw)

        diag = {"original": summarize(signals[arm])}
        for name, other in (("shuffle", shuffled(prompts)), ("candidate_only", [[] for _ in prompts])):
            v, info = verify(bank, other, chem, model, rt.tokenizer, arm)
            diag[name] = summarize(v, abstained=info["abstained"])
        if arm == SYMBOLS:
            for name, mask in MASKS.items():
                v, info = verify(bank, prompts, chem, model, rt.tokenizer, arm, hidden=mask)
                diag["mask_"+name] = summarize(v, abstained=info["abstained"])
            for name, opts in (("lm", {"lm": 0.}), ("cosine", {"align": 0.}),
                               ("consensus", {"b": 0.}), ("verifier", {"d": 0.})):
                weights = dict(b=b, d=d)
                weights.update(opts)
                diag["without_"+name] = quick(choose(bank, v=signals[arm], **weights), refs)
        out[arm] = diag
    return out


def score_one(rt, pred, refs):
    return generation(pred, refs, rt.data.train_smiles, rt.data.union, smoke=rt.smoke)


def validation(rt):
    if rt.smoke:
        rows = rt.data.rows["val_len256"]
    else:
        raw = list(vae.read_rows(rt.data.folder/"val.jsonl"))
        _, eligible = vae.encode_rows(rt.data.tok, [], raw, 256)
        if len(eligible) != 3274:
            raise ValueError("Validation count drift")
        rows = eligible[:512]
    ids = [r["cid"] for r in rows]
    start = time.monotonic()
    ds = rt.prompts(rows)
    shared = time.monotonic()-start
    val = dict(count=len(rows), ids=ids, split="val_len256", prompt_seconds=shared)
    # Warm up the generator on greedy, and seal both independent searches before joining labels.
    greedy, gsha = rt.bank("val", ds, 1)
    dropped, dsha = rt.bank("val", ds, 1, drop=True)
    banks = {w: rt.bank("val", ds, w) for w in (10, 16)}
    bundles = {w: rt.score(bank, ds) for w, (bank, _) in banks.items()}
    refs = [r["smiles"] for r in rows]
    for bank, sha, label in ((greedy, gsha, "greedy"), (dropped, dsha, "prior_dropped")):
        val[label] = dict(score_one(rt, [r[0] for r in bank["groups"]], refs), bank_sha256=sha)

    prefix = prefix8(banks[10][0])
    val["prefix8"] = dict(raw=score_one(rt, [g[0] for g in prefix["groups"]], refs),
                          legacy=score_one(rt, choose(prefix, .1), refs),
                          oracle=oracle(prefix["groups"], refs), shared_search=10)
    for width, (bank, sha) in banks.items():
        signals, timing, _, _ = bundles[width]
        grid = surface(bank, refs, signals)
        choice = decide(grid)
        pred = predictions(bank, signals, choice["locked"])
        pred["legacy"] = choose(bank, .1)
        alt = choice["best"][SMILES]
        pred["smiles_grid_best"] = choose(bank, alt["b"], alt["d"], signals[SMILES])
        result = panel(pred, bank["groups"], bank["scorable"], rows, rt.data.train_smiles,
                       rt.data.union, smoke=rt.smoke)
        # End-to-end deployed path, excluding outcome scoring, controls and diagnostics.
        elapsed = shared + bank["bank_seconds"]
        if choice["admitted"]:
            elapsed += timing["descriptor_seconds"] + timing[SYMBOLS]["seconds"]
        entry = dict(width=width, bank_sha256=sha, seconds=elapsed, bank_seconds=bank["bank_seconds"],
                     decode_seconds=bank["decode_seconds"], inference=timing,
                     grid=grid, decision=choice, **result.pop("generation"), **result)
        entry["sanity"] = sanity(rt, bank, bundles[width], choice, refs)
        val[f"beam{width}"] = entry
        emit(validation_width=width, decision=choice, oracle=entry["oracle"])
    gate = width_gate(val["beam10"], val["beam16"])
    val.update(width_gate=gate)
    return val


def lock_weights(rt, val):
    folder = rt.folder
    path, seal = folder/"weights.json", folder/"weights.lock.sha256"
    if path.exists() or seal.exists():
        raise FileExistsError("Refusing to replace a validation lock")
    vae.write_json(folder/"validation.json", val)
    width = val["width_gate"]["selected_width"]
    choice = val[f"beam{width}"]["decision"]
    production = dict(width=width, alpha=.6, lm=.25, cosine=1.,
                      **{k: choice["chosen"][k] for k in ("arm", "b", "d")})
    lock = dict(production=production, rules=choice["locked"], seed=42,
                validation_sha256=vae.digest(folder/"validation.json"), source=rt.source,
                width_gate=val["width_gate"], validation_ids=val["ids"],
                validation_banks={k: val[k]["bank_sha256"] for k in
                                  ("greedy", "prior_dropped", "beam10", "beam16")},
                decisions={k: val[k]["decision"] for k in ("beam10", "beam16")},
                grid=dict(b=B, d=D, objective="exact + strict Morgan, hits, lower d then b",
                          admission=">=5 hits, higher J, Morgan delta >= -0.002; SMILES matched only"),
                fallback="All usable candidates or V=0 for entire prompt; same b. None: first valid LM or blank.",
                eligibility="canonical re-encodable, no OOV, <=256; joint <=512, first 222 content WPs",
                normalization="within usable beam slots (duplicates retained), pop sd floor .25, clip +/-3",
                metrics_version="M6-2 strict isomeric r2-2048 + InChI / valid sparse counts v1",
                utc=datetime.now(timezone.utc).isoformat())
    vae.write_json(path, lock)
    tmp = seal.with_suffix(".tmp")
    tmp.write_text(vae.digest(path)+"\n", encoding="ascii")
    tmp.replace(seal)


def checked(rt, expected=None):
    path, seal = rt.folder/"weights.json", rt.folder/"weights.lock.sha256"
    sha = vae.digest(path)
    if sha != seal.read_text().strip() or (expected is not None and sha != expected):
        raise ValueError("Changed or stale weight lock")
    lock = read(path)
    if lock["source"] != rt.source or lock["validation_sha256"] != vae.digest(rt.folder/"validation.json"):
        raise ValueError("Stale validation dependencies")
    for k, name in (("beam10", "10"), ("beam16", "16"), ("greedy", "1"), ("prior_dropped", "1_null")):
        if lock["validation_banks"][k] != vae.digest(rt.folder/f"val_{name}.pt"):
            raise ValueError("Changed validation bank")
    return lock, sha


def locked_predictions(rt, name, rows, sha):
    """Decode only from the text columns. Reuse exactly one trace on retries and nested subsets."""
    lock, _ = checked(rt, sha)
    ds = rt.prompts(rows)
    width = lock["production"]["width"]
    bank, digest = rt.bank(name, ds, width, sha)
    greedy, gsha = rt.bank(name, ds, 1, sha)
    path = rt.folder/(name+"_predictions.json")
    seal = path.with_suffix(".sha256")
    info = dict(weights_sha256=sha, bank_sha256=digest, greedy_sha256=gsha,
                prompts_sha256=digest_json([r["description"] for r in rows]))
    if not seal.exists():
        signals, timing, _, _ = rt.score(bank, ds)
        pred = predictions(bank, signals, lock["rules"])
        pred["greedy"] = [row[0] for row in greedy["groups"]]
        vae.write_json(path, dict(info=info, predictions=pred, inference=timing))
        tmp = seal.with_suffix(".tmp")
        tmp.write_text(vae.digest(path)+"\n")
        tmp.replace(seal)
    trace = read(path)
    if seal.read_text().strip() != vae.digest(path) or trace["info"] != info:
        raise ValueError("Changed locked prediction trace")
    stamp = dict(info, trace_sha256=vae.digest(path), inference=trace["inference"],
                 bank_seconds=bank["bank_seconds"])
    return trace["predictions"], bank, ds["text"], stamp


def chebi(rt, sha):
    checked(rt, sha)
    if rt.smoke:
        rows = rt.data.rows["val_len256"]
        missing = [dict(smiles="CC", description="too long", wordpieces=2)]
    else:
        path = rt.data.folder/"test_rdkit.jsonl"
        if vae.digest(path) != LOCK["data/chebi20/test_rdkit.jsonl"]:
            raise ValueError("Changed ChEBI test")
        raw = list(vae.read_rows(path))
        _, rows = vae.encode_rows(rt.data.tok, [], [r for r in raw if r["selfies"]], 256)
        missing = [r for r in raw if r.get("ids") is None]
        if (len(rows), len(missing), sum(not r["selfies"] for r in raw)) != (3273, 27, 1):
            raise ValueError("Wrong ChEBI denominators")
        for r in missing:
            r["wordpieces"] = len(rt.tokenizer.encode(r["description"], add_special_tokens=False))
    pred, bank, text, stamp = locked_predictions(rt, "chebi", rows, sha)
    result = dict(test_previously_seen=True, chebi_trace=stamp, paired={}, vs_raw={}, prompt_diagnostics={},
                  retrieval=dict(test_len256=retrieval(text, rt.chemicals(rows))))
    for name, extra in (("test_len256", []), ("test_rdkit", missing)):
        scores = panel(pred, bank["groups"], bank["scorable"], rows, rt.data.train_smiles,
                       rt.data.union, missing=extra, smoke=rt.smoke)
        result[name] = scores["generation"]
        for key in ("paired", "vs_raw", "prompt_diagnostics"):
            result[key][name] = scores[key]
        emit(split=name, exact={k: v["exact_count"] for k, v in result[name].items()})
    return result


def probe_rows(rt, sha):
    checked(rt, sha)
    from eval_hybrid_v2 import PROMPTS, TARGETS
    rows = [dict(name=name, smiles=sm, description=p)
            for (name, sm), p in zip(TARGETS, PROMPTS, strict=True)]
    pred, bank, _, stamp = locked_predictions(rt, "probes", rows, sha)
    result = probes(pred, bank["groups"], bank["scorable"], rows)
    return dict(probes=result, probe_trace=stamp,
                probe_hits={arm: sum(r[arm]["exact_match"] for r in result) for arm in pred})


def external_rows(rt):
    from eval_pcdes_zeroshot import SOURCE_SHA256, test_pairs
    from prepare_unlabeled_smiles import convert

    folder = rt.root/"data/pcdes"
    digest = vae.digest(folder/"manifest.json")
    archive = rt.root/"runs/stage5_hybrid_v2/pcdes_zeroshot.json"
    if (digest != LOCK["data/pcdes/manifest.json"] or
            vae.digest(archive) != "1f4ec39059564771f14283bc1eeb4dda1b2c51c2f73ff1c9567add68cf202ee4"
            or read(archive)["manifest_sha256"] != digest
            or any(vae.digest(folder/k) != v for k, v in SOURCE_SHA256.items())):
        raise ValueError("Wrong PCDes archive or source")
    meta = read(folder/"manifest.json")
    keys, index_sha = pcdes_keys(folder)
    splits, _ = load_splits(rt.root)
    if (index_sha != splits["audit"]["pcdes_index_sha256"] or not keys <= set(splits["deny"])
            or any(meta["audit"]["strict_overlap"].values()) or any(rt.audit["overlap"].values())):
        raise ValueError("PCDes identity firewall failed")
    selected = set(meta["selected_indices"])
    rows = []
    for i, raw, prompt in test_pairs(folder):
        if i in selected:
            entry = convert(raw)
            if not isinstance(entry, dict) or not prompt:
                raise ValueError("Missing PCDes conversion or text")
            rows.append(dict(entry, description=prompt, index=i))
    _, rows = vae.encode_rows(rt.data.tok, [], rows, 256)
    strict = [i for i, row in enumerate(rows) if row["index"] in meta["all_disjoint_indices"]]
    if ([r["index"] for r in rows] != meta["selected_indices"] or
            [rows[i]["index"] for i in strict] != meta["all_disjoint_indices"]
            or {r["inchikey"] for r in rows} != keys or any(rt.data.tok.unk_id in r["ids"] for r in rows)):
        raise ValueError("Changed PCDes eligibility")
    return rows, strict, dict(manifest_sha256=digest, index_sha256=index_sha, audit=meta["audit"])


def pcdes(rt, sha):
    lock, _ = checked(rt, sha)
    if rt.smoke:
        rows, strict, info = rt.data.rows["val_len256"], [0, 1], {}
    else:
        rows, strict, info = external_rows(rt)
    pred, bank, text, stamp = locked_predictions(rt, "pcdes", rows, sha)
    mol = rt.chemicals(rows)
    result = dict(weights_sha256=sha, production=lock["production"], retuned=False, trace=stamp, **info)
    for name, index in (("paired_disjoint", list(range(len(rows)))), ("all_disjoint", strict)):
        values = {arm: [out[i] for i in index] for arm, out in pred.items()}
        scores = panel(values, [bank["groups"][i] for i in index], bank["scorable"][index],
                       [rows[i] for i in index], rt.data.train_smiles, rt.data.union, smoke=rt.smoke)
        result[name] = dict(scores, retrieval=retrieval(text[index], mol[index]))
        emit(split=name, exact={k: v["exact_count"] for k, v in scores["generation"].items()})
    return dict(result, complete=True)


@torch.no_grad()
def run(rt, *, validation_only=False):
    folder = rt.folder
    final = folder/"metrics.json"
    if final.exists():
        raise FileExistsError("M6-2 already complete; read metrics.json")
    if not (folder/"weights.lock.sha256").exists():
        if any(folder.glob("*_predictions.json")) or (folder/"weights.json").exists():
            raise ValueError("Missing digest for an existing lock or trace")
        lock_weights(rt, validation(rt))
    lock, sha = checked(rt)
    emit(weights_sha256=sha, production=lock["production"])
    if validation_only:
        return lock
    start = time.monotonic()
    result = dict(weights_sha256=sha, production=lock["production"], groups=rt.audit, training=rt.training,
                  val_512=read(folder/"validation.json"), novelty_reference="ChEBI train_no_leak",
                  novelty_union="ChEBI train_no_leak + PubChemSTM", seed=42, smoke=rt.smoke)
    # A failure after a corpus is sealed resumes from the trace, never from a new selection.
    for name, process in (("chebi", chebi), ("probes", probe_rows), ("pcdes_zeroshot", pcdes)):
        checked(rt, sha)
        part = folder/(name+".json")
        if not part.exists():
            vae.write_json(part, dict(process(rt, sha), weights_sha256=sha))
        output = read(part)
        if output["weights_sha256"] != sha:
            raise ValueError("Inconsistent report lock")
        if name != "pcdes_zeroshot":
            result.update(output)
    checked(rt, sha)
    result.update(complete=True, pcdes_sha256=vae.digest(folder/"pcdes_zeroshot.json"),
                  final_seconds=time.monotonic()-start)
    vae.write_json(final, result)
    emit(complete=True, metrics_sha256=vae.digest(final), pcdes_sha256=result["pcdes_sha256"])
    return result


def smoke(root):
    vae.set_seed(42)
    rt = Runtime(root, smoke=True)
    result = run(rt)
    assert result["test_rdkit"]["control"]["excluded"] == 1 and len(result["probes"]) == 8
    return rt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--workers", type=int, default=24, choices=range(1, 49))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke(Path(tmp))
        return
    import fcntl
    os.environ["HF_HUB_OFFLINE"] = "1"
    root = Path(os.environ["WORK_ROOT"])
    with (root/"runs"/RUN/"eval.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with get_context("fork").Pool(args.workers) as pool:
            vae.set_seed(42)
            run(Runtime(root, pool), validation_only=args.validation_only)


if __name__ == "__main__":
    main()
