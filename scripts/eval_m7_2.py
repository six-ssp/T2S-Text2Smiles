"""M7-2: validate and seal, then explicitly authorize one resumable final by digest."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import torch

from m6_fold_bank import digest_json
from m6_fusion import shuffled
from m6_metrics import compare, generation, oracle, quick
from m6_panels import probes
from m6_runtime import LOCK, read
from m7_banks import Generators, archive, generator_choice
from m7_fusion import (ARMS, CONTROL, GRID, MASKS, SMILES, SYMBOLS, choose, decide, predictions,
                       single_decision, standalone, surface)
from m7_verifier import load_models, score, verify
from stage3 import emit, vae
from train_align import retrieval
from train_hybrid_v4_clean import CLEAN
from train_verifier_v2 import GROUPS, RUN

M6_REPORT = "64b5d4e772868a40df85e0b92e500c2f39525d58d799444b8848742227a342f5"
M6_WEIGHTS = "034bdc6c608b2efbc72e95bab45b94716cda4047d15375500a1ee2a5ba6bdc6b"
CODE = ("eval_m7_2", "m7_banks", "m7_fusion", "m7_verifier", "m7_groups", "m7_deep_oof",
        "train_hybrid_v4_clean", "train_hybrid_v4", "train_verifier_v2", "train_verifier", "m7_common",
        "m6_runtime", "m6_metrics", "m6_fusion", "m6_panels", "m6_fold_bank", "eval_onmanifold_rerank",
        "cache_latents_v3", "train_align", "stage2_data", "train_hybrid_v2", "train_hybrid_v3",
        "eval_m6_2", "eval_pcdes_zeroshot", "prepare_unlabeled_smiles", "m6_splits", "eval_hybrid_v2",
        "sample_and_eval", "select_stage1", "train_chem_vae", "stage3", "m6_verifier_data",
        "train_align_v4", "m7_priors", "m7_backbone", "eval_m7_1_val", "eval_m6_1_val")


def code_hash():
    files = [vae.ROOT/"scripts"/(key+".py") for key in CODE]
    files.extend(sorted((vae.ROOT/"src/t2s").rglob("*.py")))
    return digest_json({p.relative_to(vae.ROOT).as_posix(): vae.digest(p) for p in files})


class Experiment:
    def __init__(self, root, workers=None, smoke=False):
        self.root, self.workers, self.smoke = root, workers, smoke
        self.folder = root/"runs"/RUN
        self.panels, hashes = archive(root, smoke)
        self.path, self.seal = self.folder/"weights.json", self.folder/"weights.lock.sha256"
        if self.path.exists():
            # Never redo generator selection on a resumed or locked run.
            self.choice = read(self.path)["generator_choice"]
        else:
            self.choice = generator_choice(self.panels)
        self.gen = Generators(root, self.folder, self.choice["generator"], workers, smoke)
        self.data = self.gen.m7.data
        self.tokenizer, self.models, self.training = load_models(root, self.data.device, smoke)
        self.audit = {} if smoke else read((root/GROUPS).with_suffix(".json"))
        self.oof = {} if smoke else read(self.folder/"deep_oof_seal.json")
        self.source = dict(generators=self.gen.source, archives=hashes, code=code_hash(),
                           arms={arm: r["best_sha256"] for arm, r in self.training.items()},
                           reports=digest_json(self.training), groups=digest_json(self.audit),
                           oof=digest_json(self.oof), smoke=smoke,
                           versions={k: version(k) for k in ("torch", "rdkit", "selfies", "numpy")})
        self.source["clean_report"] = vae.digest(root/"runs"/CLEAN/"metrics.json")
        if not smoke:
            self.source["versions"]["transformers"] = version("transformers")

    def bundle(self, bank, desc):
        return score(bank, desc, self.models, self.tokenizer, self.workers)

    def checked(self, expected):
        sha = vae.digest(self.path)
        if not expected or not sha == expected == self.seal.read_text().strip():
            raise ValueError("Changed or unauthorized M7-2 weight lock")
        lock = read(self.path)
        if (lock["source"] != self.source or lock["source"]["code"] != code_hash()
                or lock["validation_sha256"] != vae.digest(self.folder/"validation.json")
                or lock["m6_bank_sha256"] != vae.digest(self.folder/"m6/val_10.pt")
                or any(vae.digest(self.root/"runs"/file) != value
                       for file, value in self.source["archives"].items())):
            raise ValueError("M7-2 sealed validation dependencies changed")
        return lock


def diagnostics(rt, bank, bundle, decision, refs):
    signals, _, prompts, chem = bundle
    result = {}
    for arm, model in rt.models.items():
        rule = decision["locked"][arm]

        def evaluate(v, **meta):
            return dict(fused=quick(choose(bank, rule, v), refs),
                        standalone=quick(standalone(bank, v), refs), **meta)

        out = dict(original=evaluate(signals[arm]))
        for label, alt in (("shuffle", shuffled(prompts)), ("candidate_only", [[] for _ in prompts])):
            v, info = verify(bank, alt, chem, model, rt.tokenizer, arm)
            out[label] = evaluate(v, abstained=info["abstained"])
        if arm == SYMBOLS:
            for label, mask in MASKS.items():
                v, info = verify(bank, prompts, chem, model, rt.tokenizer, arm, hidden=mask)
                out["mask_"+label] = evaluate(v, abstained=info["abstained"])
        result[arm] = out
    return result


def ceilings(bank, refs, missing=0):
    blank = [[] for _ in range(missing)]
    usable = [[s for s, ok in zip(g, flags, strict=True) if ok]
              for g, flags in zip(bank["groups"], bank["scorable"].tolist(), strict=True)]
    return dict(oracle(bank["groups"]+blank, refs), scorable=oracle(usable+blank, refs),
                valid_slots=int(bank["valid"].sum()), scorable_slots=int(bank["scorable"].sum()))


def outcomes(rt, pred, refs, excluded=0):
    cache, result = {}, {}
    for key, values in pred.items():
        ident = tuple(values)
        if ident not in cache:
            cache[ident] = dict(generation(values, refs, rt.data.train_smiles, rt.data.union, smoke=rt.smoke),
                                excluded=excluded)
        result[key] = cache[ident]
    return result


def variants(bank, signals, decision):
    rules = dict(decision["locked"], matched_smiles=decision["matched_smiles"],
                 without_verifier=dict(decision["locked"][SYMBOLS], d=0.),
                 production_no_verifier=dict(decision["chosen"], d=0.))
    pred = predictions(bank, signals, rules)
    pred["production"] = pred[decision["chosen"]["arm"]]
    return pred


def validation(rt):
    rows = rt.data.val[:512]
    desc, refs = ([r[k] for r in rows] for k in ("description", "smiles"))
    banks, dual, sha = rt.gen.validation(rows)
    choices = {}
    val = dict(generator_choice=rt.choice, generators=rt.panels, count=len(rows),
               split="val_len256[:512]", ids=[r["cid"] for r in rows], m6_bank_sha256=sha)
    for width, bank in [*banks.items(), ("ensemble", dual)]:
        bundle = rt.bundle(bank, desc)
        grid = surface(bank, refs, bundle[0])
        decision = decide(grid)
        values = variants(bank, bundle[0], decision)
        label = "ensemble" if width == "ensemble" else f"beam{width}"
        if width != "ensemble":
            choices[width] = decision
            values["raw"] = [g[0] for g in bank["groups"]]
        entry = val[label] = dict(grid=grid, decision=decision, oracle=ceilings(bank, refs),
                                  inference=bundle[1], generation=outcomes(rt, values, refs))
        if width != "ensemble":
            entry["sanity"] = diagnostics(rt, bank, bundle, decision, refs)
        else:
            entry["agreed_candidates"] = int(bank["agree"].sum())
        emit(validation=label, oracle=entry["oracle"]["exact_count"], chosen=decision["chosen"],
             hits={k: v["exact_count"] for k, v in entry["generation"].items()})
    val["single"] = single_decision(choices)
    val["greedy"] = rt.panels[rt.choice["generator"]]["greedy"]
    return val


def publish(rt):
    if (rt.path.exists() or rt.seal.exists() or any(rt.folder.glob("*_predictions.json"))
            or any((rt.folder/f).exists() for f in ("metrics.json", "chebi.json", "probes.json", "pcdes_zeroshot.json"))
            or any(any(t.folder.glob(name+"_*")) for t in (rt.gen.m7, rt.gen.m6)
                   for name in ("chebi", "pcdes", "probes"))):
        raise FileExistsError("A selection or held-out trace already exists")
    val = validation(rt)
    path = rt.folder/"validation.json"
    vae.write_json(path, val)
    single, dual = val["single"], val["ensemble"]["decision"]
    prod = dict(single=dict(single["chosen"], width=single["width"]),
                ensemble=dict(dual["chosen"], width=10, second_width=10))
    production_track = "ensemble" if prod["ensemble"]["J"] > prod["single"]["J"] else "single"
    lock = dict(production=prod, preferred_track=production_track, generator_choice=rt.choice,
                single=single, ensemble=dual, grid=GRID, source=rt.source, validation_ids=val["ids"],
                validation_sha256=vae.digest(path), m6_bank_sha256=val["m6_bank_sha256"], alpha=.6,
                track_rule="Max production validation J; ties single; report both regardless.",
                verifier="Within usable list, population SD floor .25, clip ±3; whole-prompt V=0 on overflow",
                final="One trace per corpus, shared ChEBI and PCDes denominators, no reselection",
                utc=datetime.now(timezone.utc).isoformat())
    vae.write_json(rt.path, lock)
    sha = vae.digest(rt.path)
    tmp = rt.seal.with_suffix(".tmp")
    tmp.write_text(sha+"\n", encoding="ascii")
    tmp.replace(rt.seal)
    rt.checked(sha)
    emit(weights_sha256=sha, production=prod, preferred_track=production_track)
    return sha

def trace(rt, name, rows, sha):
    lock = rt.checked(sha)
    desc = [r["description"] for r in rows]
    greedy, single, dual, text, hashes = rt.gen.locked(name, desc, lock["single"]["width"], sha)
    info = dict(weights_sha256=sha, hashes=hashes)
    path = rt.folder/(name+"_predictions.json")
    seal = path.with_suffix(".sha256")
    if not seal.exists():
        if path.exists():
            raise ValueError("Unsealed prediction trace")
        scores, timing, _, _ = rt.bundle(single, desc)
        sv = variants(single, scores, lock["single"])
        other, timing2, _, _ = rt.bundle(dual, desc)
        ev = variants(dual, other, lock["ensemble"])
        pred = dict(greedy=[g[0] for g in greedy["groups"]], raw=[g[0] for g in single["groups"]],
                    production_single=sv.pop("production"), **sv,
                    ensemble=ev["production"], ensemble_no_verifier=ev["production_no_verifier"],
                    ensemble_neuro_no_verifier=ev["without_verifier"],
                    ensemble_control=ev[CONTROL], ensemble_smiles=ev[SMILES], ensemble_neuro=ev[SYMBOLS],
                    ensemble_matched_smiles=ev["matched_smiles"])
        vae.write_json(path, dict(info=info, predictions=pred, inference=dict(single=timing, ensemble=timing2)))
        tmp = seal.with_suffix(".pending")
        tmp.write_text(vae.digest(path)+"\n", encoding="ascii")
        tmp.replace(seal)
    saved = read(path)
    if seal.read_text().strip() != vae.digest(path) or saved["info"] != info:
        raise ValueError("Changed locked prediction trace")
    stamp = dict(info, trace_sha256=vae.digest(path), inference=saved["inference"])
    return saved["predictions"], dict(single=single, ensemble=dual), text, stamp


def old_predictions(rt, name, rows):
    """Only after lock and trace: use archived outcomes, never tune/regenerate M6-2."""
    folder = rt.root/"runs/stage6_verifier"
    file = folder/(name+"_predictions.json")
    if not file.exists():
        return None
    if (vae.digest(folder/"metrics.json") != M6_REPORT or vae.digest(folder/"weights.json") != M6_WEIGHTS
            or vae.digest(file) != file.with_suffix(".sha256").read_text().strip()):
        raise ValueError("Changed historical prediction trace")
    previous = read(folder/"metrics.json")
    if name == "pcdes":
        path = folder/"pcdes_zeroshot.json"
        if vae.digest(path) != previous["pcdes_sha256"]:
            raise ValueError("Changed historical PCDes")
        old = read(path)["trace"]
    else:
        old = previous["chebi_trace"]
    saved = read(file)
    if (old["trace_sha256"] != vae.digest(file) or saved["info"]["weights_sha256"] != M6_WEIGHTS
            or saved["info"]["prompts_sha256"] != digest_json([r["description"] for r in rows])):
        raise ValueError("Unpaired M6-2 trace")
    output = saved["predictions"]["neuro_symbolic"]
    if name == "chebi" and quick(output, [r["smiles"] for r in rows])["exact_count"] != 911:
        raise ValueError("Wrong M6-2 comparator")
    return output


def panel(rt, rows, index, pred, banks, *, missing=(), previous=None):
    full = [rows[i] for i in index] + list(missing)
    refs, prompts = ([r[k] for r in full] for k in ("smiles", "description"))
    values = {k: [v[i] for i in index]+[""]*len(missing) for k, v in pred.items()}
    scores = outcomes(rt, values, refs, len(missing))
    ceiling = {}
    for key, bank in banks.items():
        view = dict(groups=[bank["groups"][i] for i in index],
                    valid=bank["valid"][index], scorable=bank["scorable"][index])
        ceiling[key] = ceilings(view, refs, len(missing))
    contrasts = [(SYMBOLS, SMILES), (SYMBOLS, "matched_smiles"), (SYMBOLS, "without_verifier"),
                 ("ensemble_neuro", "ensemble_matched_smiles"), ("ensemble_neuro", "ensemble_neuro_no_verifier"),
                 ("ensemble", "production_single"), ("ensemble", "ensemble_no_verifier"),
                 ("production_single", "production_no_verifier")]
    bases = [CONTROL]
    if previous is not None:
        values["m6_2"] = [previous[i] for i in index]+[""]*len(missing)
        bases.append("m6_2")
    contrasts.extend((a, b) for a in (CONTROL, SMILES, SYMBOLS, "production_single", "ensemble",
                                      "ensemble_neuro") for b in bases if a != b)
    paired, cache = {}, {}
    for a, b in contrasts:
        key = tuple(values[a]), tuple(values[b])
        if key not in cache:
            cache[key] = compare(values[a], values[b], refs, prompts)
        paired[a+"_vs_"+b] = cache[key]
    return dict(count=len(full), excluded=len(missing), generation=scores, oracle=ceiling,
                paired=paired, historical_trace_available=previous is not None)


def chebi(rt, sha):
    rt.checked(sha)
    if rt.smoke:
        rows = rt.data.val
        missing = [dict(smiles="CC", description="excluded")]
    else:
        path = rt.data.folder/"test_rdkit.jsonl"
        if vae.digest(path) != LOCK["data/chebi20/test_rdkit.jsonl"]:
            raise ValueError("Changed ChEBI test")
        raw = list(vae.read_rows(path))
        _, rows = vae.encode_rows(rt.data.tok, [], [r for r in raw if r["selfies"]], 256)
        missing = [r for r in raw if r.get("ids") is None]
        keys = {r["inchikey"] for r in raw}
        if (len(rows) != 3273 or len(missing) != 27 or not keys <= rt.data.deny
                or keys & rt.data.train_keys):
            raise ValueError("ChEBI denominator or key firewall changed")
    pred, banks, text, stamp = trace(rt, "chebi", rows, sha)
    old = None if rt.smoke else old_predictions(rt, "chebi", rows)
    result = dict(test_previously_seen=True, chebi_trace=stamp, paired={}, oracle={},
                  historical_trace_available=old is not None,
                  retrieval=dict(test_len256=retrieval(text, rt.gen.m7.chemicals(rows))))
    for split, extra in (("test_len256", []), ("test_rdkit", missing)):
        out = panel(rt, rows, list(range(len(rows))), pred, banks, missing=extra, previous=old)
        result[split] = out["generation"]
        for k in ("paired", "oracle"):
            result[k][split] = out[k]
        emit(split=split, exact={k: v["exact_count"] for k, v in result[split].items()})
    return result


def handwritten(rt, sha):
    rt.checked(sha)
    if rt.smoke:
        rows = [dict(rt.data.val[i % len(rt.data.val)], name=str(i)) for i in range(8)]
    else:
        from eval_hybrid_v2 import PROMPTS, TARGETS
        rows = [dict(name=k, smiles=sm, description=desc)
                for (k, sm), desc in zip(TARGETS, PROMPTS, strict=True)]
        if len(rows) != 8:
            raise ValueError("Wrong probe count")
    pred, banks, _, stamp = trace(rt, "probes", rows, sha)
    result = probes(pred, banks["single"]["groups"], banks["single"]["scorable"], rows)
    extra = probes({"ensemble": pred["ensemble"]}, banks["ensemble"]["groups"], banks["ensemble"]["scorable"], rows)
    for out, coverage in zip(result, extra, strict=True):
        out["ensemble_in_bank"] = coverage["reference_in_bank"]
        out["ensemble_scorable"] = coverage["reference_scorable"]
    return dict(probes=result, probe_trace=stamp,
                probe_hits={key: sum(r[key]["exact_match"] for r in result) for key in pred})


def pcdes(rt, sha):
    lock = rt.checked(sha)
    if rt.smoke:
        rows, strict, info = rt.data.val, [0, 1], {}
    else:
        from eval_m6_2 import external_rows
        # Reuse the exact M6 selection manifest. Encode target IDs anew for
        # v4 retrieval, never use them to construct candidate features.
        rows, strict, info = external_rows(SimpleNamespace(root=rt.root, data=rt.gen.m6.data, audit=rt.audit))
        _, rows = vae.encode_rows(rt.data.tok, [], rows, 256)
        if (len(rows) != 583 or len(strict) != 570 or not {r["inchikey"] for r in rows} <= rt.data.deny):
            raise ValueError("PCDes denominator or key firewall changed")
        info["v4_oov_rows"] = sum(rt.data.tok.unk_id in r["ids"] for r in rows)
    pred, banks, text, stamp = trace(rt, "pcdes", rows, sha)
    previous = None if rt.smoke else old_predictions(rt, "pcdes", rows)
    mol = rt.gen.m7.chemicals(rows)
    result = dict(weights_sha256=sha, production=lock["production"], retuned=False, trace=stamp, **info)
    for name, index in (("paired_disjoint", list(range(len(rows)))), ("all_disjoint", strict)):
        out = panel(rt, rows, index, pred, banks, previous=previous)
        result[name] = dict(out, retrieval=retrieval(text[index], mol[index]))
        emit(split=name, exact={k: v["exact_count"] for k, v in out["generation"].items()})
    return dict(result, complete=True)


@torch.no_grad()
def final(rt, sha):
    lock = rt.checked(sha)
    folder = rt.folder
    if (folder/"metrics.json").exists():
        raise FileExistsError("M7-2 final is complete; do not re-evaluate")
    start = time.monotonic()
    result = dict(weights_sha256=sha, production=lock["production"], preferred_track=lock["preferred_track"],
                  training=rt.training, clean_training=read(rt.root/"runs"/CLEAN/"metrics.json"),
                  groups=rt.audit, oof=rt.oof, val_512=read(folder/"validation.json"),
                  novelty_reference="ChEBI train_no_leak", novelty_union="train_no_leak + m7_paired_clean",
                  test_previously_seen=True, seed=42, smoke=rt.smoke)
    for name, process in (("chebi", chebi), ("probes", handwritten), ("pcdes_zeroshot", pcdes)):
        rt.checked(sha)
        path = folder/(name+".json")
        seal = path.with_suffix(".sha256")
        if not path.exists():
            vae.write_json(path, dict(process(rt, sha), weights_sha256=sha))
            seal.write_text(vae.digest(path)+"\n", encoding="ascii")
        output = read(path)
        if output["weights_sha256"] != sha or vae.digest(path) != seal.read_text().strip():
            raise ValueError("Changed locked partial report")
        key, corpus = {"chebi": ("chebi_trace", "chebi"), "probes": ("probe_trace", "probes"),
                       "pcdes_zeroshot": ("trace", "pcdes")}[name]
        stamp = output[key]
        pred = folder/(corpus+"_predictions.json")
        if (stamp["weights_sha256"] != sha or stamp["trace_sha256"] != vae.digest(pred)
                or stamp["trace_sha256"] != pred.with_suffix(".sha256").read_text().strip()):
            raise ValueError("Changed underlying prediction trace")
        if name != "pcdes_zeroshot":
            result.update(output)
    rt.checked(sha)
    result.update(complete=True, pcdes_sha256=vae.digest(folder/"pcdes_zeroshot.json"),
                  final_seconds=time.monotonic()-start)
    vae.write_json(folder/"metrics.json", result)
    emit(complete=True, metrics_sha256=vae.digest(folder/"metrics.json"), pcdes_sha256=result["pcdes_sha256"])
    return result


def smoke(root):
    from eval_m7_1_val import evaluate
    from train_hybrid_v4 import train, data_v4
    from train_hybrid_v4_clean import Clean, fit, preview_clean
    from train_verifier_v2 import train as fit_arm
    train(data_v4(root, True))
    for drop in (False, True):
        evaluate(data_v4(root, True), drop=drop)
    fit(Clean(data_v4(root, True)))
    preview_clean(data_v4(root, True))
    for arm in ARMS:
        fit_arm(root, arm, smoke=True)
    with torch.no_grad():
        rt = Experiment(root, smoke=True)
        sha = publish(rt)
        result = final(rt, sha)
    assert result["test_rdkit"][CONTROL]["excluded"] == 1 and len(result["probes"]) == 8
    return rt, sha


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--validation-only", action="store_true")
    mode.add_argument("--final", metavar="WEIGHTS_SHA256")
    p.add_argument("--workers", type=int, default=32, choices=range(1, 49))
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as d:
            smoke(Path(d))
    else:
        import fcntl
        root = Path(os.environ["WORK_ROOT"])
        os.environ["HF_HUB_OFFLINE"] = "1"
        folder = root/"runs"/RUN
        with (folder/"eval.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.final and args.final != (folder/"weights.lock.sha256").read_text().strip():
                p.error("Final requires the previously published validation digest")
            with get_context("fork").Pool(args.workers) as workers, torch.no_grad():
                vae.set_seed(42)
                rt = Experiment(root, workers)
                if args.validation_only:
                    publish(rt)
                else:
                    final(rt, args.final)
