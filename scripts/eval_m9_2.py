"""One validation lock, then one restartable prompt-only trace per held-out corpus."""
import argparse
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

import eval_m8_2 as m8
import m7_fusion as fusion
import m7_verifier as verifier
import m9_2_verifier as v3
import train_m9_2 as train
from eval_onmanifold_rerank import reencode
from m6_fold_bank import digest_json, generate_bank
from m6_fusion import shuffled
from m6_metrics import compare, generation, oracle, quick
from m6_panels import probes
from m6_runtime import LOCK, Runtime, _consensus
from m9_data import read_rows, sha, space
from stage3 import emit, vae
from train_align import retrieval
from train_align_v5 import embed_text

RUN = "stage9_m9_2"
M82_LOCK = "d209de2be316d2ba3279392b94dc0d2da8ad594b345f2398d7e4244277747514"
M82_REPORT = "cb49b1de2b95f255104cfeaab4f4b3e4480001fdbaf7433ee0036d4926fcb91d"
HITS = dict(sft_raw10=1068, sft_marginal=1078, sft_rdkit=1146)
TRACKS = ("pure", "space", "neuro", "smiles")
CRITERION = ("val_512 only: maximize canonical Exact, then bit Morgan, then first in grid. "
             "Pure: greedy, raw10, raw16, aug16, marginal (raw sequence logsumexp, equal priors). "
             "B16 fusion: LM multipliers .125/.25/.5/1, Align v5 weight 1, M7 b and d grid. "
             "d=0 for space, positive for matched v3 arms. No diagnostic selects a rule.")
sealed = m8.sealed


def source_hash():
    paths = ["configs/verifier_v2.yaml", "src/t2s/models/verifier.py", "src/t2s/utils/symbolic.py",
             "src/t2s/models/dual_space_generator.py", "src/t2s/models/hybrid_decoder.py"]
    paths += ["scripts/"+p+".py" for p in (
        "eval_m9_2", "train_m9_2", "m9_2_verifier", "m7_verifier", "m7_fusion", "m6_fusion",
        "m6_fold_bank", "m6_runtime", "m6_metrics", "m6_panels", "eval_m8_2", "eval_m8_1",
        "eval_onmanifold_rerank", "train_align_v5", "eval_hybrid_v2")]
    return digest_json({p: sha(vae.ROOT/p) for p in paths})


def select(pred, bank, signals, refs, *, pure_candidates=m8.PURE):
    pure = max(pure_candidates, key=lambda k: m8.legacy.quality(quick(pred[k], refs)))
    rules, grid = dict(pure=pure), {}
    for key, arm in (("space", fusion.CONTROL), ("neuro", fusion.SYMBOLS), ("smiles", fusion.SMILES)):
        grid[key] = []
        for lm in (.125, .25, .5, 1.):
            for rule in fusion._rules("single"):
                if rule["arm"] != arm:
                    continue
                rule.update(lm=lm)
                values = fusion.choose(bank, rule, signals.get(arm))
                grid[key].append(dict(rule=rule, **quick(values, refs)))
        rules[key] = max(grid[key], key=m8.legacy.quality)["rule"]
    return rules, grid


def apply(pred, bank, signals, rules):
    pred["pure"] = pred[rules["pure"]]
    for name in TRACKS[1:]:
        rule = rules[name]
        pred[name] = fusion.choose(bank, rule, signals.get(rule["arm"]))


def scores(rt, pred, refs):
    out, cache = {}, {}
    for k, values in pred.items():
        key = tuple(values)
        if key not in cache:
            cache[key] = generation(values, refs, rt.data.train_smiles, rt.data.union, smoke=rt.smoke)
        out[k] = cache[key]
    return out


class Study:
    chemicals = Runtime.chemicals

    def __init__(self, root, workers=None, smoke=False):
        self.root, self.workers, self.smoke = root, workers, smoke
        self.folder = root/"runs"/RUN
        self.folder.mkdir(exist_ok=True, parents=True)
        self.path, self.seal = self.folder/"weights.json", self.folder/"weights.lock.sha256"
        self.h = train.Run(root, smoke)
        report = train.restore(self.h)
        self.h.net.eval().requires_grad_(False)
        self.data, self.align = self.h.data, self.h.align
        self.tok, self.models, arms = v3.load_models(root, smoke)
        self.source = dict(generator=report["best_sha256"], training=sha(self.h.report), code=source_hash(),
                           verifier={k: v["best_sha256"] for k, v in arms.items()},
                           groups=arms[v3.NEURO]["source"], smoke=smoke,
                           versions={k: version(k) for k in ("torch", "selfies", "numpy", "rdkit")})
        if not smoke:
            self.source["versions"]["transformers"] = version("transformers")
            self.data.train_smiles = {r["smiles"] for r in vae.read_rows(root/train.enum.TRAIN)}
            self.data.union = self.data.train_smiles | {r["smiles"] for r in read_rows(root, "paired")}

    def checked(self, expected):
        lock, actual = sealed(self.path, seal=self.seal)
        val, digest = sealed(self.folder/"validation.json")
        if (actual != expected or self.source != lock["source"] or lock["validation_sha256"] != digest
                or val["rules"] != lock["rules"] or source_hash() != self.source["code"]
                or sha(self.h.report) != self.source["training"]):
            raise ValueError("Validation lineage or requested lock changed")
        for name, pin in val["cursors"].items():
            if sha(self.folder/("val_"+name+".progress.json")) != pin:
                raise ValueError("Changed validation cursor")
        return lock

    def status(self, phase, decoder=None, key=None, result=None):
        display = {}
        if result:
            for panel_name in ("test_len256", "test_rdkit", "pcdes_583", "pcdes_570"):
                block = result[panel_name]["generation"]
                display[panel_name] = {k: block[k]["exact_match"] for k in TRACKS}
        vae.write_json(self.folder/"status.json", dict(phase=phase, decoder=decoder,
                       weights_sha256=key, complete=bool(result), scores=display))

    def heldout_plan(self, rules):
        """M9-2 archives every pure track. Subclasses can restrict decoding to locked rules."""
        return dict(m8.SEARCH)

    @torch.no_grad()
    def search(self, split, descriptions, lock=None):
        if split == "val":
            if lock or self.seal.exists() or self.path.exists():
                raise ValueError("Already locked")
            plan = {**m8.SEARCH, **m8.DROP}
        elif split in ("chebi", "pcdes", "probes"):
            plan = self.heldout_plan(self.checked(lock)["rules"])
        else:
            raise ValueError("Unexpected split")
        rows = [dict(text=t) for t in descriptions]
        tokens = self.align.tokenize(rows)
        text = embed_text(self.align, rows, projected=True)
        banks, cursors = {}, {}
        for name, (width, mode, drop) in plan.items():
            if not self.smoke:
                space(self.root, 1)
            path = self.folder/f"{split}_{name}.progress.json"
            identity = dict(prompts=digest_json(descriptions), source=digest_json(self.source), width=width,
                            split=split, name=name, mode=mode, drop=drop, alpha=.6, lock=lock)
            decoder = SimpleNamespace(training=False, decode_beam=partial(
                self.h.net.decode_beam, mode_id=mode, drop_bridge=drop))
            emit(run=RUN, phase=split, decoder=name, count=len(rows))
            self.status(split, name, lock)
            banks[name] = generate_bank(self.h, decoder, dict(tokens=tokens), len(rows), beam=width,
                                        progress=path, identity=identity, drop=drop, workers=self.workers, slots=1024)
            cursors[name] = sha(path)
        pred = {k: [row[0] for row in b["groups"]] for k, b in banks.items() if k != "aug10"}
        if "aug10" in banks:
            pred["marginal"] = m8.marginalize(banks["raw10"], banks["aug10"], self.workers)
        bank = banks["raw16"]
        cos, mask = reencode(self.data, bank["groups"], text.to(self.data.device), workers=self.workers)
        if not torch.equal(mask, bank["scorable"]):
            raise ValueError("Wrong native re-encoding mask")
        votes = (self.workers.map(_consensus, bank["groups"], 8) if self.workers else
                 list(map(_consensus, bank["groups"])))
        bank.update(cos=cos, mbr=torch.tensor(votes))
        signals, telemetry, prompts, chem = verifier.score(bank, descriptions, self.models, self.tok, self.workers)
        if split == "val":
            diagnostics = {"prompt_shuffle": (shuffled(prompts), ()), "candidate_only": ([[]]*len(rows), ()),
                           "mask_stereo": (prompts, fusion.MASKS["stereo"]),
                           "mask_comp": (prompts, fusion.MASKS["composition"])}
            for key, (prompt, hidden) in diagnostics.items():
                arm = fusion.SYMBOLS
                signals[key], telemetry[key] = verifier.verify(
                    bank, prompt, chem, self.models[arm], self.tok, arm, hidden=hidden)
        return pred, bank, signals, telemetry, cursors, text

    @torch.no_grad()
    def validate(self):
        if self.seal.exists():
            key = self.seal.read_text().strip()
            self.checked(key)
            return key
        if any(next(self.folder.glob(k+"*"), None) for k in ("chebi", "pcdes", "probes", "metrics")):
            raise ValueError("Refuse validation after held-out activity")
        rows = self.data.rows["val_512"]
        if not self.smoke and len(rows) != 512:
            raise ValueError("Changed validation membership")
        desc, refs = ([r[k] for r in rows] for k in ("description", "smiles"))
        pred, bank, signals, telemetry, cursors, text = self.search("val", desc)
        rules, grid = select(pred, bank, signals, refs)
        apply(pred, bank, signals, rules)
        for key in ("prompt_shuffle", "candidate_only", "mask_stereo", "mask_comp"):
            pred[key] = fusion.choose(bank, rules["neuro"], signals[key])
        standalone = {k: quick(fusion.standalone(bank, v), refs) for k, v in signals.items()}
        val = dict(count=len(rows), generation=scores(self, pred, refs), oracle16=oracle(bank["groups"], refs),
                   rules=rules, grid=grid, verifier=telemetry, standalone=standalone, cursors=cursors,
                   prompts_sha256=digest_json(desc), retrieval=self.recall(rows, text))
        path = self.folder/"validation.json"
        if path.with_suffix(".sha256").exists():
            prior, digest = sealed(path)
            if any(prior[k] != val[k] for k in ("cursors", "rules", "prompts_sha256", "grid")):
                raise ValueError("Inconsistent validation replay")
        else:
            _, digest = sealed(path, val)
        lock = dict(rules=rules, validation_sha256=digest, criterion=CRITERION, source=self.source,
                    test_previously_seen=True, utc=datetime.now(timezone.utc).isoformat())
        _, key = sealed(self.path, lock, self.seal)
        self.checked(key)
        self.status("sealed", key=key)
        emit(run=RUN, phase="sealed", weights_sha256=key, rules=rules)
        return key

    def trace(self, name, descriptions, key):
        lock = self.checked(key)
        path = self.folder/(name+"_predictions.json")
        identity = dict(weights_sha256=key, prompts_sha256=digest_json(descriptions), corpus=name)
        if not path.with_suffix(".sha256").exists():
            pred, bank, signals, telemetry, cursors, _ = self.search(name, descriptions, key)
            apply(pred, bank, signals, lock["rules"])
            sealed(path, dict(identity=identity, predictions=pred, groups=bank["groups"],
                              scorable=bank["scorable"].tolist(), cursors=cursors, telemetry=telemetry))
        result, digest = sealed(path)
        plan = set(self.heldout_plan(lock["rules"]))
        expected = (plan - {"aug10"}) | set(TRACKS)
        if "aug10" in plan:
            expected.add("marginal")
        if (result["identity"] != identity or set(result["predictions"]) != expected
                or set(result["cursors"]) != plan):
            raise ValueError("Trace identity changed")
        for decoder, pin in result["cursors"].items():
            if sha(self.folder/f"{name}_{decoder}.progress.json") != pin:
                raise ValueError("Trace cursor drift")
        return result, digest

    @torch.no_grad()
    def recall(self, rows, text=None):
        if text is None:
            text = embed_text(self.align, [dict(text=r["description"]) for r in rows], projected=True)
        encoded = [dict(r, ids=torch.as_tensor(self.data.tok.encode(r["selfies"], max_len=384)))
                   for r in rows]
        return retrieval(text, self.chemicals(encoded))


def archives(rt, key, rows, short):
    subset = [rows[i] for i in short]
    historical = m8.historical(rt, key, subset)
    archive = {k: historical[k] for k in (
        "m7_"+fusion.SYMBOLS, "m7_ensemble_neuro", "m8_1_exact_only_space")}
    if rt.smoke:
        return m8.expand_archive(archive, short, len(rows))
    folder = rt.root/"runs"/m8.RUN
    if sha(folder/"metrics.json") != M82_REPORT or sha(folder/"weights.json") != M82_LOCK:
        raise ValueError("Archived M8-2 report/lock drift")
    saved, digest = sealed(folder/"chebi_predictions.json")
    expected = dict(weights_sha256=M82_LOCK, corpus="chebi",
                    prompts_sha256=digest_json([r["description"] for r in rows]))
    if saved["identity"] != expected or digest != v3.read(folder/"metrics.json")["chebi_trace"]["trace_sha256"]:
        raise ValueError("Unpaired M8-2 trace")
    result = {}
    for name, values in archive.items():
        # M7/M8-1 did not predict the extra 27. Preserve nulls and do not
        # describe blank-padded sensitivity as a measured full-panel baseline.
        result[name] = m8.expand_archive({name: values}, short, len(rows))[name]
    for name, hits in HITS.items():
        values = saved["predictions"][name]
        if len(values) != 3300 or quick([values[i] for i in short],
                                        [r["smiles"] for r in subset])["exact_count"] != hits:
            raise ValueError("Wrong M8-2 comparison")
        result["m8_2_"+name] = values
    return result


def panel(rt, rows, trace, idx, archive=None):
    def take(values):
        if len(values) != len(rows):
            raise ValueError("Prediction/reference cardinality drift")
        return [values[i] for i in idx]
    pred = {k: take(v) for k, v in trace["predictions"].items()}
    refs, prompts = ([rows[i][k] for i in idx] for k in ("smiles", "description"))
    result = dict(count=len(idx), indices_sha256=digest_json(idx), generation=scores(rt, pred, refs),
                  oracle16=oracle(take(trace["groups"]), refs))
    if archive:
        result.update(paired={}, blank_padded_sensitivity={}, historical_exact={})
        for base, old in archive.items():
            dest = ("blank_padded_sensitivity" if len(idx) == 3300 and not base.startswith("m8_2_")
                    else "paired")
            baseline = take(old)
            result["historical_exact"][base] = quick(baseline, refs)["exact_count"]
            for arm in TRACKS:
                result[dest][arm+"_vs_"+base] = compare(pred[arm], baseline, refs, prompts)
    return result


def heldout(rt, key):
    lock = rt.checked(key)
    path = rt.folder/"metrics.json"
    if path.with_suffix(".sha256").exists():
        result, _ = sealed(path)
        if result["weights_sha256"] != key:
            raise ValueError("Completed with another lock")
        for name, digest in result["traces"].items():
            if sealed(rt.folder/(name+"_predictions.json"))[1] != digest:
                raise ValueError("Changed prediction archive")
        rt.status("complete", key=key, result=result)
        return result
    if rt.smoke:
        rows = rt.data.val
        short = list(range(len(rows)))
        probes8 = [dict(rows[i % len(rows)], name=str(i)) for i in range(8)]
        pc, strict = rows, short
    else:
        source = "data/chebi20/test_rdkit.jsonl"
        if sha(rt.root/source) != LOCK[source]:
            raise ValueError("Changed historical ChEBI input")
        rows = list(vae.read_rows(rt.root/source))
        from prepare_m8_2_enum import eligible
        short = eligible(rows, rt.data.tok, 256)
        from eval_hybrid_v2 import TARGETS, PROMPTS
        probes8 = [dict(name=k, smiles=s, description=t) for (k, s), t in zip(TARGETS, PROMPTS, strict=True)]
        pc = [dict(r, description=r["text"]) for r in read_rows(rt.root, "pcdes_583")]
        strict_ids = [r["index"] for r in read_rows(rt.root, "pcdes_570")]
        strict = [i for i, r in enumerate(pc) if r["index"] in set(strict_ids)]
        if ((len(rows), len(short), len(pc), len(strict), len(probes8)) != (3300, 3273, 583, 570, 8)
                or [pc[i]["index"] for i in strict] != strict_ids
                or not {r["inchikey"] for r in rows+pc} <= rt.data.deny):
            raise ValueError("Changed test membership or firewall")
    traces = {}
    def predict(split, data):
        record, traces[split] = rt.trace(split, [r["description"] for r in data], key)
        return record
    chebi = predict("chebi", rows)
    archive = archives(rt, key, rows, short)
    results = dict(test_len256=panel(rt, rows, chebi, short, archive),
                   test_rdkit=panel(rt, rows, chebi, list(range(len(rows))), archive))
    hand = predict("probes", probes8)
    results["probes"] = probes(hand["predictions"], hand["groups"], torch.tensor(hand["scorable"]), probes8)
    record = predict("pcdes", pc)
    results.update(pcdes_583=panel(rt, pc, record, list(range(len(pc)))),
                   pcdes_570=panel(rt, pc, record, strict),
                   retrieval=dict(test_len256=rt.recall([rows[i] for i in short]),
                                  pcdes_570=rt.recall([pc[i] for i in strict])))
    val, _ = sealed(rt.folder/"validation.json")
    results.update(complete=True, test_previously_seen=True, weights_sha256=key, rules=lock["rules"],
                   val_512=val["generation"], traces=traces, paired_bootstraps=10000,
                   novelty_reference="M0 train_no_leak; union adds M9 paired",
                   paired_note="Full 3300 M7/M8-1 sensitivity pads 27 missing predictions; not observed.")
    rt.checked(key)
    result = sealed(path, results)[0]
    rt.status("complete", key=key, result=result)
    return result


def smoke(root):
    train.train(root, smoke=True)
    v3.smoke_test(root)
    rt = Study(root, smoke=True)
    key = rt.validate()
    result = heldout(rt, key)
    assert result == heldout(rt, key) and len(result["probes"]) == 8
    return rt, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke-test", action="store_true")
    group.add_argument("--validate", action="store_true")
    group.add_argument("--locked", metavar="SHA256")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke(Path(tmp))
    else:
        root = Path(os.environ["WORK_ROOT"])
        with train.exclusive(root, RUN), get_context("forkserver").Pool(args.workers) as pool:
            study = Study(root, pool)
            if args.validate:
                study.validate()
            else:
                heldout(study, args.locked)
