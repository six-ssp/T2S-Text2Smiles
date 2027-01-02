"""One SHA-bound PCDes validation policy, one reference-free 3,000-line decode."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

import eval_m9_2 as prior
import m6_metrics as metrics
import m7_fusion as fusion
import m9_3_verifier as verifier
import prepare_m9_3_pcdes as pc
import train_m9_3 as train
import train_m9_3_align as align
from m6_fold_bank import digest_json
from m6_splits import normalize_text
from m9_data import read_rows, sha, write_json
from stage3 import read_pt, vae
from train_align_v5 import embed_text, _mol

RUN = "stage9_m9_3"
OLD_REPORT = "8c067ca32d7e6db697c9ea9affbc406707c4bb98df6ab742db49ca6bfa6bf6e2"
OLD_LOCK = "3174cd67a335dd69bfa1a932add88a575eed005abafaabf7a0d1dd1a6a144253"
sealed = prior.sealed
TRACKS = (*prior.TRACKS, "raw16")
PURE = ("raw10", "raw16", "marginal")
CRITERION = ("val_512 only: maximize canonical Exact, then bit Morgan, then first in grid. "
             "Pure: raw10, raw16, marginal (raw logsumexp, equal priors). Greedy and aug16 diagnostic only. "
             "B16 fusion: LM multipliers .125/.25/.5/1, Align-PCDes 1, M7 b and d grid. "
             "d=0 for space, positive for matched PCDes arms. No diagnostic selects a rule.")


class Study(prior.Study):
    """Reuse M9-2's exact validation grid, beam implementation and content-addressed trace."""
    def __init__(self, root, workers=None, smoke=False):
        self.root, self.workers, self.smoke = root, workers, smoke
        self.folder = root/"runs"/RUN
        self.folder.mkdir(exist_ok=True, parents=True)
        self.path, self.seal = self.folder/"weights.json", self.folder/"weights.lock.sha256"
        self.h = train.Run(root, smoke, replay=False)
        report = train.restore(self.h)
        self.h.net.eval().requires_grad_(False)
        self.data, self.align = self.h.data, self.h.align
        self.zero = deepcopy(self.align, {id(self.data): self.data})
        info = pc.read(root/"runs"/align.RUN/"metrics.json")
        best = root/"checkpoints"/align.RUN/"best.pt"
        if (not info["training_complete"] or info["best_sha256"] != sha(best)
                or info["source"] != self.data.source or self.align.limit != 384):
            raise ValueError("Wrong PCDes alignment")
        state = read_pt(best)
        if (state["epoch"] != info["best_epoch"] or state["config"] != info["config"]
                or state["extra"]["source"] != info["source"]):
            raise ValueError("Wrong alignment selection")
        self.align.load_state_dict(state["model"])
        self.tok, self.models, arms = verifier.load_models(root, smoke)
        self.source = dict(generator=report["best_sha256"], training=sha(self.h.report), code=prior.source_hash(),
                           alignment=info["best_sha256"], parents=pc.PARENTS, evaluation=sha(Path(__file__)),
                           data=self.data.source, generator_code=sha(Path(train.__file__)),
                           verifier={k: v["best_sha256"] for k, v in arms.items()},
                           groups=arms[verifier.NEURO]["source"], smoke=smoke,
                           versions={k:version(k) for k in ("torch","selfies","numpy","rdkit")})
        self.data.train_smiles = {r["smiles"] for r in self.data.train}
        if not smoke:
            self.source["versions"]["transformers"] = version("transformers")
            self.data.union = self.data.train_smiles.copy()
            # The upstream firewall covered PCDes test, not PCDes train/val.
            # Quantify that distinction without reading any test prompt or label.
            splits = {"train": self.data.train, "val": self.data.val, "val_512": self.data.val[:512]}
            wanted = {r["inchikey"] for rows in splits.values() for r in rows}
            exposure = {}
            for name in ("paired", "unlabeled"):
                seen = set()
                for r in read_rows(root, name):
                    if name == "paired":
                        self.data.union.add(r["smiles"])
                    if r["inchikey"] in wanted:
                        seen.add(r["inchikey"])
                exposure[name] = {k:sum(r["inchikey"] in seen for r in rows) for k,rows in splits.items()}
            self.source["upstream_row_exposure"] = exposure

    def checked(self, expected):
        if not expected or self.source["evaluation"] != sha(Path(__file__)):
            raise ValueError("Require exact seal and unchanged evaluation")
        return super().checked(expected)

    def heldout_plan(self, rules):
        # One shared B16 bank for all three rerankers, the Raw comparison and oracle.
        # Never run a non-winning pure alternative or an ablation on the test set.
        winner = rules["pure"]
        if winner not in PURE:
            raise ValueError("Unknown locked pure rule")
        names = {"raw16", winner}
        if winner == "marginal":
            names.update(("raw10", "aug10"))
        return {k:v for k,v in prior.m8.SEARCH.items() if k in names}

    def status(self, phase, decoder=None, key=None, result=None):
        tables = {}
        if result:
            for name, recalls in result["retrieval"].items():
                panel = result[name]
                tables[name] = dict(count=panel["count"], retrieval=recalls,
                                    oracle=panel["oracle16"]["exact_match"],
                                    exact={k:v["exact_match"] for k,v in panel["generation"].items()})
        write_json(self.folder/"status.json", dict(phase=phase, decoder=decoder,
                   weights_sha256=key, complete=bool(result), tables=tables))

    @torch.no_grad()
    def validate(self):
        if self.seal.exists():
            key = self.seal.read_text().strip()
            self.checked(key)
            return key
        if any(next(self.folder.glob(k+"*"), None) for k in ("pcdes", "metrics")):
            raise ValueError("Refuse validation after test activity")
        rows = self.data.rows["val_512"]
        if not self.smoke and len(rows) != 512:
            raise ValueError("Wrong validation membership")
        desc, refs = ([r[k] for r in rows] for k in ("description","smiles"))
        pred, bank, signals, telemetry, cursors, text = self.search("val", desc)
        rules, grid = prior.select(pred, bank, signals, refs, pure_candidates=PURE)
        prior.apply(pred, bank, signals, rules)
        for k in ("prompt_shuffle","candidate_only","mask_stereo","mask_comp"):
            pred[k] = fusion.choose(bank, rules["neuro"], signals[k])
        standalone = {k:metrics.quick(fusion.standalone(bank, v), refs) for k, v in signals.items()}
        val = dict(count=len(rows), generation=prior.scores(self, pred, refs),
                   oracle16=metrics.oracle(bank["groups"], refs), rules=rules, grid=grid, verifier=telemetry,
                   standalone=standalone, cursors=cursors, prompts_sha256=digest_json(desc),
                   retrieval=self.recall(rows, text), indices=[r.get("index", i) for i,r in enumerate(rows)])
        path = self.folder/"validation.json"
        if path.with_suffix(".sha256").exists():
            old, digest = sealed(path)
            if any(old[k] != val[k] for k in ("cursors", "rules", "prompts_sha256", "grid")):
                raise ValueError("Inconsistent validation replay")
        else:
            _, digest = sealed(path, val)
        lock = dict(rules=rules, validation_sha256=digest, criterion=CRITERION, source=self.source,
                    prior_570_report=OLD_REPORT, test_prompts_used_for_selection=False,
                    utc=datetime.now(timezone.utc).isoformat())
        _, key = sealed(self.path, lock, self.seal)
        self.checked(key)
        self.status("sealed", key=key)
        print(dict(weights_sha256=key, rules=rules), flush=True)
        return key


def test_inputs(rt, key):
    rt.checked(key)
    if rt.smoke:
        rows = [dict(r, index=i, eligible=True) for i, r in enumerate(rt.data.val)]
        return rows, {name:list(range(len(rows))) for name in
                      ("pcdes_test_eligible","pcdes_test_2998","pcdes_test_3000","pcdes_570")}
    strings, texts = (pc.lines(rt.root, name, 15000) for name in (pc.SMILES, pc.TEXT))
    rows = [pc.convert(i, strings[i], texts[i], rt.data.tok) for i in pc.SPLITS["test"]]
    strict = pc.read(rt.root/pc.CACHE/"manifest.json")["indices"]["pcdes_570"]
    if ([r["index"] for r in rows if strings[r["index"]] == "*"] != pc.WILD
            or len(set(strict)) != 570 or any(r["inchikey"] and r["inchikey"] not in rt.data.deny for r in rows)):
        raise ValueError("Changed KV-PLM membership or firewall")
    panels = dict(pcdes_test_eligible=[i for i,r in enumerate(rows) if r["eligible"]],
                  pcdes_test_2998=[i for i,r in enumerate(rows) if r["index"] not in pc.WILD],
                  pcdes_test_3000=list(range(3000)), pcdes_570=[i-12000 for i in strict])
    if len(panels["pcdes_test_2998"]) != 2998:
        raise ValueError("Wrong nominal non-wildcard count")
    return rows, panels


def archive(rt, key, strict):
    rt.checked(key)
    if rt.smoke:
        return [""]*len(strict)
    folder = rt.root/"runs"/prior.RUN
    if sha(folder/"metrics.json") != OLD_REPORT or sha(folder/"weights.json") != OLD_LOCK:
        raise ValueError("Prior result drift")
    old, digest = sealed(folder/"pcdes_predictions.json")
    rows = list(read_rows(rt.root,"pcdes_583"))
    ids = {r["index"]: i for i,r in enumerate(rows)}
    if (digest != pc.read(folder/"metrics.json")["traces"]["pcdes"] or len(ids) != 583
            or old["identity"] != dict(weights_sha256=OLD_LOCK, corpus="pcdes",
                prompts_sha256=digest_json([r["text"] for r in rows]))
            or any(rows[ids[r["index"]]][k] != r[k] for r in strict for k in ("smiles","text"))):
        raise ValueError("Prior PCDes trace mismatch")
    pred = [old["predictions"]["space"][ids[r["index"]]] for r in strict]
    if metrics.quick(pred, [r["smiles"] for r in strict])["exact_count"] != 72:
        raise ValueError("Expected 72/570 frozen Align-v5 zero-shot hits")
    return pred


def paired(a, b, refs, texts):
    # Tied misses remain in every bootstrap sample, never fabricate a reference.
    diff = np.array([int(bool(r) and metrics.canonical(x)==r)-int(bool(r) and metrics.canonical(y)==r)
                     for x,y,r in zip(a,b,refs,strict=True)])
    labels = {}
    idx = np.array([labels.setdefault(normalize_text(t),len(labels)) for t in texts])
    size, total = np.bincount(idx), np.bincount(idx, weights=diff)
    rng = np.random.default_rng(42)
    draws = np.empty(10000)
    for start in range(0,len(draws),256):
        out = draws[start:start+256]
        sample = rng.integers(len(size),size=(len(out),len(size)))
        out[:] = total[sample].sum(1)/size[sample].sum(1)
    return dict(count=len(diff), rescues=int((diff>0).sum()), regressions=int((diff<0).sum()),
                mcnemar_p=metrics._mcnemar(diff), exact_delta=float(diff.mean()),
                exact_ci=np.quantile(draws,[.025,.975]).tolist(), clusters=len(size),
                paired_cluster_bootstraps=len(draws), seed=42)


def panel(rt, rows, trace, idx, previous=None):
    part = [rows[i] for i in idx]
    n = len(part)
    refs, texts = ([r[k] for r in part] for k in ("smiles","text"))
    good = [i for i,r in enumerate(refs) if r and texts[i]]
    refs = [ref if text else None for ref,text in zip(refs,texts,strict=True)]
    def take(seq):
        return [seq[i] for i in good]
    valid_refs = take(refs)
    groups = [trace["groups"][i] for i in idx]
    oracle = metrics.oracle(take(groups), valid_refs)
    fraction = len(good)/n
    for field in ("exact_match","morgan_fts","maccs_fts"):
        oracle[field] *= fraction
    oracle.update(count=n)
    pred = {k:[trace["predictions"][k][i] or "" for i in idx] for k in TRACKS}
    scores = {}
    for k, raw in pred.items():
        valid = [metrics.canonical(x) or "" for x in take(raw)]
        gen = metrics.generation(valid, valid_refs, rt.data.train_smiles, rt.data.union, smoke=rt.smoke)
        for field in ("bleu2", "bleu4", "levenshtein"):
            gen[field+"_defined"] = gen[field]
            gen[field] *= fraction
        for field in ("morgan_fts","maccs_fts","rdk_fts","coverage","validity","chiral_morgan","chiral_sparse"):
            gen[field] *= fraction
        gen.update(count=n, exact_match=gen["exact_count"]/n, inchi_exact=gen["inchi_exact_count"]/n,
                   sparse_morgan_valid=gen["sparse_morgan"],
                   sparse_morgan=(gen["sparse_morgan"] or 0.)*gen["valid_count"]/n,
                   string_and_fcd_refs=len(good))
        scores[k] = gen
    stats = {"neuro_vs_"+k:paired(pred["neuro"], pred[k], refs, texts) for k in ("smiles","space","raw16")}
    if previous is not None:
        for k in TRACKS:
            stats[k+"_vs_zero_shot"] = paired(pred[k], previous, refs, texts)
    return dict(count=n, indices=[r["index"] for r in part], scored=len(good), forced_misses=n-len(good),
                generation=scores, paired=stats, oracle16=oracle)


@torch.inference_mode()
def retrieval(rt, rows, panels):
    # Rank every prompt against the entire gallery. Keep native failures in
    # both denominators as misses; do not truncate a molecule or assign it a random vector.
    ids = [i for i,r in enumerate(rows) if r["eligible"] and r["text"]]
    z = align.latent(rt.h.teacher, rt.data, [rows[i] for i in ids])
    result = {name:{} for name in panels}
    for name, model in (("zero_shot", rt.zero), ("supervised",rt.align)):
        t = embed_text(model, rows, projected=True).float()
        m = _mol(model, z, 256).float()
        sim = torch.full((len(rows),len(rows)), -torch.inf)
        cos = torch.nn.functional.normalize(t) @ torch.nn.functional.normalize(m).T
        if not torch.isfinite(cos).all():
            raise ValueError("Nonfinite retrieval")
        sim[:,ids] = cos
        for subset, idx in panels.items():
            view = sim[idx][:,idx]
            ok = view.diag().isfinite()
            out = dict(count=len(idx), encodable=int(ok.sum()))
            for direction, matrix in (("t2m", view), ("m2t", view.T)):
                order = matrix.argsort(descending=True, stable=True)[:,:10]
                hit = (order == torch.arange(len(idx))[:,None]) & ok[:,None]
                for k in (1,5,10):
                    out[f"{direction}_r@{k}"] = int(hit[:,:k].sum())/len(idx)
            result[subset][name] = out
    return result


def heldout(rt, key):
    lock = rt.checked(key)
    path = rt.folder/"metrics.json"
    if path.with_suffix(".sha256").exists():
        result, _ = sealed(path)
        if result["weights_sha256"] != key or sealed(rt.folder/"pcdes_predictions.json")[1] != result["trace"]:
            raise ValueError("Completed under a different seal")
        rt.status("complete", key=key, result=result)
        return result
    rows, panels = test_inputs(rt, key)
    trace, digest = rt.trace("pcdes", [r["text"] for r in rows], key)
    previous = archive(rt, key, [rows[i] for i in panels["pcdes_570"]])
    val, _ = sealed(rt.folder/"validation.json")
    result = dict(complete=True, weights_sha256=key, trace=digest, rules=lock["rules"],
                  val_512=val["generation"], retrieval=retrieval(rt, rows, panels),
                  eligibility=Counter(r.get("reason") or "eligible" for r in rows),
                  zero_shot_570=metrics.quick(previous, [rows[i]["smiles"] for i in panels["pcdes_570"]]),
                  note="Missing refs zero in per-row accuracy/FTS; BLEU and edit distance are coverage-weighted, "
                       "with unweighted corpus metrics under *_defined. FCD uses defined references and valid outputs. "
                       "Retrieval counts unavailable native embeddings as misses. Strict row matching.")
    for name, idx in panels.items():
        rt.status("metrics", name, key)
        result[name] = panel(rt, rows, trace, idx, previous if name=="pcdes_570" else None)
    rt.checked(key)
    result = sealed(path, result)[0]
    rt.status("complete", key=key, result=result)
    return result


def smoke(root):
    align.smoke_test(root)
    train.smoke_test(root)
    verifier.smoke_test(root)
    rt = Study(root, smoke=True)
    key = rt.validate()
    result = heldout(rt, key)
    assert result == heldout(rt, key)
    return rt, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke-test", action="store_true")
    group.add_argument("--validate", action="store_true")
    group.add_argument("--locked", metavar="SHA256")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke(Path(tmp))
    else:
        root = Path(os.environ["WORK_ROOT"])
        with pc.exclusive(root, RUN), get_context("forkserver").Pool(args.workers) as pool:
            rt = Study(root, pool)
            if args.validate:
                rt.validate()
            else:
                heldout(rt, args.locked)
