"""M7-1 validation only: independent B10, B16 and a re-scored B10 prefix."""
import argparse
import math
import os
from pathlib import Path
import tempfile
import time

import torch
from rdkit import DataStructs

from eval_m6_1_val import _signals, prefix8, select, validation_bank
from m6_fold_bank import generate_bank
from m6_metrics import _features, generation, oracle
from m7_common import headroom
from sample_and_eval import quality
from stage3 import emit, vae
from train_hybrid_v4 import data_v4, load_best, memory, train

REPORT = "stage7_m7_1"


def ceilings(groups, refs):
    """Independent per-prompt maxima. Empty/invalid rows score zero, never dropped."""
    scores = oracle(groups, refs)
    hits, sims = 0, []
    for row, ref in zip(groups, refs, strict=True):
        gold = _features(ref)
        candidates = [_features(s) for s in set(row) if s]
        hits += bool(gold[0] and any(x[0] == gold[0] for x in candidates))
        sims.append(max((DataStructs.TanimotoSimilarity(x[2], gold[2]) for x in candidates), default=0.))
    return dict(scores, inchi_exact_count=hits, inchi_exact=hits/len(refs),
                sparse_morgan=math.fsum(sims)/len(refs))


def controls(bank, sha, refs, score):
    groups = bank["groups"]
    usable = [[s for s, ok in zip(row, flags, strict=True) if ok]
              for row, flags in zip(groups, bank["scorable"].tolist(), strict=True)]
    grid = {str(b): score(bank, b) for b in (0., .10, .25)}

    def best(options):
        # Stable ties retain the smaller b. Always report b=.1 separately.
        key = max(options, key=lambda x: quality(grid[x]))
        return dict(weights=dict(lm=.25, align=1., mbr=float(key)), **grid[key])

    width = len(groups[0])
    return dict(width=width, search_width=bank["identity"]["width"], bank_sha256=sha,
                shared_decode=width == 8, decode_seconds=bank["decode_seconds"],
                oom_retries=bank["oom_retries"], valid=int(bank["valid"].sum()),
                scorable=int(bank["scorable"].sum()), raw=score(bank),
                weighted=grid["0.1"], sweep=grid, best_control=best(grid),
                best_three_signal=best(("0.1", "0.25")), oracle=ceilings(groups, refs),
                scorable_oracle=ceilings(usable, refs))


@torch.no_grad()
def preview(h, report, folder, *, drop=False):
    data = h.data
    ds = h.prepare("val_len256")
    n = min(512, len(ds["tokens"]))
    if (not data.smoke and n != 512) or (h.c["beam_size"], h.c["length_penalty"]) != (10, .6):
        raise ValueError("Expected validation prefix of 512 and alpha=.6")
    inputs = {key: ds[key][:n] for key in ("tokens", "prior", "text", "cids")}
    # No labels, IDs of held-out data, targets or posteriors passed to search.
    ten, sha10 = validation_bank(h, report, inputs, n, folder, width=10, drop=drop)
    sixteen, sha16 = validation_bank(h, report, inputs, n, folder, width=16, drop=drop)
    refs = ds["refs"][:n]
    cache = {}

    def score(bank, weight=None):
        pred, cos = select(bank, weight)
        key = tuple(pred)
        if key not in cache:
            cache[key] = generation(pred, refs, data.train_smiles, data.union, smoke=data.smoke)
        return dict(cache[key], mean_reenc_align_cos=cos.double().mean().item())

    def greedy(drop):
        bank = generate_bank(h, h.net, inputs, n, beam=1, drop=drop)
        result = score(_signals(data, bank, inputs["text"].to(data.device)))
        return dict(result, decode_seconds=bank["decode_seconds"], oom_retries=bank["oom_retries"])

    banks = dict(prefix8=controls(prefix8(ten), sha10, refs, score),
                 beam10=controls(ten, sha10, refs, score),
                 beam16=controls(sixteen, sha16, refs, score))
    baseline = greedy(drop)
    return dict(count=n, split="val_len256", banks=banks, length_penalty=.6,
                greedy=baseline, prior_dropped=baseline if drop else greedy(True),
                beam_prior_dropped=drop,
                weights=dict(lm=.25, align=1., mbr=.10),
                selection="max(exact_match + morgan_fts, exact_match, -b)",
                novelty_reference="ChEBI train_no_leak; novelty_union includes the M7 paired external corpus",
                sparse_morgan_denominator="valid pairs (oracle: all prompts, empty scores zero)")


def evaluate(data, *, drop=False):
    start = time.monotonic()
    run = "stage7_m7_2_dropped" if drop else REPORT
    folder = data.root / "runs" / run
    if not data.smoke:
        headroom(data.root, 1, verbose=True)
    folder.mkdir(parents=True, exist_ok=True)
    h, report = load_best(data)
    if drop and not data.smoke and report["best_sha256"] != "398c41bf74b236ef07cbec4d99cc95480abd042ab360cb5ea4f5d5224c81a405":
        raise ValueError("Not the archived M7-1 EMA")
    val = preview(h, report, folder, drop=drop)
    result = dict(validation_only=True, complete=True, source=h.source, best_sha256=report["best_sha256"],
                  best_epoch=report["best_epoch"], val_512=val,
                  evaluation_seconds=time.monotonic()-start, **memory(data))
    path = folder / "metrics.json"
    vae.write_json(path, result)
    exact = {k: val[k]["exact_count"] for k in ("greedy", "prior_dropped")}
    for key, bank in val["banks"].items():
        exact[key] = {k: bank[k]["exact_count"] for k in ("raw", "weighted", "best_three_signal",
                                                         "oracle", "scorable_oracle")}
    emit(run=run, val_512=exact, metrics_sha256=vae.digest(path))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--prior-dropped", action="store_true", help="M7-2 null-slot beam comparison")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            train(data_v4(Path(tmp), True))
            result = evaluate(data_v4(Path(tmp), True), drop=args.prior_dropped)
            assert result["val_512"]["count"] == 3
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        evaluate(data_v4(Path(os.environ["WORK_ROOT"])), drop=args.prior_dropped)
