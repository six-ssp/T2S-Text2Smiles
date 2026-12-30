"""M6-1 preview. The only scoring split in this entry point is val_len256[:512]."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from cache_latents_v3 import ALIGN_RUN
from eval_onmanifold_rerank import consensus, metrics, oracle_metrics, reencode
from m6_fold_bank import digest_json, generate_bank
from m6_priors import RUNS
from m6_splits import load_splits
from stage2_data import atomic_save
from stage3 import emit, read_pt, vae
from train_hybrid_v3 import RUN, DataV3, load_best, train

REPORT = "stage6_m6_1"
NAMES = dict(align_v3_best=ALIGN_RUN, mlp_v3_best=RUNS["mlp_baseline"],
             flow_v3_best=RUNS["flow_prior"], hybrid_v3_best=RUN)


def select(bank, b=None):
    """Raw LM or M5 coefficients. Ties by beam order; abstain to first valid LM."""
    rows, cos = bank["groups"], bank["cos"]
    if b is None:
        idx = torch.zeros(len(rows), dtype=torch.long)
    else:
        score = .25*bank["logp"] + cos + b*bank["mbr"]
        ok = bank["scorable"]
        first = bank["valid"].long().argmax(1)
        top = score.masked_fill(~ok, -torch.inf).argmax(1)
        idx = torch.where(ok.any(1), top, first)
    return [r[j] for r, j in zip(rows, idx.tolist(), strict=True)], cos[torch.arange(len(rows)), idx]


def _signals(data, bank, text):
    cos, ok = reencode(data, bank["groups"], text)
    if not torch.equal(ok, bank["scorable"]):
        raise ValueError("Inconsistent re-encoding eligibility")
    bank.update(cos=cos, mbr=consensus(bank["groups"]))
    return bank


def validation_bank(h, report, ds, n, folder):
    path = folder / "val_512_beams.pt"
    seal = path.with_suffix(".json")
    progress = folder / "val_progress.json"
    identity = dict(source=h.source, best_sha256=report["best_sha256"], count=n,
                    ids_sha256=digest_json(ds["cids"][:n]), split="val_len256",
                    width=10, alpha=.6)
    if not seal.exists():
        bank = generate_bank(h, h.net, ds, n, progress=progress, identity=identity)
        _signals(h.data, bank, ds["text"][:n].to(h.data.device))
        # No references, gold ranks or supervised groups in either sealed bank.
        bank.update(identity=identity, cids=ds["cids"][:n])
        atomic_save(bank, path)
        vae.write_json(seal, dict(identity=identity, sha256=vae.digest(path)))
    lock = json.loads(seal.read_bytes())
    if lock != dict(identity=identity, sha256=vae.digest(path)):
        raise ValueError("Changed validation bank or teacher")
    bank = read_pt(path)
    if bank["identity"] != identity or bank["cids"] != ds["cids"][:n]:
        raise ValueError("Changed validation row order")
    if progress.exists():
        for j in range((n+255)//256):
            (folder / f"val_progress_{j}.pt").unlink(missing_ok=True)
        progress.unlink()
    return bank, lock["sha256"]


@torch.no_grad()
def preview(h, report, folder):
    data = h.data
    ds = h.prepare("val_len256")
    n = min(512, len(ds["tokens"]))
    if not data.smoke and (n != 512 or h.c["beam_size"] != 10 or h.c["length_penalty"] != .6):
        raise ValueError("Expected fixed validation B10 setup")
    inputs = {k: ds[k] for k in ("tokens", "prior", "text", "cids")}
    bank, sha = validation_bank(h, report, inputs, n, folder)
    refs = ds["refs"][:n]

    def score(b, weight=None, full=True):
        pred, cos = select(b, weight)
        return metrics(data, pred, refs, cos, full=full)

    def greedy(drop):
        beam = generate_bank(h, h.net, inputs, n, beam=1, drop=drop)
        return score(_signals(data, beam, inputs["text"][:n].to(data.device)))

    rows = bank["groups"]
    usable = [[s if keep else "" for s, keep in zip(row, ok, strict=True)]
              for row, ok in zip(rows, bank["scorable"].tolist(), strict=True)]
    raw, weighted = score(bank), score(bank, .10)
    check = {str(b): (weighted if b == .10 else score(bank, b, False)) for b in (0., .10, .25)}
    ranks = [row.index(ref)+1 if ref in row else 0 for row, ref in zip(rows, refs, strict=True)]
    selected = select(bank, .10)[0]
    unique = [len(set(row)-{""}) for row in rows]
    return dict(count=n, split="val_len256", bank_sha256=sha, beam_size=10, length_penalty=.6,
                weights=dict(lm=.25, align=1., mbr=.10), greedy=greedy(False), prior_dropped=greedy(True),
                beam10_raw=raw, beam10_weighted=weighted, b_check_only=check,
                oracle8=oracle_metrics([row[:8] for row in rows], refs), oracle10=oracle_metrics(rows, refs),
                scorable_oracle10=oracle_metrics(usable, refs), first_hit_hist=[ranks.count(i) for i in range(11)],
                rescues=sum(r > 1 and s == t for r, s, t in zip(ranks, selected, refs)),
                regressions=sum(r == 1 and s != t for r, s, t in zip(ranks, selected, refs)),
                unique_per_prompt=sum(unique)/n, valid=int(bank["valid"].sum()),
                scorable=int(bank["scorable"].sum()), decode_seconds=bank["decode_seconds"],
                oom_retries=bank["oom_retries"])


def evaluate(data):
    start = time.monotonic()
    folder = data.root / "runs" / REPORT
    folder.mkdir(parents=True, exist_ok=True)
    h, hybrid = load_best(data)
    result = dict(validation_only=True, complete=False, hybrid=hybrid, fold_d=hybrid["fold_d"])
    if not data.smoke:
        manifest, sha = load_splits(data.root)
        prov = data.provenance
        checkpoints, reports = {}, {}
        for name, run in NAMES.items():
            row = json.loads((data.root / "runs" / run / "metrics.json").read_bytes())
            actual = vae.digest(data.root / "checkpoints" / run / "best.pt")
            if (not row.get("complete", row.get("training_complete")) or row["best_sha256"] != actual
                    or run in RUNS.values() and row["provenance"] != prov):
                raise ValueError("Incomplete or stale checkpoint: " + run)
            checkpoints[name+".pt"], reports[run] = actual, row
        align = reports[ALIGN_RUN]
        neg = json.loads((data.root / "data/m6/m6_negatives.json").read_bytes())
        if (sha != prov["splits_sha256"] or neg != align["negatives"] or neg["overlap"]
                or align["provenance"]["splits_sha256"] != sha
                or align["val_len256"] != data.manifest["retrieval"]["val_len256"]["full"]
                or data.shards["val_len256"]["online_bit_exact_rows"] != 3274
                or len(align["history"]) != 28 or len(hybrid["history"]) != 38
                or hybrid["fold_d"]["count"] != 3072):
            raise ValueError("Incomplete or mismatched validation lineage")
        result.update(checkpoint_sha256=checkpoints, splits_sha256=sha, splits=manifest["audit"],
                      inputs=manifest["sources"], negatives=neg, alignment=align,
                      cache=data.manifest["splits"], mlp=reports[RUNS["mlp_baseline"]],
                      flow=reports[RUNS["flow_prior"]])
    val = preview(h, hybrid, folder)
    result.update(val_512=val, complete=True, evaluation_seconds=time.monotonic()-start)
    path = folder / "metrics.json"
    vae.write_json(path, result)
    emit(val_512={k: val[k].get("exact_count") for k in ("greedy", "prior_dropped", "beam10_raw",
                                                         "beam10_weighted", "oracle8", "oracle10",
                                                         "scorable_oracle10")}, metrics_sha256=vae.digest(path))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = DataV3(Path(tmp), True)
            train(data)
            result = evaluate(DataV3(Path(tmp), True))
            assert result["val_512"]["count"] == 3
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        evaluate(DataV3(Path(os.environ["WORK_ROOT"])))


if __name__ == "__main__":
    main()
