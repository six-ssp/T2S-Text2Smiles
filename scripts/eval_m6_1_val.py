"""M6-1/B preview. The only scoring split in this entry point is val_len256[:512]."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from cache_latents_v3 import ALIGN_RUN
from eval_onmanifold_rerank import consensus, metrics, oracle_metrics, quality, reencode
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


def validation_bank(h, report, ds, n, folder, width=10, *, drop=False):
    if width not in (10, 16):
        raise ValueError("Only B10 and B16 are independent validation searches")
    # Keep the original B10 paths, including the cursor, for interrupted runs.
    suffix = "" if width == 10 else "16"
    path = folder / f"val_512_beams{suffix}.pt"
    seal = path.with_suffix(".json")
    progress = folder / f"val_progress{suffix}.json"
    identity = dict(source=h.source, best_sha256=report["best_sha256"], count=n,
                    ids_sha256=digest_json(ds["cids"][:n]), split="val_len256",
                    width=width, alpha=h.c["length_penalty"])
    if drop:
        identity["prior_dropped"] = True
    if not seal.exists():
        bank = generate_bank(h, h.net, ds, n, beam=width, progress=progress, identity=identity, drop=drop)
        _signals(h.data, bank, ds["text"][:n].to(h.data.device))
        # No references, gold ranks or supervised groups in either sealed bank.
        bank.update(identity=identity, cids=ds["cids"][:n])
        atomic_save(bank, path)
        vae.write_json(seal, dict(identity=identity, sha256=vae.digest(path)))
    lock = json.loads(seal.read_bytes())
    if lock != dict(identity=identity, sha256=vae.digest(path)):
        raise ValueError("Changed validation bank or teacher")
    bank = read_pt(path)
    if (bank["identity"] != identity or bank["cids"] != ds["cids"][:n]
            or any(bank[k].shape != (n, width) for k in ("logp", "cos", "mbr", "valid", "scorable"))):
        raise ValueError("Changed validation row order, identity or width")
    if progress.exists():
        for j in range((n+255)//256):
            (folder / f"{progress.stem}_{j}.pt").unlink(missing_ok=True)
        progress.unlink()
    return bank, lock["sha256"]


def prefix8(bank):
    """A view of the sorted B10 search; never let candidates 9/10 vote in prefix MBR."""
    if bank["identity"]["width"] != 10:
        raise ValueError("Prefix-8 requires the Beam-10 search")
    rows = [row[:8] for row in bank["groups"]]
    view = {k: bank[k][:, :8] for k in ("logp", "cos", "valid", "scorable")}
    return dict(view, groups=rows, mbr=consensus(rows), identity=bank["identity"],
                decode_seconds=bank["decode_seconds"], oom_retries=bank["oom_retries"])


def diagnostics(bank, sha, refs, score):
    rows = bank["groups"]
    width = len(rows[0])
    usable = [[s if keep else "" for s, keep in zip(row, ok, strict=True)]
              for row, ok in zip(rows, bank["scorable"].tolist(), strict=True)]
    # Apply the M5 validation selection rule to the predeclared b sweep only.
    # Keep b=0 (no consensus) separate from the best strictly three-signal arm.
    sweep = {str(b): score(bank, b) for b in (0., .10, .25)}

    def best(keys):
        b = max(keys, key=lambda key: quality(sweep[key]))
        return dict(weights=dict(lm=.25, align=1., mbr=float(b)), **sweep[b])

    ranks = [row.index(ref)+1 if ref in row else 0 for row, ref in zip(rows, refs, strict=True)]
    selected = select(bank, .10)[0]
    unique = [len(set(row)-{""}) for row in rows]
    return dict(width=width, search_width=bank["identity"]["width"], bank_sha256=sha,
                shared_decode=width == 8, decode_seconds=bank["decode_seconds"],
                oom_retries=bank["oom_retries"], valid=int(bank["valid"].sum()),
                scorable=int(bank["scorable"].sum()), unique_per_prompt=sum(unique)/len(rows),
                raw=score(bank), weighted=sweep["0.1"], sweep=sweep, best_control=best(sweep),
                best_three_signal=best(("0.1", "0.25")), oracle=oracle_metrics(rows, refs),
                scorable_oracle=oracle_metrics(usable, refs),
                first_hit_hist=[ranks.count(i) for i in range(width+1)],
                rescues=sum(r > 1 and s == t for r, s, t in zip(ranks, selected, refs)),
                regressions=sum(r == 1 and s != t for r, s, t in zip(ranks, selected, refs)))


@torch.no_grad()
def preview(h, report, folder):
    data = h.data
    ds = h.prepare("val_len256")
    n = min(512, len(ds["tokens"]))
    if not data.smoke and (n != 512 or h.c["beam_size"] != 10 or h.c["length_penalty"] != .6):
        raise ValueError("Expected fixed validation B10 setup")
    inputs = {k: ds[k] for k in ("tokens", "prior", "text", "cids")}
    # Seal both independent banks before inspecting the references for scoring.
    ten, sha = validation_bank(h, report, inputs, n, folder)
    sixteen, sha16 = validation_bank(h, report, inputs, n, folder, width=16)
    refs = ds["refs"][:n]
    scored = {}

    def score(b, weight=None):
        pred, cos = select(b, weight)
        key = (tuple(pred), tuple(cos.tolist()))
        if key not in scored:
            scored[key] = metrics(data, pred, refs, cos, full=True)
        return scored[key]

    def greedy(drop):
        beam = generate_bank(h, h.net, inputs, n, beam=1, drop=drop)
        row = score(_signals(data, beam, inputs["text"][:n].to(data.device)))
        return dict(row, decode_seconds=beam["decode_seconds"], oom_retries=beam["oom_retries"])

    banks = dict(prefix8=diagnostics(prefix8(ten), sha, refs, score),
                 beam10=diagnostics(ten, sha, refs, score),
                 beam16=diagnostics(sixteen, sha16, refs, score))
    # Preserve the original B10 fields for dashboards and historical comparisons.
    b10 = banks["beam10"]
    return dict(count=n, split="val_len256", bank_sha256=sha, beam_size=10, length_penalty=.6,
                banks=banks, selection="max(morgan_fts+exact_match, tie=exact_match)",
                weights=dict(lm=.25, align=1., mbr=.10), greedy=greedy(False), prior_dropped=greedy(True),
                beam10_raw=b10["raw"], beam10_weighted=b10["weighted"], b_check_only=b10["sweep"],
                oracle8=banks["prefix8"]["oracle"], oracle10=b10["oracle"], scorable_oracle10=b10["scorable_oracle"],
                **{k: b10[k] for k in ("first_hit_hist", "rescues", "regressions", "unique_per_prompt",
                                      "valid", "scorable", "decode_seconds", "oom_retries")})


def _locked_priors(data):
    """Record validation metadata only; neither require nor copy historical test results."""
    from m6_pooled import METRICS, PINS, locked_report
    m5 = locked_report(data.root)
    mlp = m5["mlp_v2"]
    if mlp["provenance"] != data.provenance:
        raise ValueError("Changed M5-1 priors")
    return dict(
        m51_report_sha256=PINS[METRICS], cache=data.manifest,
        alignment=dict(checkpoint="stage5_align_v2/best.pt", best_sha256=m5["best_sha256"],
                       val_len256=m5["val_len256"], paired_train=dict(chebi=26015, pubchem=120000)),
        mlp=dict(checkpoint="stage3a_mlp_v2/best.pt", best_sha256=mlp["best_sha256"],
                 val_len256=mlp["val_len256"], frozen=True, paired_train=dict(chebi=26015)),
        exposure=("Fold D is withheld through Broad 3 and R throughout hybrid optimization "
                  "(decoder and trainable 12-layer SciBERT copy). Not end-to-end unseen: "
                  "the locked aligner saw the full paired pool including D/R; MLP v2 fit "
                  "all eligible ChEBI train rows, including ChEBI D, using that aligner."))


def evaluate(data):
    start = time.monotonic()
    folder = data.root / "runs" / REPORT
    folder.mkdir(parents=True, exist_ok=True)
    h, hybrid = load_best(data)
    lineage = h.source.get("prior_lineage", "m6_v3")
    result = dict(validation_only=True, complete=False, hybrid=hybrid, fold_d=hybrid["fold_d"],
                  prior_lineage=lineage, novelty_reference="ChEBI-20 train_no_leak")
    if not data.smoke:
        manifest, sha = load_splits(data.root)
        neg_path = data.root / "data/m6/m6_negatives.json"
        neg = json.loads(neg_path.read_bytes())
        if (sha != h.source["splits_sha256"] or neg["source"]["splits_sha256"] != sha
                or neg["overlap"] or manifest["audit"]["train_vs_deny"]
                or len(hybrid["history"]) != 38 or hybrid["fold_d"]["count"] != 3072):
            raise ValueError("Incomplete or mismatched validation lineage")
        checkpoints = {"hybrid_v3_best.pt": hybrid["best_sha256"]}  # verified by load_best
        result.update(checkpoint_sha256=checkpoints, splits_sha256=sha, splits=manifest["audit"],
                      inputs=manifest["sources"], negatives=neg, negatives_sha256=vae.digest(neg_path))
        if lineage == "m5_v2":
            result.update(_locked_priors(data))
        else:
            reports = {}
            for name, run in NAMES.items():
                if run == RUN:
                    continue
                row = json.loads((data.root / "runs" / run / "metrics.json").read_bytes())
                actual = vae.digest(data.root / "checkpoints" / run / "best.pt")
                if (not row.get("complete", row.get("training_complete")) or row["best_sha256"] != actual
                        or run in RUNS.values() and row["provenance"] != data.provenance):
                    raise ValueError("Incomplete or stale checkpoint: " + run)
                checkpoints[name+".pt"], reports[run] = actual, row
            align = reports[ALIGN_RUN]
            if (neg != align["negatives"] or align["provenance"]["splits_sha256"] != sha
                    or align["val_len256"] != data.manifest["retrieval"]["val_len256"]["full"]
                    or data.shards["val_len256"]["online_bit_exact_rows"] != 3274 or len(align["history"]) != 28):
                raise ValueError("Mismatched M6-1 alignment")
            result.update(alignment=align, cache=data.manifest["splits"], mlp=reports[RUNS["mlp_baseline"]],
                          flow=reports[RUNS["flow_prior"]])
    val = preview(h, hybrid, folder)
    result.update(val_512=val, complete=True, evaluation_seconds=time.monotonic()-start)
    path = folder / "metrics.json"
    vae.write_json(path, result)
    exact = {k: val[k]["exact_count"] for k in ("greedy", "prior_dropped")}
    for name, bank in val["banks"].items():
        exact[name] = {k: bank[k]["exact_count"] for k in ("raw", "weighted", "best_three_signal",
                                                           "oracle", "scorable_oracle")}
    emit(val_512=exact, metrics_sha256=vae.digest(path))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--prior-lineage", choices=("m6_v3", "m5_v2"), default="m6_v3")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = DataV3(Path(tmp), True, prior_lineage=args.prior_lineage)
            train(data)
            result = evaluate(DataV3(Path(tmp), True, prior_lineage=args.prior_lineage))
            assert result["val_512"]["count"] == 3
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        evaluate(DataV3(Path(os.environ["WORK_ROOT"]), prior_lineage=args.prior_lineage))


if __name__ == "__main__":
    main()
