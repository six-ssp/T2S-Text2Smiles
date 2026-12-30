"""Seal compact validation-only M7 reports, verifying checkpoint lineage and banks."""
import argparse
import json
import os
from pathlib import Path

from m7_common import CORPUS, VAE_RUN, headroom, vae


STAGES = dict(vae=VAE_RUN, align="stage7_align_v4", mlp="stage7_mlp_v4",
              hybrid="stage7_hybrid_v4", evaluation="stage7_m7_1")


def verify(report):
    corpus, vae_run, align, mlp, hybrid, ev = (report[k] for k in ("corpus", *STAGES))
    if (set(corpus["overlap"]) != {"paired", "unlabeled"} or any(
            set(check) != {"val", "test_rdkit", "pcdes", "retention", "train_no_leak"} or any(check.values())
            for check in corpus["overlap"].values())):
        raise ValueError("Invalid firewall")
    for name, count in dict(vae=12, align=33, mlp=80, hybrid=50).items():
        r = report[name]
        if not r.get("complete", r.get("training_complete")) or len(r["history"]) != count:
            raise ValueError("Incomplete run: "+name)
    if (vae_run["val_len256"]["count"] != 3274 or align["online_bit_exact_rows"] != 3274
            or align["negatives"]["overlap"] or align["negatives"]["count"] != 26015
            or align["provenance"]["inputs"]["corpus_sha256"] != vae_run["source"]["corpus_sha256"]
            or align["provenance"]["inputs"]["stage1_sha256"] != vae_run["best_sha256"]
            or align["provenance"]["inputs"]["stats_sha256"] != vae_run["stats_sha256"]
            or mlp["provenance"]["stage2_sha256"] != align["best_sha256"]
            or mlp["provenance"]["manifest"] != align["compact_sha256"]
            or hybrid["source"]["mlp_sha256"] != mlp["best_sha256"]
            or hybrid["source"]["priors"] != mlp["provenance"]
            or hybrid["best_sha256"] != ev["best_sha256"] or ev["source"] != hybrid["source"]
            or not ev["complete"] or not ev["validation_only"]
            or ev["val_512"]["split"] != "val_len256" or ev["val_512"]["count"] != 512):
        raise ValueError("M7 lineage or evaluation mismatch")
    for i, row in enumerate(hybrid["history"]):
        phase, epoch = ("broad", i+1) if i < 10 else ("deep", i-9)
        expected = 26015+corpus["paired_count"] if phase == "broad" else 30606
        if ((row["phase"], row["epoch"], row["samples"]) != (phase, epoch, expected)
                or row["label_smoothing"] != (0. if phase == "deep" and epoch >= 35 else .03)
                or (phase == "deep" and row["replay_unique"] != 4591)):
            raise ValueError("Unexpected hybrid trajectory")


def seal(root):
    headroom(root, .1, verbose=True)
    paths = dict(corpus=root/CORPUS/"manifest.json",
                 **{name: root/"runs"/stage/"metrics.json" for name, stage in STAGES.items()})
    report = {k: json.loads(p.read_bytes()) for k, p in paths.items()}
    verify(report)
    corpus = report["corpus"]
    if vae.digest(paths["corpus"]) != report["vae"]["source"]["corpus_sha256"]:
        raise ValueError("Training corpus seal changed")
    files = {root/CORPUS/name: sha for name, sha in corpus["sha256"].items()}
    files[root/"latent_cache"/VAE_RUN/"latent_stats.pt"] = report["vae"]["stats_sha256"]
    files[root/"latent_cache/stage7_align_v4/manifest.json"] = report["align"]["compact_sha256"]
    for name, stage in STAGES.items():
        if name == "evaluation":
            continue
        base = root/"checkpoints"/stage
        files[base/"best.pt"] = report[name]["best_sha256"]
        if name in ("align", "hybrid"):
            files[base/"broad_best.pt"] = report[name]["leaders"]["broad"]["sha256"]
    for width, suffix in [(10, ""), (16, "16")]:
        info = report["evaluation"]["val_512"]["banks"][f"beam{width}"]
        files[paths["evaluation"].parent/f"val_512_beams{suffix}.pt"] = info["bank_sha256"]
    for path, sha in files.items():
        if vae.digest(path) != sha:
            raise ValueError("Changed artifact: "+str(path))
    report.update(validation_only=True, complete=True,
                  sha256={p.relative_to(root).as_posix(): sha for p, sha in files.items()},
                  report_sha256={k: vae.digest(p) for k, p in paths.items()})
    dest = root/"runs/stage7_summary/metrics.json"
    vae.write_json(dest, report)
    print(json.dumps(dict(complete=True, metrics_sha256=vae.digest(dest))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", action="store_true")
    if p.parse_args().smoke_test:
        try:
            verify({k: {"overlap": {}} for k in ("corpus", *STAGES)})
        except ValueError as exc:
            assert str(exc) == "Invalid firewall"
        else:
            raise AssertionError("Accepted incomplete audit")
    else:
        seal(Path(os.environ["WORK_ROOT"]))
