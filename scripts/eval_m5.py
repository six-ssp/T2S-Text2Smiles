"""Reconcile frozen retrieval, paired M4-B beams and MLP validation into M5-1 metrics."""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile

import torch

from cache_latents_v2 import ALIGN_RUN, CACHE, checked_split
from m5_beams import VAL, TEST, final, load_bank
from stage2_data import ChemicalData, atomic_save, read_pt, vae
from stage3 import emit
from t2s.models import ChemTextAligner
from train_align import features, retrieval


def recalls(text, mol, rows):
    result = retrieval(text, mol, rows)
    return dict(full=result[VAL], retrieval_64=result["retrieval_64"])


def check_replay(actual, expected, name):
    # Require identical ranks/counts. Only the global FP32 means permit reduction noise.
    for key, value in expected.items():
        if not math.isclose(actual[key], value, rel_tol=0., abs_tol=1e-6 if key.startswith("mean_") else 0.):
            raise ValueError(f"{name} replay drift: {key}={actual[key]} vs {value}")


def v1_replay(root, split, paths, rows, z):
    text, mol, offset = [], [], 0
    for p in paths:
        if Path(p).parent != Path(split):
            raise ValueError("Unexpected M2 shard path")
        src = torch.load(root / "latent_cache" / p, weights_only=True, map_location="cpu", mmap=True)
        end = offset + len(src["cids"])
        for key, column in (("cids", "cid"), ("smiles", "smiles"), ("descriptions", "description")):
            if src[key] != [r[column] for r in rows[offset:end]]:
                raise ValueError(f"M2 order mismatch: {p}/{key}")
        if not torch.equal(z[offset:end], src["z_norm"]):
            raise ValueError(f"M2/v2 targets differ: {p}")
        text.append(src["e_text"].clone())
        mol.append(src["e_mol"].clone())
        offset = end
    if offset != len(rows):
        raise ValueError(f"Incomplete M2 shards: {split}")
    return recalls(torch.cat(text), torch.cat(mol), rows)


def v2_replay(data, project, batch, rows):
    # An eager loop would keep AMP on across batches, unlike the export generator.
    mol = [chunk["e_mol"] for chunk in features(project, data, None, batch["z_norm"])]
    return recalls(batch["e_text"], torch.cat(mol), rows)


def mlp_results(root, old, cache, manifest):
    run = "stage3a_mlp_v2"
    v1 = old["training"]["stage3a_mlp"]
    v2 = json.loads((root / "runs" / run / "metrics.json").read_text())
    best = root / "checkpoints" / run / "best.pt"
    lock = dict(manifest=vae.digest(manifest), stage1_sha256=cache["stage1_sha256"],
                stage2_sha256=cache["stage2_sha256"], stats_sha256=cache["stats_sha256"])
    if (v1["best_sha256"] != old["lock"]["sha256"]["mlp_baseline"]
            or v1["provenance"] != old["lock"]["provenance"]
            or not len(v2["history"]) == v2["planned_epochs"] == 60
            or not v1[VAL]["count"] == v2[VAL]["count"] == 3274
            or v1["config"]["mlp_baseline"] != v2["config"]["mlp_baseline"]
            or v2["best_sha256"] != vae.digest(best) or v2["provenance"] != lock):
        raise ValueError("Mismatched or unfinished MLP validation")
    state = read_pt(best)
    if state["epoch"] != v2["best_epoch"] or state["extra"]["provenance"] != lock:
        raise ValueError("Wrong MLP checkpoint")
    return {k: v1[k] for k in ("best_epoch", "best_sha256", VAL)}, v2


def delta(after, before, fields):
    return {k: after[k] - before[k] if after[k] is not None and before[k] is not None else None
            for k in fields}


def run(root):
    runs = root / "runs"
    path = runs / ALIGN_RUN / "metrics.json"
    report = json.loads(path.read_text())
    if "beam" in report:
        raise FileExistsError("M5-1 already evaluated; read metrics.json")
    best = root / "checkpoints" / ALIGN_RUN / "best.pt"
    manifest = root / CACHE / "manifest.json"
    cache = json.loads(manifest.read_text())
    old_manifest = root / "latent_cache/manifest.json"
    old = json.loads(old_manifest.read_text())
    m2 = json.loads((runs / "stage2_align/metrics.json").read_text())
    m3 = json.loads((runs / "stage3_eval/metrics.json").read_text())
    source = m3["lock"]["provenance"]
    if (not vae.digest(old_manifest) == cache["m2_manifest_sha256"] == source["manifest"]
            or not source["stage2_sha256"] == old["stage2_sha256"] == m2["best_sha256"]
            or not vae.digest(best) == report["best_sha256"] == cache["stage2_sha256"]
            or not vae.digest(root / "latent_cache/latent_stats.pt") == cache["stats_sha256"]
            == m2["cache"]["stats_sha256"]):
        raise ValueError("M2 or M5 cache/checkpoint mismatch")
    cfg = report["config"]
    data = ChemicalData(root, cfg, False, export_only=True)
    if not data.lock["sha256"] == cache["stage1_sha256"] == source["stage1_sha256"]:
        raise ValueError("Stage 1 mismatch")
    state = torch.load(best, map_location="cpu", weights_only=True, mmap=True)
    if state["config"] != cfg or state["epoch"] != report["best_epoch"]:
        raise ValueError("Wrong alignment checkpoint")
    project = ChemTextAligner(**{k: cfg["alignment"][k] for k in (
        "chem_in_dim", "text_in_dim", "align_dim", "proj_hidden_dim", "dropout", "init_temperature")})
    project.load_state_dict({k.removeprefix("project."): v for k, v in state["model"].items()
                             if k.startswith("project.")})
    project.to(data.device).eval().requires_grad_(False)
    del state
    mlp1, mlp2 = mlp_results(root, m3, cache, manifest)
    v1, v2, beam = {}, {}, {}
    lockfile = path.parent / "beam_lock.json"
    for split in (VAL, TEST):
        if split == TEST:
            lock = json.loads(lockfile.read_text())
            if (lock["best_sha256"] != report["best_sha256"] or lock["weights"] != beam[VAL]["weights"]
                    or lock["val_sha256"] != beam[VAL]["bank_sha256"]):
                raise ValueError("Missing or stale validation lock")
        rows = data.val if split == VAL else data.test_for_export()[0]
        batch = checked_split(root / CACHE, split, rows, cfg, cache["splits"][split]["sha256"])
        v1[split] = v1_replay(root, split, old["shards"][split], rows, batch["z_norm"])
        check_replay(v1[split]["full"], m2[VAL] if split == VAL else m3["retrieval"], "M2 " + split)
        v2[split] = v2_replay(data, project, batch, rows)
        for scope in ("full", "retrieval_64"):
            check_replay(v2[split][scope], cache["retrieval"][split][scope], "M5 " + split)
        if split == VAL:
            check_replay(v1[split]["retrieval_64"], m2["retrieval_64"], "M2 64-way")
            check_replay(v2[split]["full"], report[VAL], "M5 validation")
        bank = load_bank(root, split)
        n = 512 if split == VAL else 3273
        if (bank["smoke"] or len(bank["groups"]) != n or bank["cids"] != batch["cids"][:n]
                or bank["refs"] != [r["smiles"] for r in rows[:n]]
                or bank["source"] != dict(source, mlp_sha256=mlp1["best_sha256"])):
            raise ValueError(f"Beam order or provenance mismatch: {split}")
        result = final(root, bank, project, batch["e_text"], report["best_sha256"])
        fields = ("exact_count", "exact_match", "morgan_fts", "maccs_fts", "rdk_fts", "fcd")
        result["delta_vs_v1"] = {k: delta(result[k], result["v1"], fields) for k in ("v2_fixed", "v2")}
        beam[split] = result
        emit(split=split, v1=v1[split], v2=v2[split], beam=result["delta_vs_v1"])
    report.update(mlp_v1=mlp1, mlp_v2=mlp2, retrieval=dict(v1=v1, v2=v2), beam=beam,
                  beam_lock_sha256=vae.digest(lockfile), cache_v2_sha256=vae.digest(manifest),
                  mlp_delta=delta(mlp2[VAL], mlp1[VAL], ("latent_mse", "morgan_fts")),
                  test_previously_seen=True)
    vae.write_json(path, report)
    emit(mlp_delta=report["mlp_delta"], metrics_sha256=vae.digest(path))
    return report


def smoke(root):
    rows = [dict(cid=str(i), smiles="C", description=str(i)) for i in range(130)]
    z, eye = torch.randn(130, 4, 16).half(), torch.eye(130).half()
    paths = []
    for idx in vae.batches(range(len(rows)), 64):
        keys = [rows[i]["cid"] for i in idx]
        paths.append(f"{VAL}/{idx.start}.pt")
        atomic_save(dict(e_text=eye[idx], e_mol=eye[idx], z_norm=z[idx], descriptions=keys,
                         cids=keys, smiles=["C"]*len(idx)), root / "latent_cache" / paths[-1])
    scores = v1_replay(root, VAL, paths, rows, z)
    check_replay(scores["full"], {"t2m_r@1": 1, "m2t_r@1": 1, "count": 130}, "smoke")
    check_replay(scores["retrieval_64"], {"queries": 128, "ways": 64, "seed": 42}, "smoke")
    cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
    data = ChemicalData(root, cfg, True)
    project = ChemTextAligner(chem_in_dim=64, proj_hidden_dim=64, align_dim=64).eval()
    with torch.inference_mode():
        text = project.encode_chem(z.float()).half()
    replay = v2_replay(data, project, dict(e_text=text, z_norm=z), rows)
    for scope in ("full", "retrieval_64"):
        check_replay(replay[scope], {"t2m_r@1": 1, "m2t_r@1": 1}, "v2 smoke")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke(Path(tmp))
    else:
        run(Path(os.environ["WORK_ROOT"]))
