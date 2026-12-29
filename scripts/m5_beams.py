"""Replay the frozen M4-B decoder once; change only the score of each cached beam."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from eval_hybrid import GRID, choose, decode, grid_search
from eval_onmanifold_rerank import metrics, oracle_metrics
from sample_and_eval import fp, quality, similarity
from stage2_data import atomic_save, read_pt, vae, verified
from stage3 import Stage3, emit
from train_hybrid_decoder import Hybrid, train
from t2s.utils.chemistry import smiles_to_inchikey

VAL, TEST = "val_len256", "test_len256"
# docs/RESULTS.md: this report pins the hybrid EMA, M1/M2/M3 hashes and cache.
M4_REPORT = "615550b3fb4330588fc6e546e8a142edd0db2ce3e9de343e90f18954ec827718"
FIXED = dict(lm=.25, align=1., mbr=.5)


def _path(root, split):
    if split not in (VAL, TEST):
        raise ValueError("Unknown beam split")
    return root / "runs/stage5_beams" / f"{split}.pt"


def load_bank(root, split=VAL):
    """Load only CPU tensors; no hybrid or VAE in the optimization loop."""
    path = _path(root, split)
    meta = json.loads(path.with_suffix(".json").read_text())
    if vae.digest(path) != meta["sha256"]:
        raise ValueError("Beam cache changed")
    bank = read_pt(path)
    if (bank["split"] != split or bank["hybrid_sha256"] != meta["hybrid_sha256"]
            or (not bank["smoke"] and bank["report_sha256"] != M4_REPORT)):
        raise ValueError("Unexpected beam cache provenance")
    return dict(bank, sha256=meta["sha256"])


def _scores(bank, cos):
    return bank["groups"], cos, bank["ok"], bank["logp"], bank["mbr"]


@torch.inference_mode()
def _cosines(bank, projector, e_text):
    if projector.training:
        raise ValueError("Set the aligner to eval mode before reranking")
    device = next(projector.parameters()).device
    n = len(bank["groups"])
    text = e_text[:n].to(device, dtype=torch.float32)
    if len(text) != n:
        raise ValueError("Missing text features")
    # Same precision and unique-molecule order as M4's reencode().
    with torch.amp.autocast(device.type, enabled=False):
        vectors = text.new_zeros(len(bank["z_norm"])+1, text.shape[-1])
        vectors[1:] = projector(bank["z_norm"].to(device))
        cos = F.cosine_similarity(vectors[bank["index"].to(device)], text[:, None], dim=-1)
    if not torch.isfinite(cos).all():
        raise FloatingPointError("Nonfinite beam scores")
    return cos.cpu()


def _competitors(groups, refs, ok):
    """Reference-only diagnostic masks. Never pass either mask to choose()."""
    pos = torch.tensor([[s == ref for s in row] for row, ref in zip(groups, refs, strict=True)]) & ok
    neg = torch.zeros_like(pos)
    for i in pos.any(1).nonzero().flatten().tolist():
        key = smiles_to_inchikey(refs[i])
        for j in (ok[i] & ~pos[i]).nonzero().flatten().tolist():
            other = smiles_to_inchikey(groups[i][j])
            neg[i, j] = bool(key and other and key != other)
    return pos, neg


def _separation(bank, cos):
    """Pos cosine minus the highest cosine of a scorable different-key beam."""
    pos, neg = bank["competitors"]
    use = pos.any(1) & neg.any(1)
    if not use.any():
        return dict(count=0, mean_margin=None, win_rate=None, margin_ge_010=None)
    gold = cos.masked_fill(~pos, -torch.inf).amax(1)[use]
    other = cos.masked_fill(~neg, -torch.inf).amax(1)[use]
    margin = gold-other
    return dict(count=len(margin), mean_margin=margin.mean().item(),
                win_rate=(margin > 0).double().mean().item(),
                margin_ge_010=(margin >= .10).double().mean().item())


def quick(bank, project, e_text):
    """Validation-only checkpoint criterion; fixed M4 weights, no weight sweep."""
    if bank["split"] != VAL:
        raise ValueError("Checkpoint selection requires validation")
    cos = _cosines(bank, project.chem_proj, e_text)
    pred, _ = choose(_scores(bank, cos), FIXED)
    hits = sum(a == b for a, b in zip(pred, bank["refs"], strict=True))
    morgan = sum(row[s] for row, s in zip(bank["morgan"], pred, strict=True))
    return dict(count=len(pred), exact_count=hits, exact_match=hits/len(pred),
                morgan_fts=morgan/len(pred), separation=_separation(bank, cos))


@torch.no_grad()
def prepare(data, split):
    """M4 did not persist a complete beam trace. Verify the replay before use."""
    path = _path(data.root, split)
    if path.with_suffix(".json").exists():
        return load_bank(data.root, split)
    h = Hybrid(data)
    best = h.save / "best.pt"
    report = json.loads(h.report.read_text())
    digest = vae.digest(best)
    if digest != report["best_sha256"] or report["source"] != h.source:
        raise ValueError("Hybrid checkpoint mismatch")
    if not data.smoke:
        archive = data.root / "runs/stage4_eval/metrics.json"
        if vae.digest(archive) != M4_REPORT:
            raise ValueError("Expected the archived M4-B report")
        old = json.loads(archive.read_text())
        if (old["best_sha256"] != digest or old["source"] != h.source
                or old["val_512"]["weights"] != FIXED):
            raise ValueError("Not the locked M4-B run")
    state = read_pt(best)
    if (state["extra"]["source"] != h.source or state["epoch"] != report["best_epoch"]
            or state["config"] != data.cfg):
        raise ValueError("Stale M4-B state")
    h.net.load_state_dict(state["model"])
    h.net.eval()
    del state
    cached = data.split(split, sequence=False, locked=split == TEST)
    ds = h.prepare(split, cached)
    refs = ds["refs"][:512] if split == VAL else ds["refs"]
    n = len(refs)
    groups, cos, ok, logp, mbr, latent = decode(h, ds, n, 8, return_latents=True)
    del h
    bank = dict(split=split, smoke=data.smoke, hybrid_sha256=digest, source=report["source"],
                report_sha256=None if data.smoke else M4_REPORT, refs=refs,
                cids=cached.get("cids", [])[:n], groups=groups, logp=logp, mbr=mbr, ok=ok, **latent)
    replay = _cosines(bank, data.proj, ds["text"])
    torch.testing.assert_close(replay, cos, atol=1e-6, rtol=0)
    del cached, ds
    if data.enabled:
        torch.cuda.empty_cache()
    if split == VAL:
        bank["morgan"] = []
        for row, gold in zip(groups, refs, strict=True):
            ref = fp(gold)
            bank["morgan"].append({s: similarity(fp(s), ref) for s in set(row)})
    bank["competitors"] = _competitors(groups, refs, ok)
    bank["separation_v1"] = _separation(bank, cos)
    for name, weights in (("raw", None), ("v1", FIXED)):
        pred, align = choose(_scores(bank, cos), weights)
        bank[name] = metrics(data, pred, refs, align, full=weights is not None)
        emit(split=split, replay=name, metrics=bank[name])
    bank["oracle"] = oracle_metrics(groups, refs)
    if not data.smoke:
        expected = (dict(raw=old["val_512"]["beam8"], v1=old["val_512"]["weighted"],
                         oracle=old["val_512"]["oracle8"]) if split == VAL else
                    dict(raw=old[TEST]["beam_raw"], v1=old[TEST]["beam"]))
        for name, row in expected.items():
            for key in ("count", "exact_count", "morgan_fts", "maccs_fts", "rdk_fts", "validity"):
                if key in row and abs(bank[name][key]-row[key]) > 1e-10:
                    raise ValueError(f"M4 replay drift: {split} {name} {key}={bank[name][key]}")
    atomic_save(bank, path)
    meta = dict(sha256=vae.digest(path), hybrid_sha256=digest, split=split,
                count=n, oracle=bank["oracle"], unscored=int((~ok).sum()))
    vae.write_json(path.with_suffix(".json"), meta)
    emit(**meta)
    return load_bank(data.root, split)


def final(root, bank, project, e_text, best_sha256):
    """Paired direct swap and val-tuned swap. Never grid-search test candidates."""
    path = root / "runs/stage5_align_v2/beam_lock.json"
    validation = bank["split"] == VAL
    if not validation:
        lock = json.loads(path.read_text())
        if (lock["best_sha256"] != best_sha256 or lock["hybrid_sha256"] != bank["hybrid_sha256"]
                or lock["val_sha256"] != vae.digest(_path(root, VAL))
                or [r["weights"] for r in lock["sweep"]] != GRID
                or lock["weights"] != max(lock["sweep"], key=quality)["weights"]):
            raise ValueError("Invalid validation beam lock")
    cos = _cosines(bank, project.chem_proj, e_text)
    scores = _scores(bank, cos)
    if validation:
        sweep = grid_search(scores, bank["refs"])
        lock = dict(best_sha256=best_sha256, hybrid_sha256=bank["hybrid_sha256"],
                    val_sha256=bank["sha256"], sweep=sweep, weights=max(sweep, key=quality)["weights"])
        if path.exists() and lock != json.loads(path.read_text()):
            raise ValueError("Refusing to replace the validation beam lock")
        vae.write_json(path, lock)
    data = SimpleNamespace(smoke=bank["smoke"], train_smiles=set())
    if not data.smoke:
        data.train_smiles = {r["smiles"] for r in verified(root / "data/chebi20", vae.TRAIN)}

    def score(weights):
        pred, align = choose(scores, weights)
        return metrics(data, pred, bank["refs"], align, full=True)

    fixed = score(FIXED)
    tuned = fixed if lock["weights"] == FIXED else score(lock["weights"])
    result = dict(bank_sha256=bank["sha256"], hybrid_sha256=bank["hybrid_sha256"],
                  fixed_weights=FIXED, weights=lock["weights"], unscored=int((~bank["ok"]).sum()),
                  v1=bank["v1"], v2_fixed=fixed, v2=tuned, oracle=bank["oracle"],
                  separation_v1=bank["separation_v1"], separation_v2=_separation(bank, cos))
    if validation:
        result["sweep"] = lock["sweep"]
    return result


def smoke(root):
    from train_align import Alignment
    data = Stage3(root, True)
    assert train(data) == 2
    project = Alignment(data).project.eval()
    for split in (VAL, TEST):
        bank = prepare(data, split)
        text = torch.randn(len(bank["refs"]), 64).half()
        report = final(root, bank, project, text, "smoke")
        assert report["v2"]["count"] == len(bank["refs"])
        if split == VAL:
            assert quick(bank, project, text)["exact_count"] == report["v2_fixed"]["exact_count"]
        else:
            assert "sweep" not in report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=[VAL, TEST], default=VAL)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke(Path(tmp))
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        prepare(Stage3(Path(os.environ["WORK_ROOT"]), False), args.split)
