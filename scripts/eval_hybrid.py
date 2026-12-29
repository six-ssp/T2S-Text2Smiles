"""Validation-only selection of hybrid beam reranking, then paired test and probes."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch

from eval_onmanifold_rerank import (both, consensus, metrics, oracle_metrics, pick, quality,
                                    reencode, trace_path)
from sample_and_eval import Evaluation, PROMPTS, fp, similarity
from stage3 import Stage3, emit, read_pt, vae
from train_hybrid_decoder import Hybrid, train
from train_align import features

# Relative weights on raw logp / length**0.6, cosine and MBR.
# The pure LM is a separate control; all three signals participate in this arm.
GRID = [dict(lm=x, align=1., mbr=y) for x in (.025, .1, .25, .5, 1., 2.)
        for y in (.1, .25, .5, 1., 2.)]


def decode(h, ds, count, beam, drop=False, *, return_latents=False):
    data, tok = h.data, h.data.tok
    # Bucket using prompt length only. Never use target lengths for inference.
    order = sorted(range(count), key=lambda i: len(ds["tokens"][i]))
    groups, chunks = [None]*count, []
    with data.amp():
        for i, idx in enumerate(vae.batches(order, 64 if beam > 1 else 192)):
            seq, lp = h.net.decode_beam(*h.inputs(ds, idx, drop), tok.bos_id, tok.eos_id,
                                        beam_size=beam, length_penalty=h.c["length_penalty"])
            if not torch.isfinite(lp).all():
                raise FloatingPointError("Invalid beam score")
            for j, row in zip(idx, seq.tolist()):
                groups[j] = [h.smiles(x) for x in row]
            chunks.append(lp.cpu())
            if count > 512 and i % 10 == 0:
                emit(beam=beam, batches=i+1)
    cos, ok, *extra = reencode(data, groups, ds["text"][:count], return_latents=return_latents)
    return groups, cos, ok, torch.cat(chunks)[torch.tensor(order).argsort()], consensus(groups), *extra


def choose(bank, weights=None):
    groups, cos, ok, logp, mbr = bank
    if weights is None:  # pure beam, including any invalid top prediction
        return [row[0] for row in groups], cos[:, 0]
    score = weights["lm"]*logp + weights["align"]*cos + weights["mbr"]*mbr
    return pick(groups, cos, ok, score)


def grid_search(bank, refs):
    # Score only the selection metrics here. Cache repeated graph comparisons.
    scores = []
    for row, gold in zip(bank[0], refs, strict=True):
        ref = fp(gold)
        scores.append({s: similarity(fp(s), ref) for s in set(row)})
    sweep = []
    for weights in GRID:
        pred, _ = choose(bank, weights)
        hits = sum(a == b for a, b in zip(pred, refs, strict=True))
        morgan = sum(row[s] for row, s in zip(scores, pred, strict=True))/len(refs)
        sweep.append(dict(weights=weights, exact_count=hits, exact_match=hits/len(refs),
                          morgan_fts=morgan))
    return sweep


def precision_audit(data, split, mlp, flow):
    """Diagnostic only: never pass a reference latent to the hybrid."""
    n = min(256, len(mlp))
    z = split["z_norm"][:n].float()
    refs = split["smiles"][:n]
    noise = torch.randn(z.shape, generator=torch.Generator().manual_seed(1234)).to(z.device)
    noise /= noise.square().mean().sqrt()
    rows = []
    for sigma in (0., .005, .05, .2, .4, .66):
        pred = data.decode(z+sigma*noise)
        rows.append(dict(rmse=sigma, exact_count=sum(a == b for a, b in zip(pred, refs))))
    return dict(count=n, seed=1234, perturbations=rows,
                mlp_rmse=(mlp[:n]-z).square().mean().sqrt().item(),
                flow_rmse=(flow[:n]-z).square().mean().sqrt().item())


def validation(h, ev):
    data = h.data
    split = data.split("val_len256")
    ds = h.prepare("val_len256", split)
    refs = ds["refs"][:512]

    def evaluate(bank, weights=None):
        pred, cos = choose(bank, weights)
        return metrics(data, pred, refs, cos, full=True)

    greedy = evaluate(decode(h, ds, len(refs), 1))
    dropped = evaluate(decode(h, ds, len(refs), 1, True))
    prior = ds["prior"]
    ds["prior"] = ev.generate(split, 1, dict(solver="heun", num_steps=ev.steps, cfg_scale=3.),
                              42000, len(refs))[:, 0]
    flow = evaluate(decode(h, ds, len(refs), 1))
    diagnostic = precision_audit(data, split, prior, ds["prior"])
    ds["prior"] = prior
    beam5 = evaluate(decode(h, ds, len(refs), 5))
    beams = decode(h, ds, len(refs), h.c["beam_size"])
    sweep = grid_search(beams, refs)
    weights = max(sweep, key=quality)["weights"]
    weighted = evaluate(beams, weights)
    emit(weights=weights, weighted=weighted, greedy=greedy, text_only=dropped)
    return dict(greedy=greedy, text_only=dropped, flow=flow, sweep=sweep, weights=weights,
                beam5=beam5, beam8=evaluate(beams), weighted=weighted,
                oracle8=oracle_metrics(beams[0], refs),
                unscored_beams=int((~beams[2]).sum()), precision=diagnostic)


def baseline_cosines(data, ev, m3, ds):
    """Score saved predictions only. M3's mean_align_cos is a different, pre-decode score."""
    trace = read_pt(trace_path(ev))
    if trace["gold"] != ds["refs"] or trace["lock"] != m3["lock"]:
        raise ValueError("M3 prediction order or lock changed")
    groups = list(zip(*vae.batches(trace["pred"], len(ds["refs"])), strict=True))
    cos, _ = reencode(data, groups, ds["text"])
    for scope in ("test_len256", "test_rdkit"):
        for i, name in enumerate(("mlp", "flow_1", "flow_8")):
            row = m3[scope][name]
            row["mean_reenc_align_cos"] = cos[:, i].double().sum().item()/row["count"]


def probes(h, weights, m3):
    data = h.data
    # h.align.text shares the *adapted* tower. Use the original frozen M2 for prior/ranking.
    from train_align import Alignment
    locked = Alignment(data)
    if not data.smoke:
        locked.load_state_dict(read_pt(data.stage2)["model"])
    tokens = locked.tokenize([dict(description=p) for p in PROMPTS])
    dummy = torch.zeros(len(tokens), data.cfg["alignment"]["chem_in_dim"])
    text = torch.cat([r["e_text"] for r in features(locked, data, tokens, dummy)]).to(data.device)
    ds = dict(tokens=tokens, text=text, prior=h.predict(text))
    smiles, cos = choose(decode(h, ds, len(tokens), h.c["beam_size"]), weights)
    if [r["prompt"] for r in m3] != PROMPTS:
        raise ValueError("M3 probes changed")
    return [dict(prompt=p, flow=old["smiles"], hybrid=s, mean_reenc_align_cos=a)
            for p, old, s, a in zip(PROMPTS, m3, smiles, cos.tolist(), strict=True)]


@torch.no_grad()
def run(data):
    h, ev = Hybrid(data), Evaluation(data)
    folder = data.root / "runs/stage4_eval"
    lock, path = folder / "weights.json", folder / "metrics.json"
    if path.exists():
        raise FileExistsError("Already scored; use metrics.json")
    report = json.loads(h.report.read_text())
    best = h.save / "best.pt"
    if report["best_sha256"] != vae.digest(best) or report["source"] != h.source:
        raise ValueError("Hybrid checkpoint mismatch")
    state = read_pt(best)
    if (state["extra"]["source"] != h.source or state["epoch"] != report["best_epoch"]
            or state["config"] != data.cfg):
        raise ValueError("Stale checkpoint")
    h.net.load_state_dict(state["model"])
    h.net.eval()
    del state
    if not lock.exists():
        vae.write_json(lock, dict(best_sha256=report["best_sha256"], **validation(h, ev)))
    val = json.loads(lock.read_text())
    weights = val["weights"]
    if (val["best_sha256"] != report["best_sha256"] or weights != max(val["sweep"], key=quality)["weights"]
            or [r["weights"] for r in val["sweep"]] != GRID):
        raise ValueError("Validation lock mismatch")
    if data.smoke:
        m3 = dict(demos=[dict(prompt=p, smiles="C") for p in PROMPTS])
        a = {}
    else:
        m3 = json.loads(ev.metrics.read_text())
        a = json.loads((folder / "m4a_rerank_metrics.json").read_text())
        if a["sha256"] != ev.hashes or a["provenance"] != data.provenance:
            raise ValueError("Inconsistent M4-A sources")
    split, missing = ev.test_data()
    ds = h.prepare("test_len256", split)
    if not data.smoke:
        baseline_cosines(data, ev, m3, ds)
    refs = ds["refs"]
    result = dict(report, val_512=val, m4a=a, retrieval=m3.get("retrieval"), test_previously_seen=True)
    for name, k, b in [("greedy", 1, None), ("beam_raw", h.c["beam_size"], None),
                       ("beam", h.c["beam_size"], weights)]:
        if b is None:  # raw and weighted share exactly the same decoded beams
            bank = decode(h, ds, len(refs), k)
        rows = both(data, choose(bank, b), refs, missing)
        for key, scores in rows.items():
            if key not in result:
                result[key] = dict(m3.get(key, {}), m4a=a.get(key))
            result[key][name] = scores
            emit(model=name, split=key, **scores)
    result["probes"] = probes(h, weights, m3["demos"])
    result["test"] = result["test_len256"]["beam"]  # dashboard summary
    vae.write_json(path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = Stage3(Path(tmp), True)
            train(data)
            report = run(data)
            assert report["test_rdkit"]["beam"]["count"] == 4
            assert len(report["probes"]) == 8
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        run(Stage3(Path(os.environ["WORK_ROOT"]), False))
