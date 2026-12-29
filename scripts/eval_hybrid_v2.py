"""M5-2: lock two validation rules, then score one shared ChEBI Beam=10 bank."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch

from eval_hybrid import GRID, choose, decode, grid_search
from eval_onmanifold_rerank import both, consensus, metrics, oracle_metrics
from m5_beams import M4_REPORT, TEST, VAL, _cosines, _scores, load_bank
from sample_and_eval import PROMPTS, fp, quality, similarity
from stage3 import emit, read_pt, vae, verified
from train_align import Alignment, features
from train_hybrid_v2 import DataV2, HybridV2, M51_SHA, RUN, train
from t2s.utils.chemistry import canonicalize_smiles


# Ordered exactly like M3/M4 PROMPTS. Stereo is assessed only for chiral targets.
TARGETS = (
    ("Fluorobenzene", "Fc1ccccc1"),
    ("3-Fluoropyridine", "Fc1cccnc1"),
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("L-serine", "N[C@@H](CO)C(=O)O"),
    ("Beta-lactam", "O=C1CCN1"),
    ("Methyl beta-D-glucoside", "CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O"),
    ("Caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
    ("Palmitic acid", "CCCCCCCCCCCCCCCC(=O)O"),
)


def paired_banks(bank):
    """Prefix of ONE sorted raw search, never eight survivors of a rerank.

    Consensus depends on the candidate set: beams 9 and 10 must have no
    influence on the Beam=8 MBR term.
    """
    groups, cos, ok, logp, mbr = bank
    if (any(len(row) != 10 for row in groups) or (logp[:, 1:] > logp[:, :-1]).any()
            or any(t.shape != (len(groups), 10) for t in (cos, ok, logp, mbr))):
        raise ValueError("Expected sorted Beam=10 bank")
    prefix = [row[:8] for row in groups]
    return {8: (prefix, cos[:, :8], ok[:, :8], logp[:, :8], consensus(prefix)), 10: bank}


def validation(h):
    ds = h.prepare(VAL)
    refs = ds["refs"][:512]
    if not h.data.smoke and len(refs) != 512:
        raise ValueError("Expected first 512 eligible validation prompts")
    ds["text"] = ds["text"].to(h.data.device)

    def score(bank, weights=None):
        pred, cos = choose(bank, weights)
        return metrics(h.data, pred, refs, cos, full=True)

    val = dict(split=VAL, count=len(refs), selection="max(morgan_fts+exact_match, tie=exact_match)",
               beam_size=10, length_penalty=.6, sweep={}, weights={},
               greedy=score(decode(h, ds, len(refs), 1)),
               text_only=score(decode(h, ds, len(refs), 1, drop=True)))
    for k, bank in paired_banks(decode(h, ds, len(refs), 10)).items():
        label = f"beam{k}"
        sweep = grid_search(bank, refs)
        val["sweep"][label] = sweep
        weights = val["weights"][label] = max(sweep, key=quality)["weights"]
        val[f"oracle{k}"] = oracle_metrics(bank[0], refs)
        val[label+"_unscored"] = int((~bank[2]).sum())
        val[label+"_raw"] = score(bank) if k == 8 else val["beam8_raw"]
        val[label+"_weighted"] = score(bank, weights)
        emit(beam=k, weights=weights, oracle=val[f"oracle{k}"], weighted=val[label+"_weighted"])
    return val


def load_best(data):
    h = HybridV2(data)
    report = json.loads(h.report.read_text())
    path = h.save / "best.pt"
    if (not report.get("training_complete") or report["best_sha256"] != vae.digest(path)
            or report["source"] != h.source or report["config"] != data.cfg
            or h.c["beam_size"] != 10 or h.c["length_penalty"] != .6):
        raise ValueError("Unfinished training or hybrid checkpoint mismatch")
    state = read_pt(path)
    if (state["config"] != data.cfg or state["epoch"] != report["best_epoch"]
            or state["extra"]["source"] != h.source or state["extra"]["phase"] != "deep"):
        raise ValueError("Wrong hybrid EMA provenance")
    h.net.load_state_dict(state["model"])
    h.net.eval().requires_grad_(False)
    return h, report


def checked_weights(h, report):
    path = h.report.with_name("weights.json")
    if not path.exists() or report.get("weights_sha256") != vae.digest(path):
        raise ValueError("Missing or changed validation lock")
    val = json.loads(path.read_text())
    if (val != report["val_512"] or val["source"] != h.source or val["split"] != VAL
            or val["best_sha256"] != report["best_sha256"] or val["beam_size"] != 10
            or val["length_penalty"] != .6 or (not h.data.smoke and val["count"] != 512)):
        raise ValueError("Validation provenance mismatch")
    for label in ("beam8", "beam10"):
        sweep = val["sweep"][label]
        if ([row["weights"] for row in sweep] != GRID
                or max(sweep, key=quality)["weights"] != val["weights"][label]):
            raise ValueError("Validation sweep or winner changed")
    return val["weights"]


def load_locked(data):
    """Read-only entry point for PCDes. No validation, test generation or tuning."""
    h, report = load_best(data)
    if not report.get("evaluation_complete"):
        raise ValueError("M5-2 ChEBI evaluation not sealed")
    return h, report, checked_weights(h, report)["beam10"]


def excluded(data, ds):
    """Match the M3/M4 3,300 denominator: append 27 empty predictions."""
    if data.smoke:
        return ["CN"]
    rows = verified(data.folder, "test_rdkit.jsonl")
    if len(rows) != 3300 or data.train_keys.intersection(r["inchikey"] for r in rows):
        raise ValueError("Benchmark size or leakage")
    _, kept = vae.encode_rows(data.tok, [], [r for r in rows if r["selfies"]],
                              data.cfg["data"]["max_mol_len"])
    if (len(kept) != 3273 or ds["cids"] != [r["cid"] for r in kept]
            or ds["refs"] != [r["smiles"] for r in kept]):
        raise ValueError("Test cache and benchmark disagree")
    return [r["smiles"] for r in rows if r.get("ids") is None]


def baselines(data, ds, missing):
    """Re-use the sealed historical rows, adding the previously absent v2 full score."""
    if data.smoke:
        return {}, [dict(prompt=p, hybrid="", flow="") for p in PROMPTS], {}
    old = data.root / "runs/stage4_eval/metrics.json"
    align = data.root / "runs/stage5_align_v2/metrics.json"
    if vae.digest(old) != M4_REPORT or vae.digest(align) != M51_SHA:
        raise ValueError("Historical report changed")
    m4, m5 = json.loads(old.read_text()), json.loads(align.read_text())
    bank, ref = load_bank(data.root, TEST), m5["beam"][TEST]
    if (bank["smoke"] or bank["sha256"] != ref["bank_sha256"]
            or bank["hybrid_sha256"] != m4["best_sha256"] or bank["source"] != m4["source"]
            or bank["refs"] != ds["refs"] or bank["cids"] != ds["cids"]):
        raise ValueError("Historical candidate bank mismatch")
    cos = _cosines(bank, data.proj, ds["text"])
    pred, chosen = choose(_scores(bank, cos), ref["weights"])
    replay = metrics(data, pred, ds["refs"], chosen)
    for key in ("exact_count", "validity", "morgan_fts", "maccs_fts", "rdk_fts", "bleu4"):
        if abs(replay[key] - ref["v2"][key]) > 1e-10:
            raise ValueError(f"M4-B v2 replay drift: {key}")
    full = metrics(data, pred, ds["refs"], chosen, missing, full=True)
    result = dict(m4_report_sha256=M4_REPORT, m51_report_sha256=M51_SHA,
                  m4_bank_sha256=bank["sha256"])
    for split, reranked in ((TEST, ref["v2"]), ("test_rdkit", full)):
        result[split] = dict(m4[split], m4b_v2=reranked)
    return result, m4["probes"], m5["retrieval"]


def probe_scores(pred, target):
    smiles = canonicalize_smiles(pred) or ""
    ref = canonicalize_smiles(target)
    exact = smiles == ref
    return dict(smiles=smiles, reference=ref, exact_match=exact,
                connectivity_match=canonicalize_smiles(smiles, False) == canonicalize_smiles(ref, False),
                stereochemistry_match=exact if "@" in ref else None,
                morgan_fts=similarity(fp(smiles), fp(ref)))


def probes(h, old, weights):
    if [r["prompt"] for r in old] != PROMPTS:
        raise ValueError("M4-B probe order or content changed")
    # h.align.text was adapted with the decoder. Re-load the original, immutable
    # stage5_align_v2 text tower for MLP conditioning and the alignment score.
    data = h.data
    align = Alignment(data).eval().requires_grad_(False)
    if not data.smoke:
        align.load_state_dict(read_pt(data.stage2)["model"])
    tokens = align.tokenize([dict(description=p) for p in PROMPTS])
    dummy = torch.zeros(len(tokens), data.cfg["alignment"]["chem_in_dim"])
    text = torch.cat([r["e_text"] for r in features(align, data, tokens, dummy)]).to(data.device)
    del align
    ds = dict(tokens=tokens, text=text, prior=h.predict(text))
    pred, cos = choose(decode(h, ds, len(tokens), 10), weights)
    return [dict(name=name, prompt=row["prompt"], m3=row["flow"], m4b=row["hybrid"],
                 mean_reenc_align_cos=c, **probe_scores(s, ref))
            for (name, ref), row, s, c in zip(TARGETS, old, pred, cos.tolist(), strict=True)]


def run(data):
    # Prevent concurrent invocations from independently validating and replacing
    # each other's locks. A normal Python exception also releases this guard.
    guard = data.root / "runs" / RUN / "evaluating.lock"
    guard.touch(exist_ok=False)
    try:
        return _evaluate(data)
    finally:
        guard.unlink()


@torch.no_grad()
def _evaluate(data):
    h, report = load_best(data)
    if any(k in report for k in ("evaluation_complete", "test", TEST, "test_rdkit", "probes")):
        raise FileExistsError("M5-2 already scored; read metrics.json")
    lock = h.report.with_name("weights.json")
    if not lock.exists() and not ({"val_512", "weights_sha256"} & report.keys()):
        val = dict(validation(h), best_sha256=report["best_sha256"], source=h.source)
        vae.write_json(lock, val)
        # Anchor the lock in a second file BEFORE opening any held-out prompts.
        report.update(val_512=val, weights_sha256=vae.digest(lock))
        vae.write_json(h.report, report)
    weights = checked_weights(h, report)
    emit(weights_sha256=report["weights_sha256"], weights=weights)
    report_sha = vae.digest(h.report)
    ds = h.prepare(TEST, locked=True)
    refs, missing = ds["refs"], excluded(data, ds)
    ds["text"] = ds["text"].to(data.device)
    previous, old, retrieval = baselines(data, ds, missing)
    result = dict(report, baselines=previous, retrieval=retrieval, test_previously_seen=True,
                  novelty_reference="ChEBI-20 train_no_leak", beam8_is_top8_prefix=True)

    def score(name, bank, rule=None):
        for key, row in both(data, choose(bank, rule), refs, missing).items():
            result.setdefault(key, {})[name] = row
            emit(model=name, split=key, **row)

    score("greedy", decode(h, ds, len(refs), 1))
    banks = paired_banks(decode(h, ds, len(refs), 10))
    score("beam8_raw", banks[8])
    for scope in (TEST, "test_rdkit"):
        # Both raw top-1 outputs are identical by construction, even if invalid.
        result[scope]["beam10_raw"] = result[scope]["beam8_raw"]
    for k, bank in banks.items():
        score(f"beam{k}_weighted", bank, weights[f"beam{k}"])
    rows = probes(h, old, weights["beam10"])
    result.update(probes=rows, probe_exact_count=sum(r["exact_match"] for r in rows),
                  test=result[TEST]["beam10_weighted"], evaluation_complete=True)
    if vae.digest(h.report) != report_sha or vae.digest(lock) != report["weights_sha256"]:
        raise ValueError("Evaluation files changed during scoring")
    vae.write_json(h.report, result)
    emit(metrics_sha256=vae.digest(h.report), probe_exact_count=result["probe_exact_count"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = DataV2(Path(tmp), True)
            train(data)
            result = run(data)
            assert len(result["probes"]) == 8 and result["test_rdkit"]["beam10_weighted"]["excluded"] == 1
            assert load_locked(data)[2] == result["val_512"]["weights"]["beam10"]
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        run(DataV2(Path(os.environ["WORK_ROOT"]), False))
