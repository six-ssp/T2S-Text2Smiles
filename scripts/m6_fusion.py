"""M6-2 reference-free pair inference, preregistered validation surface and gates."""
from __future__ import annotations

import argparse
from collections import Counter
import random
import time

import numpy as np
import torch

from m6_metrics import quick
from t2s.models.verifier import ARMS, collate_pairs
from t2s.utils.config import resolve_amp_dtype
from t2s.utils.symbolic import STEREO_FIELDS, encode_smiles_ascii, encode_symbolic_tokens, s

B = (0., .10, .25)
D = (.025, .05, .10, .15)
CONTROL = "control"
SMILES, SYMBOLS = ARMS
MASKS = dict(composition=("formula", "elements", "chain"), stereo=STEREO_FIELDS, tags=("tags",))


def describe(smiles):
    try:
        obj = s(smiles)
        return encode_smiles_ascii(smiles), encode_symbolic_tokens(obj), obj
    except (ValueError, RuntimeError, OverflowError, KeyError, IndexError, RecursionError):
        return None


def describe_bank(bank, workers=None):
    candidates = list(dict.fromkeys(sm for row, mask in zip(bank["groups"], bank["scorable"].tolist(),
                                                            strict=True)
                                    for sm, ok in zip(row, mask, strict=True) if ok))
    values = workers.map(describe, candidates, 32) if workers else map(describe, candidates)
    return dict(zip(candidates, values, strict=True))


def standardize(logits, usable):
    """Population moments over usable draws only (including beam duplicates)."""
    x = logits.float().masked_fill(~usable, 0)
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite verifier logits")
    n = usable.sum(1, keepdim=True).clamp_min(1)
    centered = (x-x.sum(1, keepdim=True)/n).masked_fill(~usable, 0)
    sd = (centered.square().sum(1, keepdim=True)/n).sqrt()
    return (centered/sd.clamp_min(.25)).clamp(-3, 3)


def _pairs(groups, masks, prompts, chem, hidden):
    """Deduplicate for compute, not for moments or consensus. No reference argument."""
    reasons, pairs, repeats = Counter(), [], 0
    for i, (row, mask, prompt) in enumerate(zip(groups, masks, prompts, strict=True)):
        positions = {}
        for j, (sm, ok) in enumerate(zip(row, mask, strict=True)):
            if ok:
                positions.setdefault(sm, []).append(j)
        if not positions:
            reasons["none_scorable"] += 1
            continue
        if any(chem[sm] is None for sm in positions):
            reasons["descriptor"] += 1
            continue
        if any(4 + len(prompt) + len(chem[sm][0]) + len(chem[sm][1]) > 512 for sm in positions):
            reasons["overflow"] += 1
            continue
        for sm, js in positions.items():
            chars, fields, descriptor = chem[sm]
            if hidden:
                fields = encode_symbolic_tokens(descriptor, mask=hidden)
            pairs.append(((prompt, chars, fields), i, js))
            repeats += len(js)-1
    return pairs, dict(abstained=sum(reasons.values()), causes=dict(reasons),
                       unique_pairs=len(pairs), reused_draws=repeats)


@torch.inference_mode()
def verify(bank, prompts, chem, model, tokenizer, arm, *, hidden=()):
    """Return normalized V and telemetry; zeros for every slot of an abstention."""
    start = time.monotonic()
    ok = bank["scorable"]
    pairs, info = _pairs(bank["groups"], ok.tolist(), prompts, chem, hidden)
    device = next(model.parameters()).device
    dtype, _ = resolve_amp_dtype("bf16", device)
    scores = torch.zeros_like(ok, dtype=torch.float)
    parts = 2 if arm == SMILES else 3
    pairs.sort(key=lambda p: sum(map(len, p[0][:parts])))
    widths, latencies = Counter(), []
    gpu_times = []
    for at in range(0, len(pairs), 64):
        chunk = pairs[at:at+64]
        tick = time.monotonic()
        batch = collate_pairs([r[0] for r in chunk], tokenizer, arm, device)
        widths[batch["ids"].size(1)] += 1
        if device.type == "cuda":
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            first.record()
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            out = model(**batch)
        if device.type == "cuda":
            last.record()
        logits = out.tolist()
        if device.type == "cuda":
            gpu_times.append(first.elapsed_time(last))
        latencies.append(1000 * (time.monotonic()-tick))
        for (_, i, js), v in zip(chunk, logits, strict=True):
            scores[i, js] = v
    info.update(seconds=time.monotonic()-start, gpu_seconds=sum(gpu_times)/1000,
                padded_widths=dict(widths), batches=len(latencies),
                batch_ms_p50_p95=np.percentile(latencies, [50, 95]).tolist() if latencies else [])
    return standardize(scores, ok), info


def choose(bank, b, d=0., v=None, *, lm=.25, align=1.):
    ok = bank["scorable"]
    score = lm*bank["logp"] + align*bank["cos"] + b*bank["mbr"]
    if d:
        if v is None or v.shape != ok.shape:
            raise ValueError("Verifier scores required")
        score += d*v
    first = bank["valid"].long().argmax(1)
    top = score.masked_fill(~ok, -torch.inf).argmax(1)
    idx = torch.where(ok.any(1), top, first)
    return [row[j] if valid else "" for row, j, valid in
            zip(bank["groups"], idx.tolist(), bank["valid"].any(1).tolist(), strict=True)]


def surface(bank, refs, signals):
    grid = {}
    for arm in (CONTROL, *ARMS):
        rows = []
        for d in ((0.,) if arm == CONTROL else D):
            for b in B:
                stats = quick(choose(bank, b, d, signals.get(arm)), refs)
                rows.append(dict(arm=arm, b=b, d=d, J=stats["exact_match"]+stats["morgan_fts"], **stats))
        grid[arm] = rows
    return grid


def best(rows):
    return max(rows, key=lambda x: (x["J"], x["exact_count"], -x["d"], -x["b"]))


def admit(proposed, base):
    return (proposed["exact_count"] >= base["exact_count"]+5 and proposed["J"] > base["J"]
            and proposed["morgan_fts"] >= base["morgan_fts"]-.002)


def decide(grid):
    """Only the symbol rule competes with control. Lock the matched ablation even on failure."""
    winners = {arm: best(rows) for arm, rows in grid.items()}
    symbol = winners[SYMBOLS]
    matched = next(r for r in grid[SMILES] if (r["b"], r["d"]) == (symbol["b"], symbol["d"]))
    admitted = admit(symbol, winners[CONTROL])
    return dict(best=winners, locked={CONTROL: winners[CONTROL], SMILES: matched, SYMBOLS: symbol},
                admitted=admitted, chosen=symbol if admitted else winners[CONTROL])


def width_gate(ten, sixteen, *, seconds_budget=3600):
    ratio = sixteen["seconds"]/ten["seconds"]
    projected = sixteen["seconds"]*(3273+583+8)/512
    quality = admit(sixteen["decision"]["chosen"], ten["decision"]["chosen"])
    upgrade = quality and ratio <= 1.6 and projected <= seconds_budget
    return dict(quality=quality, time_ratio=ratio, projected_seconds=projected,
                budget_seconds=seconds_budget, selected_width=16 if upgrade else 10)


def shuffled(prompts):
    # A seeded single cycle: no fixed row; only text changes, never the bank.
    order = list(range(len(prompts)))
    random.Random(42).shuffle(order)
    result = [None]*len(order)
    for i, j in zip(order, order[1:]+order[:1], strict=True):
        result[i] = prompts[j]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    for x in (0., .1):
        v = standardize(torch.tensor([[x, x+1]]), torch.ones((1, 2), dtype=torch.bool))
        torch.testing.assert_close(v, torch.tensor([[-1., 1.]]))
