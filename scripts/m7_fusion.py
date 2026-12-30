"""M7-2 candidate-only pooling and fusion. Only surface() joins validation labels."""
from __future__ import annotations

import argparse
from itertools import product

import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from m6_metrics import quick
from t2s.models.verifier import ARMS_V2 as ARMS
from t2s.utils.symbolic import STEREO_FIELDS

CONTROL = "control"
SMILES, SYMBOLS = ARMS
MASKS = dict(composition=("formula", "elements", "chain"), stereo=STEREO_FIELDS)
B = (0., .10, .25)
D = (0., .05, .10, .15, .25, .35)
GRID = dict(
    single=dict(lm=[.25], align=1., align_v2=0., w_ag=[0.], b=list(B), d=list(D)),
    ensemble=dict(lm=[.125, .25], align=.65, align_v2=.35, w_ag=[0., .10, .25],
                  b=[.10], d=[0., .05, .15]),
    points="d=0 shared by both arms: 33 per single width, 30 ensemble",
    objective="max J=Exact+Morgan, hits, lower d, b, w_ag, lm, control/SMILES/RDKit, narrower width",
    selection="Best positive-d rule per verifier, control at d=0. All three compete for production.",
    lm="max over all draws of the same canonical isomer, raw logp / decoded length**0.6",
    consensus="Morgan r2/2048 mean over the other 19 raw slots, repeats count, invalid votes zero",
    fallback="Only jointly re-encodable candidates compete; else highest valid LM, else blank",
    ties="First in descending LM; stable M7 then M6 beam order",
)
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _pool_row(pair):
    """One prompt, two lists of (SMILES, normalized LM, valid) draws."""
    # Record individual draws first: only the set of options, not the voting
    # distribution, is deduplicated. Agreement requires distinct generators.
    graphs, scores, voters = {}, {}, []
    for source, draws in enumerate(pair):
        for value, logp, valid in draws:
            mol = Chem.MolFromSmiles(value) if value and valid else None
            if mol is None or not mol.GetNumAtoms():
                continue
            sm = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if sm not in graphs:
                graphs[sm] = _MORGAN.GetFingerprint(mol)
                scores[sm] = {}
            voters.append(graphs[sm])
            lm = scores[sm]
            lm[source] = max(lm.get(source, logp), logp)
    ordered = sorted(scores, key=lambda s: max(scores[s].values()), reverse=True)
    # Every listed graph has one self-vote. Subtract it once; all other
    # occurrences remain, including duplicates from that same generator.
    votes = [(sum(DataStructs.BulkTanimotoSimilarity(graphs[s], voters))-1.)/19 for s in ordered]
    padding = 20-len(ordered)
    return (ordered + [""]*padding,
            [max(scores[s].values()) for s in ordered] + [0.]*padding,
            [int(len(scores[s]) == 2) for s in ordered] + [0]*padding,
            votes + [0.]*padding)


def _draws(bank, n):
    identity = bank.get("identity", {})
    lp, valid = bank["logp"], bank["valid"]
    if (identity.get("width", 10) != 10 or identity.get("alpha", .6) != .6
            or lp.shape != (n, 10) or valid.shape != lp.shape or valid.dtype != torch.bool
            or len(bank["groups"]) != n or any(len(row) != 10 for row in bank["groups"])
            or not lp.isfinite().all()):
        raise ValueError("Expected aligned, finite Beam-10 draws at alpha=.6")
    if "raw_logp" in bank:
        norm = bank["raw_logp"]/bank["lengths"].float().pow(.6)
        if not torch.allclose(norm.float(), lp.float(), atol=1e-5):
            raise ValueError("Inconsistent length-normalized logp")
    return [list(zip(row, scores, flags, strict=True)) for row, scores, flags in
            zip(bank["groups"], lp.tolist(), valid.tolist(), strict=True)]


def pool(m7, m6, workers=None):
    """Pool matched B10 banks. Blank right padding is never a candidate."""
    n = len(m7["groups"])
    if not n or len(m6["groups"]) != n:
        raise ValueError("Mismatched prompt counts")
    for key in ("cids", "prompts_sha256"):
        if key in m7 and key in m6 and m7[key] != m6[key]:
            raise ValueError("Mismatched prompt order")
    pairs = list(zip(_draws(m7, n), _draws(m6, n), strict=True))
    rows = workers.map(_pool_row, pairs, 8) if workers else map(_pool_row, pairs)
    groups, logp, agree, mbr = zip(*rows, strict=True)
    valid = torch.tensor([[bool(sm) for sm in row] for row in groups])
    return dict(groups=list(groups), valid=valid, logp=torch.tensor(logp, dtype=torch.float32),
                agree=torch.tensor(agree, dtype=torch.float32), mbr=torch.tensor(mbr, dtype=torch.float32))


def attach_cosines(bank, v4, v2):
    """Join two separate re-encodings of the *entire* union, not source-only scores."""
    valid = bank["valid"]
    for cos, ok in (v4, v2):
        if (cos.shape != valid.shape or ok.shape != valid.shape or ok.dtype != torch.bool
                or not cos.isfinite().all()):
            raise ValueError("Inconsistent pooled re-encoding")
    bank.update(cos=v4[0].float(), cos2=v2[0].float(), scorable=valid & v4[1] & v2[1])
    return bank


def _pick(bank, score):
    ok, valid = bank["scorable"], bank["valid"]
    if ok.dtype != torch.bool or ok.shape != valid.shape or (ok & ~valid).any():
        raise ValueError("Invalid eligibility mask")
    if score.shape != ok.shape or not score.isfinite().all():
        raise ValueError("Invalid fusion scores")
    top = score.masked_fill(~ok, -torch.inf).argmax(1)
    # Both the original bank and the pooled one are in descending LM order.
    first = valid.long().argmax(1)
    indices = torch.where(ok.any(1), top, first)
    return [row[i] if any_valid else "" for row, i, any_valid in
            zip(bank["groups"], indices.tolist(), valid.any(1).tolist(), strict=True)]


def choose(bank, rule, v=None):
    """Score a frozen rule, with no gold, prompt IDs, or beam outcomes as features."""
    dual = "agree" in bank
    if dual != (rule["track"] == "ensemble"):
        raise ValueError("Fusion rule and candidate bank disagree")
    score = rule["lm"]*bank["logp"].float() + rule["align"]*bank["cos"].float()
    if dual:
        score += rule["align_v2"]*bank["cos2"] + rule["w_ag"]*bank["agree"]
    score += rule["b"]*bank["mbr"].float()
    if rule["d"]:
        if v is None or v.shape != score.shape:
            raise ValueError("Expected within-prompt verifier scores")
        score += rule["d"]*v.float()
    return _pick(bank, score)


def standalone(bank, v):
    """Diagnostic only: select on normalized verifier scores alone."""
    return _pick(bank, v.float())


def predictions(bank, signals, rules):
    return {key: choose(bank, rule, signals.get(rule["arm"])) for key, rule in rules.items()}


def _rules(track):
    spec = GRID[track]
    for lm, ag, b, d in product(*(spec[key] for key in ("lm", "w_ag", "b", "d"))):
        # The d=0 boundary is identical for both verifiers. Score it only once.
        for arm in ARMS if d else (CONTROL,):
            yield dict(track=track, arm=arm, lm=lm, align=spec["align"],
                       align_v2=spec["align_v2"], w_ag=ag, b=b, d=d)


def surface(bank, refs, signals):
    """Validation-only sweep over a completely specified finite set."""
    track = "ensemble" if "agree" in bank else "single"
    grid = {arm: [] for arm in (CONTROL, *ARMS)}
    for rule in _rules(track):
        arm = rule["arm"]
        stats = quick(choose(bank, rule, signals.get(arm)), refs)
        grid[arm].append(dict(rule, **stats, J=stats["exact_match"]+stats["morgan_fts"]))
    return grid


def _quality(row):
    return (row["J"], row["exact_count"], -row["d"], -row["b"], -row["w_ag"], -row["lm"],
            -(CONTROL, *ARMS).index(row["arm"]))


def best(rows):
    return max(rows, key=_quality)


def decide(grid):
    """Keep live verifier ablations even if a zero-d rule wins production."""
    locked = {arm: best(grid[arm]) for arm in (CONTROL, *ARMS)}
    # Also lock an equal-coefficient SMILES comparator for mechanistic attribution.
    matched = next(row for row in grid[SMILES] if all(
        row[k] == locked[SYMBOLS][k] for k in ("lm", "w_ag", "b", "d")))
    return dict(best=locked, locked=locked, matched_smiles=matched, chosen=best(locked.values()))


def single_decision(decisions):
    if set(decisions) != {10, 16}:
        raise ValueError("Require both independent B10 and B16 decisions")
    width = max(decisions, key=lambda w: (_quality(decisions[w]["chosen"]), -w))
    return dict(width=width, **decisions[width])


def smoke():
    row = ["OCC", "CO"] + [""]*8
    bank = dict(groups=[row], valid=torch.tensor([list(map(bool, row))]), logp=-torch.arange(10.)[None])
    dual = pool(bank, bank)
    cos = (torch.zeros_like(dual["logp"]), dual["valid"])
    attach_cosines(dual, cos, cos)
    signals = {arm: cos[0] for arm in ARMS}
    result = decide(surface(dual, ["CCO"], signals))
    assert predictions(dual, signals, result["locked"])[CONTROL] == ["CCO"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    smoke()
