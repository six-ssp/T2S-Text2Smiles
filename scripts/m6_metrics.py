"""M6 outcome analysis only. Nothing here participates in candidate scoring."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t2s.utils.chemistry import canonicalize_smiles
from t2s.utils.symbolic import s

MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
CHIRAL = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
CLASSES = ("invalid", "exact", "stereo_only", "connectivity", "formula_mismatch")
BOOTSTRAPS, SEED = 10000, 42
canonical = lru_cache(maxsize=100000)(canonicalize_smiles)


def _check(items, refs):
    if not refs or len(items) != len(refs):
        raise ValueError("Expected equal, nonempty predictions and references")
    if not all(map(canonical, refs)):
        raise ValueError("Invalid reference molecule")


@lru_cache(maxsize=65000)
def _mol(smiles):
    return Chem.MolFromSmiles(smiles)


@lru_cache(maxsize=90000)
def _bits(smiles):
    return MORGAN.GetFingerprint(_mol(smiles))


@lru_cache(maxsize=90000)
def _maccs(smiles):
    return MACCSkeys.GenMACCSKeys(_mol(smiles))


@lru_cache(maxsize=90000)
def _pair(pred, ref):
    """Fast validation surface: independent of FCD, descriptors or error categories."""
    pred, ref = canonical(pred), canonical(ref)
    if not pred:
        return 0, 0.
    return int(pred == ref), DataStructs.TanimotoSimilarity(_bits(pred), _bits(ref))


def quick(pred, refs):
    _check(pred, refs)
    exact, morgan = zip(*map(_pair, pred, refs))
    n = len(refs)
    hits = sum(exact)
    return dict(count=n, exact_count=hits, exact_match=hits/n, morgan_fts=math.fsum(morgan)/n)


def oracle(groups, refs):
    """Independent maxima, zero for an empty/unusable row, never oracle FCD."""
    _check(groups, refs)
    exact = 0
    morgan, maccs = [], []
    for row, gold in zip(groups, refs, strict=True):
        choices = set(map(canonical, row)) - {None}
        gold = canonical(gold)
        hit = gold in choices
        exact += hit
        for dest, fp in ((morgan, _bits), (maccs, _maccs)):
            if hit:
                dest.append(1.)
            else:
                dest.append(max((DataStructs.TanimotoSimilarity(fp(x), fp(gold)) for x in choices),
                                default=0.))
    n = len(refs)
    return dict(count=n, exact_count=exact, exact_match=exact/n,
                morgan_fts=math.fsum(morgan)/n, maccs_fts=math.fsum(maccs)/n)


def _distance(a, b):
    """Unit-cost Levenshtein, bit-parallel DP (same edits as nltk.edit_distance)."""
    if not a:
        return len(b)
    mask = {}
    for i, ch in enumerate(a):
        mask[ch] = mask.get(ch, 0) | (1 << i)
    score, last = len(a), 1 << (len(a)-1)
    plus, minus = ~0, 0
    for ch in b:
        x = mask.get(ch, 0) | minus
        d = (((x & plus) + plus) ^ plus) | x
        ph = minus | ~(d | plus)
        mh = plus & d
        score += bool(ph & last) - bool(mh & last)
        ph = (ph << 1) | 1
        plus, minus = (mh << 1) | ~(d | ph), ph & d
    return score


@lru_cache(maxsize=24000)
def _strings(pred, ref):
    def grams(text, n):
        return Counter(text[i:i+n] for i in range(len(text)+1-n))

    matched = [sum((grams(pred, n) & grams(ref, n)).values()) for n in range(1, 5)]
    return _distance(pred, ref), matched


def _corpus_strings(pred, refs):
    """M0 character BLEU, clipped per row, effective order, no smoothing."""
    distances, matched = zip(*map(_strings, pred, refs))
    lengths = list(map(len, pred))
    p, r = sum(lengths), sum(map(len, refs))
    bp = math.exp(min(0., 1-r/p)) if p else 0.
    precision = []
    for k, hits in enumerate(map(sum, zip(*matched))):
        total = sum(max(0, length-k) for length in lengths)
        if total:
            precision.append(hits/total)

    def bleu(n):
        part = precision[:n]
        if not part or not all(part):
            return 0.
        return bp * math.exp(math.fsum(map(math.log, part))/len(part))

    return dict(bleu2=bleu(2), bleu4=bleu(4), levenshtein=sum(distances)/len(refs),
                bleu_diagnostics=dict(pred_chars=p, ref_chars=r, length_ratio=p/r,
                                      brevity_penalty=bp, clipped_precision=precision))


@lru_cache(maxsize=24000)
def _features(smiles):
    mol = _mol(smiles)
    try:
        inchi = Chem.MolToInchi(mol)
    except (RuntimeError, ValueError):
        inchi = None
    return (inchi, Chem.RDKFingerprint(mol), MORGAN.GetSparseCountFingerprint(mol),
            CHIRAL.GetFingerprint(mol), CHIRAL.GetSparseCountFingerprint(mol))


@lru_cache(maxsize=24000)
def _identity(smiles):
    mol = Chem.Mol(_mol(smiles))
    Chem.RemoveStereochemistry(mol)  # retain isotope and formal charge
    connectivity = Chem.MolToSmiles(mol)
    formula = rdMolDescriptors.CalcMolFormula(mol, separateIsotopes=True)
    try:
        symbols = s(smiles)
    except ValueError:
        # A CIP resource limit is not an invalid molecule. Keep the row and
        # formula class, and report the coverage of count/stereo diagnostics.
        symbols = None
    return connectivity, formula, symbols


def _partition(pred, refs):
    partition = Counter(dict.fromkeys(CLASSES, 0))
    flags = Counter(dict.fromkeys(("C-2", "C-1", "C+1", "C+2", "other_heavy", "H",
                                   "charge", "fragments"), 0))
    subtypes = Counter(dict.fromkeys(("missing", "extra", "changed"), 0))
    counts = Counter()
    sites = dict(pred=Counter(), ref=Counter())
    pairs = failures = 0
    for p, r in zip(pred, refs, strict=True):
        if not p:
            partition["invalid"] += 1
            continue
        pc, pf, a = _identity(p)
        rc, rf, b = _identity(r)
        if p == r:
            partition["exact"] += 1
        elif pc == rc:
            partition["stereo_only"] += 1
            # With identical non-stereo graphs a one-way chiral match means
            # the query has less specified stereo. A conflict is a change.
            extra = _mol(p).HasSubstructMatch(_mol(r), useChirality=True)
            missing = _mol(r).HasSubstructMatch(_mol(p), useChirality=True)
            subtypes["changed" if extra == missing else "extra" if extra else "missing"] += 1
        elif pf == rf:
            partition["connectivity"] += 1
        else:
            partition["formula_mismatch"] += 1
        if a is None or b is None:
            failures += 1
            continue
        pairs += 1
        x, y = a["elements"], b["elements"]
        diff = {k: x.get(k, 0)-y.get(k, 0) for k in x.keys() | y.keys()}
        carbon = diff.get("C", 0)
        if pf != rf:
            if abs(carbon) in (1, 2):
                flags[f"C{carbon:+d}"] += 1
            flags["other_heavy"] += any(v for k, v in diff.items() if k not in ("H", "C"))
            flags["H"] += bool(diff.get("H"))
            for k in ("charge", "fragments"):
                flags[k] += a[k] != b[k]
        counts["elements_L1"] += sum(map(abs, diff.values()))
        counts["C"] += abs(carbon)
        for k in ("heavy", "chain", "charge", "fragments", "tetra", "R", "S", "U", "E", "Z", "EU"):
            counts[k] += abs(a[k]-b[k])
        for obj, totals in ((a, sites["pred"]), (b, sites["ref"])):
            for k in ("tetra", "R", "S", "U", "E", "Z", "EU"):
                totals[k] += obj[k]
    for t in sites.values():
        t["tetra_assigned"] = (t["R"]+t["S"])/t["tetra"] if t["tetra"] else None
        bonds = t["E"]+t["Z"]+t["EU"]
        t["double_assigned"] = (t["E"]+t["Z"])/bonds if bonds else None
    return dict(partition=dict(partition), formula_flags=dict(flags), stereo_subtypes=dict(subtypes),
                count_mae={k: v/pairs for k, v in counts.items()}, stereo_coverage=sites,
                descriptor_pairs=pairs, descriptor_failures=failures)


@lru_cache(maxsize=1)
def _engine():
    import torch
    from fcd_torch import FCD
    return FCD(device="cuda" if torch.cuda.is_available() else "cpu", n_jobs=1)


@lru_cache(maxsize=40)
def _distribution(smiles):
    # Reuse the same reference distribution across arms. The full ChEBI panel
    # also shares the generated distribution with its length-eligible subset.
    return _engine().precalc(list(smiles))


def _fcd(valid, refs, smoke):
    if smoke or min(len(valid), len(refs)) < 2:
        return dict(fcd=None, fcd_error="smoke test" if smoke else "fewer than two valid molecules")
    try:
        engine = _engine()
        if hasattr(engine, "precalc") and hasattr(engine, "metric"):
            value = engine.metric(_distribution(tuple(refs)), _distribution(tuple(valid)))
        else:
            value = engine(ref=refs, gen=valid)
        if not math.isfinite(value):
            raise ValueError("Nonfinite FCD")
        return dict(fcd=float(value))
    except Exception as exc:  # Optional backend: retain all outcomes plus a concrete failure.
        return dict(fcd=None, fcd_error=f"{type(exc).__name__}: {str(exc)[:250]}")


def generation(pred, refs, train, union, *, smoke=False):
    """Strict M5 metrics + separate compatibility panel. Train sets are canonical."""
    result = quick(pred, refs)
    p, r = list(map(canonical, pred)), list(map(canonical, refs))
    valid = [x for x in p if x]
    unique = set(valid)
    n, m = len(r), len(valid)
    totals = Counter()
    bins = {}
    for x, y in zip(p, r, strict=True):
        size = _mol(y).GetNumHeavyAtoms()
        bucket = "1-15" if size <= 15 else "16-30" if size <= 30 else "31+"
        series = bins.setdefault(bucket, dict(count=0, exact_count=0, morgan_fts=0.))
        series["count"] += 1
        series["exact_count"] += x == y
        series["morgan_fts"] += _pair(x, y)[1]
        if not x:
            continue
        a, b = _features(x), _features(y)
        totals["inchi_exact"] += bool(a[0] and a[0] == b[0])
        totals["inchi_missing"] += not a[0] or not b[0]
        totals["maccs_fts"] += DataStructs.TanimotoSimilarity(_maccs(x), _maccs(y))
        for k, lhs, rhs in zip(("rdk_fts", "sparse_morgan", "chiral_morgan", "chiral_sparse"),
                               a[1:], b[1:], strict=True):
            totals[k] += DataStructs.TanimotoSimilarity(lhs, rhs)
    for series in bins.values():
        series["morgan_fts"] /= series["count"]
    result.update(coverage=sum(map(bool, pred))/n, valid_count=m, validity=m/n,
                  uniqueness=len(unique)/max(m, 1), novelty=len(unique-train)/max(len(unique), 1),
                  novelty_union=len(unique-union)/max(len(unique), 1),
                  maccs_fts=totals["maccs_fts"]/n, rdk_fts=totals["rdk_fts"]/n,
                  inchi_exact_count=totals["inchi_exact"], inchi_exact=totals["inchi_exact"]/n,
                  inchi_missing=totals["inchi_missing"],
                  sparse_morgan=totals["sparse_morgan"]/m if m else None,
                  chiral_morgan=totals["chiral_morgan"]/n, chiral_sparse=totals["chiral_sparse"]/n,
                  heavy_bins=bins)
    result.update(_corpus_strings(pred, refs))
    result.update(_partition(p, r))
    result.update(_fcd(valid, r, smoke))
    return result


def _mcnemar(deltas):
    """Two-sided exact binomial test conditional on the number of discordant rows."""
    wins = int((deltas > 0).sum())
    losses = int((deltas < 0).sum())
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses)+1))
    return min(1., (2*tail)/(1 << n))


def compare(pred, base, refs, prompts):
    """Paired pred−base deltas. Resample caption clusters, retain all member rows."""
    from m6_splits import normalize_text

    for values in (pred, base, prompts):
        _check(values, refs)
    diffs = np.array(list(map(_pair, pred, refs))) - np.array(list(map(_pair, base, refs)))
    labels = {}
    index = np.array([labels.setdefault(normalize_text(text), len(labels)) for text in prompts])
    k = len(labels)
    size = np.bincount(index)
    exact, morgan = [np.bincount(index, weights=column) for column in diffs.T]
    rng = np.random.default_rng(SEED)
    draws = np.empty((BOOTSTRAPS, 2))
    for at in range(0, BOOTSTRAPS, 256):
        out = draws[at:at+256]
        sampled = rng.integers(k, size=(len(out), k))
        total = size[sampled].sum(1)
        out[:, 0] = exact[sampled].sum(1)/total
        out[:, 1] = morgan[sampled].sum(1)/total
    ci = np.quantile(draws, [.025, .975], axis=0)
    hit = diffs[:, 0]
    # Standard per-row McNemar treats repeated descriptions as independent;
    # also give a sensitivity check excluding every repeated caption cluster.
    return dict(rescues=int((hit > 0).sum()), regressions=int((hit < 0).sum()),
                exact_delta=float(hit.mean()), morgan_delta=float(diffs[:, 1].mean()),
                exact_ci=ci[:, 0].tolist(), morgan_ci=ci[:, 1].tolist(),
                mcnemar_p=_mcnemar(hit), mcnemar_singleton_p=_mcnemar(exact[size == 1]),
                singleton_count=int((size == 1).sum()), clusters=k, count=len(refs),
                paired_cluster_bootstraps=BOOTSTRAPS, seed=SEED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    refs = ["CCO", "C/C=C/C"]
    for pred in (refs, ["", "C/C=C\\C"]):
        print(json.dumps(generation(pred, refs, set(), set(), smoke=True), allow_nan=False))
