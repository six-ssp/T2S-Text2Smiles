"""Post-selection M6 reporting. Consume fixed predictions; never rank or decode."""
from __future__ import annotations

import argparse
import json
from numbers import Integral
import re

import numpy as np
import torch

from m6_metrics import _identity, canonical, compare, generation, oracle, quick
from m6_splits import normalize_text
from m6_verifier_data import stereo_cue
from t2s.models.verifier import MAX_PROMPT


# A lexical diagnostic, not a parser: e.g. C16, C16H32O2, 16-carbon.
_CARBON_CUE = re.compile(r"(?<!\w)(?:C\d+(?=[A-Z]|\b)|\d+[-\s]+(?i:carbons?)\b)")


def _usable(predictions, groups, scorable, rows):
    """Reject shape drift before joining even one prediction to a reference."""
    n = len(rows)
    if not n or len(groups) != n or not predictions or any(len(p) != n for p in predictions.values()):
        raise ValueError("Mismatched or empty prediction, bank and reference rows")
    if (scorable.dtype != torch.bool or scorable.ndim != 2 or scorable.size(0) != n
            or any(len(row) != scorable.size(1) for row in groups)):
        raise ValueError("Expected a Boolean mask aligned with every bank slot")
    return [[sm for sm, ok in zip(group, mask, strict=True) if ok]
            for group, mask in zip(groups, scorable.tolist(), strict=True)]


def _prompts(rows, pred, refs):
    prompts = [r["description"] for r in rows]
    lengths = [r["wordpieces"] for r in rows]
    if any(not isinstance(v, Integral) or v < 0 for v in lengths):
        raise ValueError("Expected nonnegative content WordPiece lengths")
    lengths = list(map(int, lengths))
    truncated = [v > MAX_PROMPT for v in lengths]
    strata = {}
    for label, flags in (
        ("truncated", truncated),
        ("stereo_cue", [stereo_cue(p) for p in prompts]),
        ("carbon_cue", [bool(_CARBON_CUE.search(p)) for p in prompts]),
    ):
        for state in (True, False):
            key = label if state else ("untruncated" if label == "truncated" else "no_" + label)
            ids = [i for i, value in enumerate(flags) if value == state]
            gold = [refs[i] for i in ids]
            by_arm = {k: quick([p[i] for i in ids], gold) for k, p in pred.items()} if ids else {}
            strata[key] = dict(count=len(ids), generation=by_arm)

    return dict(count=len(rows), content_limit=MAX_PROMPT, truncated=sum(truncated),
                truncation_rate=sum(truncated)/len(rows), mean_wordpieces=sum(lengths)/len(rows),
                median_wordpieces=float(np.median(lengths)), p95_wordpieces=float(np.percentile(lengths, 95)),
                max_wordpieces=max(lengths), discarded_wordpieces=sum(max(0, v-MAX_PROMPT) for v in lengths),
                duplicate_texts=len(rows)-len(set(prompts)),
                normalized_duplicates=len(rows)-len(set(map(normalize_text, prompts))),
                cue_scope="full descriptions before truncation; overlapping lexical strata", strata=strata)


def panel(predictions, groups, scorable, rows, train, union, *, missing=(), smoke=False):
    """One corpus and denominator. Missing rows contribute blank predictions to all arms."""
    usable = _usable(predictions, groups, scorable, rows)
    required = {"raw", "control", "smiles_only", "neuro_symbolic"}
    if not required.issubset(predictions) or {"oracle", "scorable_oracle"} & predictions.keys():
        raise ValueError("Expected all reranking arms and no reference-aware predictions")
    full = [*rows, *missing]
    refs = [r["smiles"] for r in full]
    prompts = [r["description"] for r in full]
    pred = {arm: list(values) + [""] * len(missing) for arm, values in predictions.items()}
    diagnostics = _prompts(full, pred, refs)
    scores = {arm: dict(generation(p, refs, train, union, smoke=smoke), excluded=len(missing))
              for arm, p in pred.items()}
    blanks = [[] for _ in missing]
    scores["oracle"] = oracle([*groups, *blanks], refs)
    scores["scorable_oracle"] = oracle([*usable, *blanks], refs)

    # Both inferential contrasts are neuro-symbolic minus the named baseline.
    paired = {"vs_" + arm: compare(pred["neuro_symbolic"], pred[arm], refs, prompts)
              for arm in ("control", "smiles_only")}
    raw = [canonical(p) == canonical(r) for p, r in zip(pred["raw"], refs, strict=True)]
    vs_raw = {}
    for arm, values in pred.items():
        if arm != "raw":
            hits = [canonical(p) == canonical(r) for p, r in zip(values, refs, strict=True)]
            vs_raw[arm] = dict(rescues=sum(b and not a for a, b in zip(raw, hits, strict=True)),
                               regressions=sum(a and not b for a, b in zip(raw, hits, strict=True)))
    return dict(count=len(full), excluded=len(missing), generation=scores, paired=paired,
                vs_raw=vs_raw, prompt_diagnostics=diagnostics)


def probes(predictions, groups, scorable, rows):
    """Keep probe order and canonical bank availability, including unusable exact graphs."""
    usable = _usable(predictions, groups, scorable, rows)
    results = []
    for i, row in enumerate(rows):
        ref = canonical(row["smiles"])
        if not ref:
            raise ValueError("Invalid probe reference")
        graph, formula, _ = _identity(ref)
        specified = any(ch in ref for ch in ("@", "/", "\\"))

        def detail(value):
            smiles = canonical(value) or ""
            actual, composition, symbols = _identity(smiles) if smiles else (None, None, None)
            exact = smiles == ref
            return dict(smiles=smiles, valid=bool(smiles), exact_match=exact,
                        formula=composition, formula_match=composition == formula,
                        connectivity_match=actual == graph,
                        stereochemistry_match=exact if specified else None,
                        morgan_fts=quick([smiles], [ref])["morgan_fts"],
                        descriptor_available=symbols is not None,
                        **{k: symbols[k] if symbols else None for k in
                           ("chain", "elements", "tetra", "R", "S", "U", "E", "Z", "EU", "sites", "bonds")})

        results.append(dict(name=row["name"], prompt=row["description"], reference=detail(ref),
                            reference_in_bank=ref in map(canonical, groups[i]),
                            reference_scorable=ref in map(canonical, usable[i]),
                            **{arm: detail(values[i]) for arm, values in predictions.items()}))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    rows = [dict(name="alcohol", description="a two-carbon alcohol", smiles="CCO", wordpieces=5),
            dict(name="alkene", description="trans alkene", smiles="C/C=C/C", wordpieces=2)]
    groups = [["COC", "CCO"], ["C/C=C/C", "CC=CC"]]
    mask = torch.tensor([[True, True], [False, True]])
    pred = dict(raw=["COC", "C/C=C/C"], greedy=["COC", "CC=CC"], control=["CCO", "CC=CC"],
                smiles_only=["COC", "CC=CC"], neuro_symbolic=["CCO", "CC=CC"])
    for missing in ([], [dict(smiles="CO", description="methanol", wordpieces=1)]):
        out = panel(pred, groups, mask, rows, set(), set(), missing=missing, smoke=True)
        assert out["generation"]["oracle"]["exact_count"] == 2
        assert out["generation"]["scorable_oracle"]["exact_count"] == 1
        assert probes(pred, groups, mask, rows)[0]["neuro_symbolic"]["exact_match"]
        print(json.dumps(out["generation"]["oracle"], allow_nan=False))
