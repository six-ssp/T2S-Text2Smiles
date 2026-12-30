"""Reference-free inference for M7-2's matched SMILES and composition/stereo verifiers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import torch

from m6_fusion import ARMS as V1_ARMS, verify as _verify
from m7_fusion import ARMS, MASKS, SMILES, SYMBOLS
from stage3 import emit
from train_verifier_v2 import RUN, check_matched, config, provenance, train, vae
from t2s.models.verifier import BIOMEDBERT, TinyTokenizer, encode_prompt, load_tokenizer, load_verifier
from t2s.utils.config import enable_tf32
from t2s.utils.symbolic import V2, V2_SCHEMA_HASH, encode_smiles_ascii, encode_symbolic_tokens, s


def load_models(root, device, smoke=False):
    """Require fixed last-epoch exports and the same groups, order and initial weights."""
    source = dict(synthetic=True, schema_sha256=V2_SCHEMA_HASH) if smoke else provenance(root)
    training = {arm: json.loads((root / "runs" / RUN / arm / "metrics.json").read_bytes())
                for arm in ARMS}
    check_matched(training)
    tokenizer = TinyTokenizer() if smoke else load_tokenizer(BIOMEDBERT)
    enable_tf32(device)
    models = {}
    for arm, report in training.items():
        c = config(arm, smoke)
        path = root / "checkpoints" / RUN / arm / "best.pt"
        if (not report["training_complete"] or report["config"] != c
                or report["best_epoch"] != c["epochs"] or report["epoch"] != c["epochs"]
                or report["global_step"] != (2 if smoke else 2304)
                or [r["epoch"] for r in report["history"]] != list(range(1, c["epochs"]+1))
                or any(report["source"][key] != value for key, value in source.items())
                or report["best_sha256"] != vae.digest(path)):
            raise ValueError("Incomplete, changed or stale verifier export: " + arm)
        models[arm] = load_verifier(path, device, arm=arm, expected_config=c,
                                    expected_source=report["source"])
    return tokenizer, models, training


def describe(smiles):
    try:
        obj = s(smiles, symbolic_schema=V2)
        return encode_smiles_ascii(smiles), encode_symbolic_tokens(obj), obj
    except (ValueError, RuntimeError, OverflowError, KeyError, IndexError, RecursionError):
        return None


def describe_bank(bank, workers=None):
    candidates = list(dict.fromkeys(sm for row, mask in zip(bank["groups"], bank["scorable"].tolist(),
                                                             strict=True)
                                    for sm, ok in zip(row, mask, strict=True) if ok))
    values = workers.map(describe, candidates, 32) if workers else map(describe, candidates)
    return dict(zip(candidates, values, strict=True))


def verify(bank, prompts, chem, model, tokenizer, arm, *, hidden=()):
    """Deduplicate computation only. Preserve the M6 per-prompt score/abstention contract."""
    if arm not in ARMS or model.symbolic_schema != V2 or (hidden and arm != SYMBOLS):
        raise ValueError("Wrong verifier v2 model, arm or mask")
    # M6's kernel only uses arm names to pick sequence layout. Masks are
    # re-encoded from tag-free v2 descriptors, never from M6 SMARTS readouts.
    layout = V1_ARMS[ARMS.index(arm)]
    return _verify(bank, prompts, chem, model, tokenizer, layout, hidden=hidden)


def score(bank, descriptions, models, tokenizer, workers=None):
    if set(models) != set(ARMS) or len(descriptions) != len(bank["groups"]):
        raise ValueError("Expected both verifier arms and one description per list")
    prompts = [encode_prompt(tokenizer, text) for text in descriptions]
    start = time.monotonic()
    chem = describe_bank(bank, workers)
    telemetry = dict(descriptor_seconds=time.monotonic()-start, distinct=len(chem),
                     unsupported_stereo=sum(len(x[2]["unsupported_stereo"]) for x in chem.values() if x))
    signals = {}
    for arm in ARMS:
        signals[arm], telemetry[arm] = verify(bank, prompts, chem, models[arm], tokenizer, arm)
    emit(run=RUN, verification=telemetry)
    return signals, telemetry, prompts, chem


def smoke(root):
    for arm in ARMS:
        train(root, arm, smoke=True)
    tok, models, _ = load_models(root, "cpu", smoke=True)
    bank = dict(groups=[["CCO", "CCN", "CCO"], ["CCC", "C/C=C/C", ""]],
                scorable=torch.tensor([[True, True, True], [True, True, False]]))
    signals, timing, prompts, chem = score(bank, ["an alcohol", "alkene"], models, tok)
    for arm in ARMS:
        assert timing[arm]["reused_draws"] == 1 and signals[arm][1, 2] == 0
    for mask in MASKS.values():
        v, info = verify(bank, prompts, chem, models[SYMBOLS], tok, SYMBOLS, hidden=mask)
        assert not info["abstained"] and v.isfinite().all()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", action="store_true", required=True)
    p.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
        smoke(Path(tmp))
