"""M7-2 matched BiomedBERT arms, trained only on sealed Deep-stage OOF groups and train pairs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import torch

from m7_backbone import snapshot
from m7_groups import CORPUS_SHA, REQUESTED as COUNTS
from train_verifier import joint_length, train_fixed, vae
from t2s.models.verifier import ARMS_V2 as ARMS, BIOMEDBERT, TinyTokenizer, encode_prompt
from t2s.utils.symbolic import (V2, V2_SCHEMA_HASH, V2_TOKEN_NAMES, encode_smiles_ascii,
                                encode_symbolic_tokens, s)

RUN = "stage7_verifier_v2"
GROUPS = "data/m7/verifier_groups.jsonl"


def config(arm, smoke=False):
    c = vae.load_config(vae.ROOT / "configs/verifier_v2.yaml")["verifier"]
    if arm not in ARMS or c["symbolic_schema"] != V2 or c["text_model_name"] != BIOMEDBERT:
        raise ValueError("Expected a matched BiomedBERT v2 verifier")
    c["arm"] = arm
    if smoke:
        tiny = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")["chem_vae"]
        c.update(batch_size=2, epochs=1, freeze_layers=1, precision="fp32",
                 tiny=dict(width=tiny["d_model"], heads=tiny["n_heads"], layers=tiny["n_enc_layers"]))
    return c


def provenance(root):
    """Bind all three inputs: fresh text pretraining, Deep-stage OOF bank and group builder output."""
    path = root / GROUPS
    manifest = path.with_suffix(".json")
    audit = json.loads(manifest.read_bytes())
    bank = root / "runs" / RUN
    seal = json.loads((bank / "deep_oof_seal.json").read_bytes())
    backbone = snapshot(root, BIOMEDBERT)
    n = sum(COUNTS.values())
    if (audit["counts"] != COUNTS or audit["groups"] != n or audit["pairs"] != n*8
            or audit["distinct_prompts"] != n or audit["distinct_prompt_ids"] != n
            or audit["schema_sha256"] != V2_SCHEMA_HASH or audit["symbolic_schema"] != V2
            or audit["corpus_sha256"] != CORPUS_SHA or audit["backbone"] != backbone
            or audit["builder_sha256"] != vae.digest(vae.ROOT / "scripts/m7_groups.py")
            or not {"deny", "retention", "edit_vs_all_positives"} <= audit["overlap"].keys()
            or any(audit["overlap"].values()) or audit["sha256"] != vae.digest(path)
            or audit["bank_sha256"] != seal["bank_sha256"]
            or audit["bank_sha256"] != vae.digest(bank / "deep_oof_beams.pt")):
        raise ValueError("Changed Deep-stage OOF bank, group overlap, schema or provenance")
    source = {k: audit[k] for k in ("counts", "groups", "pairs", "overlap", "schema_sha256",
                                    "bank_sha256", "sha256")}
    return dict(source, audit_sha256=vae.digest(manifest), backbone=backbone)


def _synthetic():
    molecules = ("CCO", "CC", "CCC", "CCN", "C/C=C/C", "C[C@@H](F)Cl", "COC", "CC=O")
    chars = list(map(encode_smiles_ascii, molecules))
    symbols = [encode_symbolic_tokens(s(sm, symbolic_schema=V2)) for sm in molecules]
    tok = TinyTokenizer()
    return [dict(source=list(COUNTS)[i % 3], positive=i,
                 prompt_ids=encode_prompt(tok, "synthetic group " + str(i)),
                 smiles_ids=chars, symbol_ids=symbols) for i in range(8)]


def groups(root, smoke=False):
    """Only token IDs and per-list labels enter training. Source is for logging only."""
    if smoke:
        return _synthetic(), dict(synthetic=True, schema_sha256=V2_SCHEMA_HASH)
    source = provenance(root)
    rows = []
    for item in vae.read_rows(root / GROUPS):
        row = {k: item[k] for k in ("source", "positive", "prompt_ids", "smiles_ids", "symbol_ids")}
        chars, symbols = row["smiles_ids"], row["symbol_ids"]
        if (not 0 <= row["positive"] < 8 or not 0 < len(row["prompt_ids"]) <= 222
                or len(chars) != 8 or len(set(map(tuple, chars))) != 8 or not all(chars)
                or len(symbols) != 8 or joint_length(row) > 512
                or any(not ids or ids[0] != 1 or ids[-1] != 2
                       or not 0 < min(ids) <= max(ids) < len(V2_TOKEN_NAMES) for ids in symbols)):
            raise ValueError("Invalid v2 group: incomplete, duplicate, wrong schema or overflow")
        rows.append(row)
    if Counter(r["source"] for r in rows) != COUNTS:
        raise ValueError("Unexpected Deep-stage OOF / ChEBI / external counts")
    return rows, source


def train(root, arm, resume=None, auto=False, smoke=False):
    return train_fixed(root, RUN, config(arm, smoke), groups, resume, auto, smoke)


def check_matched(training):
    a, b = (training[k] for k in ARMS)
    if (a["source"] != b["source"] or
            [r["order_sha256"] for r in a["history"]] != [r["order_sha256"] for r in b["history"]]):
        raise ValueError("Mismatched v2 arms: initial weights, sources or presentation order")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--arm", choices=ARMS, help="default: both arms in sequence")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.arm:
        parser.error("--resume requires --arm; --auto-resume supports both")
    torch.set_num_threads(2)
    arms = (args.arm,) if args.arm else ARMS
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            results = {arm: train(Path(tmp), arm, smoke=True) for arm in arms}
            assert all(r["global_step"] == 2 for r in results.values())
            if not args.arm:
                check_matched(results)
        return
    import fcntl
    os.environ["HF_HUB_OFFLINE"] = "1"
    root = Path(os.environ["WORK_ROOT"])
    folder = root / "runs" / RUN
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "train.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = {arm: train(root, arm, args.resume, args.auto_resume) for arm in arms}
        if not args.arm:
            check_matched(results)


if __name__ == "__main__":
    main()
