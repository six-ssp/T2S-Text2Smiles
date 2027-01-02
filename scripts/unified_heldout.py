"""Nullable reference reader for the locked evaluation.

The original validation implementation remains byte-for-byte sealed. Its
ChEBI input reader assumed that every reference had a SELFIES spelling.
Nothing below changes the prompt list, candidate bank, ranking or scoring.
"""
import os
from multiprocessing import get_context
from pathlib import Path

import torch

import unified_eval as evaluation
from unified_train import chebi, run_name, sha, vae


def reference_rows(rows, tok):
    short = evaluation.eligible(rows, tok, 256)
    for row in rows:
        spelling = row.get("selfies")
        ok = bool(spelling) and len(tok.tokenize(spelling))+2 <= 384
        row.update(text=row["description"], eligible=ok,
                   ids=tok.encode(spelling, max_len=384) if ok else [])
    return rows, dict(test_len256=short, test_rdkit=list(range(len(rows))))


class HeldoutStudy(evaluation.Study):
    def test_inputs(self, key):
        self.checked(key)
        if self.pcdes:
            return super().test_inputs(key)
        evaluation.test_keys(self.root, False)
        rows = list(vae.read_rows(self.root/"data/chebi20/test_rdkit.jsonl"))
        rows, panels = reference_rows(rows, self.data.tok)
        missing = [i for i,r in enumerate(rows) if not r.get("selfies")]
        if (len(rows) != 3300 or len(panels["test_len256"]) != 3273 or len(missing) != 1
                or not {r["inchikey"] for r in rows} <= self.data.deny
                or not all(r["smiles"] and r["text"] for r in rows)):
            raise ValueError("Wrong ChEBI membership or reference availability")
        record = dict(weights_sha256=key, reader_sha256=sha(Path(__file__)),
                      original_evaluator_sha256=sha(Path(evaluation.__file__)),
                      missing_selfies=missing, generation_rows=len(rows),
                      rule="Keep all prompts and SMILES; no embedding for unavailable references.",
                      indices={k:evaluation.digest_json(v) for k,v in panels.items()})
        path = self.folder/"input_audit.json"
        if not path.with_suffix(".sha256").exists():
            evaluation.sealed(path, record)
        if evaluation.sealed(path)[0] != record:
            raise ValueError("Changed held-out input contract")
        return rows, panels


def main(args):
    if not args.locked:
        raise ValueError("A validation digest is required")
    torch.set_num_threads(2)
    root = Path(os.environ["WORK_ROOT"])
    with chebi.exclusive(root, run_name(args.benchmark)), get_context("forkserver").Pool(args.workers) as pool:
        return HeldoutStudy(root, args.benchmark, pool).heldout(args.locked)
