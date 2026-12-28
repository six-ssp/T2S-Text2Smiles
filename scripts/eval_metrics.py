"""Evaluate line-aligned JSONL SMILES. Optional novelty requires --train-jsonl."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t2s.utils.chemistry import evaluate_smiles_predictions


def read_rows(path, prediction=False):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        value = row.get("pred_smiles", row.get("smiles")) if prediction else row.get("smiles")
        if not isinstance(value, str):
            raise ValueError(f"{path}:{line_no}: expected a SMILES string (use '' for failed predictions)")
        rows.append((row.get("cid"), value.strip()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "ref", "train"):
        parser.add_argument(f"--{name}-jsonl", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-fcd", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        metrics = evaluate_smiles_predictions(["OCC", ""], ["CCO", "N"], ["C"], compute_fcd=False)
        assert metrics["exact_match"] == 0.5
    else:
        if not (args.pred_jsonl and args.ref_jsonl and args.out_json):
            parser.error("--pred-jsonl, --ref-jsonl and --out-json are required")
        preds = read_rows(args.pred_jsonl, prediction=True)
        refs = read_rows(args.ref_jsonl)
        for i, ((a, _), (b, _)) in enumerate(zip(preds, refs), 1):
            if a is not None and b is not None and str(a) != str(b):
                parser.error(f"CID mismatch at row {i}")
        train = [s for _, s in read_rows(args.train_jsonl)] if args.train_jsonl else None
        metrics = evaluate_smiles_predictions(
            [s for _, s in preds], [s for _, s in refs], train, compute_fcd=not args.no_fcd
        )
    report = json.dumps(metrics, indent=2, allow_nan=False)
    if args.out_json:
        args.out_json.parent.mkdir(exist_ok=True, parents=True)
        args.out_json.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
