"""M9 sealed data interface. No implicit fallback to the less restrictive M7 split."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

CORPUS = Path("data/m9_corpus")
RUN = Path("runs/stage9_corpus")
VOCAB = "vocab_selfies_m9.json"
SPLITS = ("paired", "unlabeled", "val_len256", "val_len384", "test_len256", "test_len384",
          "test_rdkit", "retention_m7", "retention_m9", "pcdes_570", "pcdes_583")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def space(root, reserve=0):
    if root.resolve() != Path("/root/autodl-tmp/t2s_work") or root != root.resolve():
        raise OSError("M9 production requires the A800 workspace")
    if shutil.disk_usage(root).free < (12 + reserve) * 2**30:
        raise OSError(f"Need {12 + reserve} GiB free, including disk reserve")


def read_rows(root, split):
    if split not in SPLITS:
        raise ValueError(split)
    with gzip.open(root / CORPUS / (split + ".jsonl.gz"), "rb") as f:
        for line in f:
            yield json.loads(line)


def verify(root):
    run = root / RUN
    path = run / "manifest.json"
    if sha(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("M9 corpus manifest changed")
    meta = json.loads(path.read_bytes())
    if (not meta["complete"] or meta["overlap"] != {
            name: dict(inchikeys=0, connectivity=0, cids=0) for name in ("paired", "unlabeled")}
            or meta["deny_sha256"] != sha(run / "deny_keys.json")
            or meta["deny_sha256"] != (run / "deny_keys.sha256").read_text().strip()):
        raise ValueError("M9 incomplete corpus or invalid identity audit")
    for name in [VOCAB, *(s + ".jsonl.gz" for s in SPLITS)]:
        if sha(root / CORPUS / name) != meta["sha256"][name]:
            raise ValueError("M9 file changed: " + name)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    assert len(set(SPLITS)) == 11
