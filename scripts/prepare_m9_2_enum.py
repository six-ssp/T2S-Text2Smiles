"""Deep-only identity audit and 12-view pool. Never score or tokenize held-out prompts."""
import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path

from rdkit import Chem, RDLogger

from m9_data import CORPUS, RUN, VOCAB, read_rows, sha, space, verify, write_json
from prepare_m8_2_enum import init_worker, pack, params, unpack, worker
from prepare_views import MoleculeTokenizer, read_rows as jsonl

CACHE = Path("cache/m9_2_enum")
CORPUS_SHA = "4b23cbb51b2edb0746357dd5e6c6fd5885bc8b84d4a1fec03c2b4719a8b12711"
TRAIN = "data/chebi20/train_no_leak.jsonl"
PANELS = dict(val=3301, test_rdkit=3300, pcdes_583=583, pcdes_570=570,
              retention_m7=256, retention_m9=512)


def source(root):
    from m6_splits import LOCK
    if sha(root/RUN/"manifest.json") != CORPUS_SHA or sha(root/TRAIN) != LOCK[TRAIN]:
        raise ValueError("M9-1 or M0 input changed")
    return dict(corpus=CORPUS_SHA, train=LOCK[TRAIN], vocab=sha(root/CORPUS/VOCAB),
                script=sha(Path(__file__)), **dict(params(), k=12))


def audit(train, panels):
    def keys(rows):
        found = set()
        for r in rows:
            key = Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"]))
            if not key or key != r["inchikey"]:
                raise ValueError("InChIKey drift")
            found.add(key)
        return found
    all_keys = keys(train)
    blocked = {name: keys(rows) for name, rows in panels.items()}
    counts = {name: len(all_keys & other) for name, other in blocked.items()}
    if any(counts.values()):
        raise ValueError(f"M0 train full-key overlap: {counts}")
    return counts, sorted(set.union(*blocked.values()))


def eligible(rows, tok):
    out, rejected = [], Counter()
    for i, r in enumerate(rows):
        if not r.get("selfies") or len(tok.tokenize(r["selfies"])) + 2 > 384:
            rejected["length_or_missing"] += 1
            continue
        ids = tok.encode(r["selfies"], max_len=384)
        if tok.unk_id in ids or tok.decode(ids) != r["selfies"]:
            rejected["oov"] += 1
            continue
        out.append(dict(r, ids=ids, source_idx=i, text=r["description"], source="chebi"))
    return out, dict(rejected)


def load(root, tok):
    base = root/CACHE
    path = base/"manifest.json"
    info = json.loads(path.read_bytes())
    if (sha(path) != path.with_suffix(".sha256").read_text().strip() or info["source"] != source(root)
            or info["overlap"] != dict.fromkeys(PANELS, 0) or info["panels"] != PANELS
            or sha(base/"blocked.json") != info["blocked_sha256"]):
        raise ValueError("Deep seal changed")
    rows, rejected = eligible(jsonl(root/TRAIN), tok)
    if rejected != info["rejected"] or [r["source_idx"] for r in rows] != info["indices"]:
        raise ValueError("Deep membership changed")
    unpack(base/"views.npz", rows, info["pool"])
    return rows, info


def prepare(root, workers):
    from m6_splits import LOCK
    space(root, 1)
    meta = verify(root)
    origin = source(root)
    if (meta["paired_count"], meta["natural_count"], meta["iupac_count"],
            meta["paired_by_origin"]["chebi20"]) != (1075000, 595000, 480000, 20457):
        raise ValueError("Unexpected Broad composition")
    base = root/CACHE
    base.mkdir(parents=True, exist_ok=True)
    path = base/"manifest.json"
    tok = MoleculeTokenizer.load(root/CORPUS/VOCAB)
    if not path.with_suffix(".sha256").exists():
        val = "data/chebi20/val.jsonl"
        if sha(root/val) != LOCK[val]:
            raise ValueError("Changed M0 validation")
        raw = list(jsonl(root/TRAIN))
        panels = {k: list(jsonl(root/val) if k == "val" else read_rows(root, k)) for k in PANELS}
        if len(raw) != 26252 or {k: len(v) for k, v in panels.items()} != PANELS:
            raise ValueError("Missing protected identities")
        overlap, blocked = audit(raw, panels)
        write_json(base/"blocked.json", blocked)
        rows, rejected = eligible(raw, tok)
        print(dict(before=len(raw), deep=len(rows), rejected=rejected, overlap=overlap), flush=True)
        tmp = base/"views.tmp"
        with mp.get_context("fork").Pool(workers, init_worker, (tok,)) as pool:
            result = pool.imap(worker, ((r["smiles"], 12) for r in rows), chunksize=32)
            stats = pack(tmp, rows, result, 12)
        tmp.replace(base/"views.npz")
        write_json(path, dict(source=origin, panels=PANELS, before=len(raw), deep=len(rows),
                   broad_chebi=20457, overlap=overlap, rejected=rejected, pool=stats,
                   blocked_sha256=sha(base/"blocked.json"), indices=[r["source_idx"] for r in rows]))
        path.with_suffix(".sha256").write_text(sha(path)+"\n")
    _, report = load(root, tok)
    print(json.dumps({k: v for k, v in report.items() if k != "indices"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    if args.smoke_test:
        tok = MoleculeTokenizer().fit(["[C][O]"])
        init_worker(tok)
        assert worker(("CCO", 12)) == worker(("CCO", 12))
    else:
        from train_m8_2 import exclusive
        root = Path(os.environ["WORK_ROOT"])
        with exclusive(root, "stage9_2_enum"):
            prepare(root, args.workers)
