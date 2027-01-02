"""PCDes: identity firewall before fitting; never materialize test prompts before lock."""
import argparse
from collections import Counter
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import random

from rdkit import RDLogger
from eval_pcdes_zeroshot import SMILES, TEXT, SOURCE_SHA256
from m6_splits import LOCK
from m9_data import CORPUS, RUN, VOCAB, read_rows, sha, space, verify, write_json
from prepare_m8_2_enum import init_worker, pack, params, unpack, worker
from prepare_m9_corpus import identity, pcdes_block
from prepare_m9_2_enum import CORPUS_SHA
from train_m9_2 import PINS, exclusive
from t2s.data.tokenizer import MoleculeTokenizer
from t2s.utils.chemistry import canonicalize_smiles, smiles_to_selfies, selfies_to_canonical_smiles

CACHE = Path("cache/m9_3_pcdes_enum")
BROAD = "checkpoints/stage9_2_dualspace_large/broad_best.pt"
BROAD_SHA = "870f19a680f844ca94532170c32dda200d094f10dd11a445d2e7cb4a6f5ffb7c"
PARENTS = {**PINS, BROAD: BROAD_SHA}
PC = Path("data/pcdes")
SPLITS = dict(train=range(10500), val=range(10500, 12000), test=range(12000, 15000))
TRAIN = "pcdes_train_no_leak"
FILES = [TRAIN, "val", "replay"]
WILD = [13119, 13717]


def read(path):
    return json.loads(path.read_bytes())


def source(root):
    if (sha(root/RUN/"manifest.json") != CORPUS_SHA or
            sha(root/PC/"manifest.json") != LOCK["data/pcdes/manifest.json"]):
        raise ValueError("M9 / KV-PLM manifest drift")
    for name, pin in PARENTS.items():
        if sha(root/name) != pin:
            raise ValueError("Wrong initialization: "+name)
    return dict(parents=PARENTS, corpus=CORPUS_SHA, raw=SOURCE_SHA256, script=sha(Path(__file__)),
                **dict(params(), k=12))


def lines(root, name, stop):
    path = root/PC/name
    if sha(path) != SOURCE_SHA256[name]:
        raise ValueError("PCDes source digest changed")
    with path.open(encoding="utf-8-sig") as f:
        rows = f.readlines() if stop == 15000 else [next(f) for _ in range(stop)]
    if len(rows) < stop:
        raise ValueError("Short official split")
    return [s.strip() for s in rows[:stop]]


def convert(i, smi, text, tok):
    r = dict(index=i, text=text, smiles=None, inchikey=None, eligible=False, reason="invalid")
    if "*" in smi or not (canon := canonicalize_smiles(smi)):
        return r
    _, key = identity(canon)
    r.update(smiles=canon, inchikey=key)
    s = smiles_to_selfies(canon)
    if not s:
        return dict(r, reason="selfies")
    ids = tok.encode(s, max_len=384)
    r.update(selfies=s, ids=ids)
    if len(tok.tokenize(s))+2 > 384:
        return dict(r, reason="length")
    if tok.unk_id in ids or tok.decode(ids) != s:
        return dict(r, reason="oov")
    return dict(r, eligible=True, reason=None)


def filter_train(rows, denied):
    selected, rejected = [], Counter()
    for r in rows:
        why = r["reason"]
        if not why and not r["text"].strip():
            why = "empty"
        if not why and r["inchikey"] in denied:
            why = "held"
        if not why and selfies_to_canonical_smiles(r["selfies"]) != r["smiles"]:
            why = "roundtrip"
        if why:
            rejected[why] += 1
        else:
            selected.append(r)
    if {r["inchikey"] for r in selected} & denied:
        raise ValueError("Protected PCDes identity")
    return selected, dict(rejected)


def audit(root, block):
    meta = verify(root)
    firewall = read(root/RUN/"deny_keys.json")
    deny, blocks, cids = (set(firewall[k]) for k in ("inchikeys", "connectivity", "cids"))
    keys = {r["inchikey"] for r in block if "inchikey" in r}
    if (firewall["counts"]["pcdes"] != 3000 or firewall["pcdes_undefined_indices"] != WILD
            or [r["index"] for r in block if "raw" in r] != WILD or not keys <= deny
            or not {k[:14] for k in keys} <= blocks):
        raise ValueError("Incomplete upstream exclusion")
    for run, pin in zip(("stage9_vae_xl", "stage9_align_v5"), list(PINS.values())[::2]):
        report = read(root/"runs"/run/"metrics.json")
        src = report.get("provenance", report.get("source"))
        if report["best_sha256"] != pin or src["corpus_sha256"] != CORPUS_SHA:
            raise ValueError("Upstream lineage mismatch")
    broad = read(root/"runs/stage9_2_dualspace_large/metrics.json")
    leader = broad["leaders"]["broad"]
    if (leader["sha256"] != BROAD_SHA or not leader["guard_pass"] or leader["epoch"] != 4
            or broad["source"]["pins"] != PINS):
        raise ValueError("Wrong Broad selection")
    # Re-scan the actual fitting shards, not just the published counters.
    checked = {}
    for split in ("paired", "unlabeled"):
        n = 0
        for r in read_rows(root, split):
            k, cid = r["inchikey"], str(r.get("cid", ""))
            if k in deny or k[:14] in blocks or (cid.isdigit() and str(int(cid)) in cids):
                raise ValueError("Upstream leakage: "+split)
            n += 1
        checked[split] = n
    if checked["paired"] != 1075000 or not checked["unlabeled"]:
        raise ValueError("Incomplete fit data")
    return deny, keys, dict(checked=checked, overlap=meta["overlap"], deny_sha256=meta["deny_sha256"],
                            pcdes_cids_available=False, defined_rows=2998, undefined=WILD)


def sample_replay(root, deny, tok):
    pool = [r for r in read_rows(root, "paired") if r["source"] == "pubchem"
            and r["inchikey"] not in deny]
    subset = random.Random(42).sample(pool, 85000)
    want = {r["inchikey"] for r in subset}
    alt = {}
    with gzip.open(root/"latent_cache/stage9_vae_xl/views.jsonl.gz", "rb") as f:
        for line in f:
            k, ids = json.loads(line)
            if k in want:
                alt[k] = ids
    for r in subset:
        view = alt.get(r["inchikey"])
        ids = tok.encode(r["selfies"], max_len=384)
        if len(ids) != r["length"] or tok.unk_id in ids:
            raise ValueError("Ineligible replay")
        r.update(ids=ids, aug=[view] if view and view != ids else [])
    return subset


def load(root, include_replay=True):
    base = root/CACHE
    path = base/"manifest.json"
    info = read(path)
    if (sha(path) != path.with_suffix(".sha256").read_text().strip()
            or info["source"] != source(root) or any(info["overlap"].values())):
        raise ValueError("PCDes seal drift")
    for name, digest in info["sha256"].items():
        if sha(base/name) != digest:
            raise ValueError("Changed file: "+name)
    deny = set(read(base/"blocked.json"))
    data = []
    for name in FILES:
        with gzip.open(base/(name+".jsonl.gz"), "rb") as f:
            rows = [] if name == "replay" and not include_replay else [json.loads(line) for line in f]
        if name != "val" and any(r["inchikey"] in deny for r in rows):
            raise ValueError("Leaking PCDes rows")
        for r in rows:
            r.update(description=r["text"], source=r.get("source", "pcdes"))
        data.append(rows)
    unpack(base/"views.npz", data[0], info["pool"])
    return (*data, deny, info)


def prepare(root, workers):
    base = root/CACHE
    path = base/"manifest.json"
    if path.with_suffix(".sha256").exists():
        return load(root, False)[-1]
    space(root, .6)
    base.mkdir(parents=True, exist_ok=True)
    origin = source(root)
    strings, texts = lines(root, SMILES, 15000), lines(root, TEXT, 12000)
    deny, test, upstream = audit(root, pcdes_block(strings[12000:]))
    tok = MoleculeTokenizer.load(root/CORPUS/VOCAB)
    rows = [convert(i, strings[i], t, tok) for i, t in enumerate(texts)]
    val = rows[10500:]
    keys = {r["inchikey"] for r in val if r["inchikey"]}
    deny.update(keys)
    train, rejected = filter_train(rows[:10500], deny)
    valid = [r for r in val if r["eligible"] and r["text"] and r["inchikey"] not in test]
    train_keys = {r["inchikey"] for r in train}
    replay = sample_replay(root, deny | {r["inchikey"] for r in rows[:10500]}, tok)
    replay_keys = {r["inchikey"] for r in replay}
    overlap = dict(train_val=len(train_keys & keys), train_test=len(train_keys & test),
                   replay_held=len(replay_keys & deny), replay_train=len(replay_keys & train_keys))
    if any(overlap.values()) or len(valid) < 512:
        raise ValueError("Split audit failed")
    indices = {k: [r["index"] for r in v] for k, v in [("train", train), ("val", valid)]}
    indices["test"] = list(SPLITS["test"])
    indices["pcdes_570"] = read(root/PC/"manifest.json")["all_disjoint_indices"]
    if len(set(indices["pcdes_570"])) != 570 or not set(indices["pcdes_570"]) <= set(SPLITS["test"]):
        raise ValueError("Wrong paired subset")
    counts = dict(raw_train=10500, train=len(train), rejected=rejected, raw_val=len(val),
                  val=len(valid), val_test_shared_keys=len(keys & test), replay=len(replay))
    print(dict(counts=counts, overlap=overlap, upstream=upstream), flush=True)
    write_json(base/"blocked.json", sorted(deny))
    names = ["blocked.json"]
    for name, part in zip(FILES, (train, valid, replay), strict=True):
        names.append(name+".jsonl.gz")
        with gzip.GzipFile(str(base/names[-1]), "wb", compresslevel=3, mtime=0) as f:
            for r in part:
                f.write(json.dumps(r, separators=(",", ":")).encode()+b"\n")
    with mp.get_context("fork").Pool(workers, init_worker, (tok,)) as pool:
        result = pool.imap(worker, ((r["smiles"], 12) for r in train), chunksize=16)
        stats = pack(base/"views.npz", train, result, 12)
    write_json(path, dict(source=origin, indices=indices, counts=counts, overlap=overlap, upstream=upstream,
                          pool=stats, sha256={n: sha(base/n) for n in names}))
    path.with_suffix(".sha256").write_text(sha(path)+"\n")
    return load(root, False)[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    if args.smoke_test:
        row = convert(0, "CC", "tiny", MoleculeTokenizer().fit(["[C]"]))
        assert row["eligible"] and not filter_train([row], {row["inchikey"]})[0]
    else:
        root = Path(os.environ["WORK_ROOT"])
        with exclusive(root, "stage9_3_enum"):
            print(prepare(root, args.workers)["pool"])
