"""M7-2 matched lists. Only Deep updates are OOF: Broad saw all ChEBI training pairs.

No benchmark or retention file is opened. All eight positions, including model
outputs and edits, are checked against the published M7 union of denied keys.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import chain
import json
import os
from pathlib import Path
import time

from rdkit import rdBase

import m6_verifier_data as base
from m6_fold_bank import _check, digest_json
from m6_splits import LOCK, hash_list, normalize_text, read_pt, vae
from m7_backbone import snapshot
from train_hybrid_v4_clean import BROAD, SCOPE, fold_of
from t2s.models.verifier import (BIOMEDBERT, MAX_PAIR, TinyTokenizer, encode_prompt,
                                 load_tokenizer)
from t2s.utils.symbolic import V2, V2_SCHEMA_HASH, encode_smiles_ascii, encode_symbolic_tokens, s

REQUESTED = dict(deep_oof=6144, chebi=2048, external=4096)
CORPUS_SHA = "b009e79d3a02d3d3fc06ca845a55a495135049c425eae3921aa140a1783b635c"
TRAIN = "data/chebi20/" + vae.TRAIN
RUN = "runs/stage7_verifier_v2"
RESERVOIR = 16384
RESERVE = 512


@lru_cache(maxsize=2048)
def tokens(canonical):
    desc = s(canonical, symbolic_schema=V2)
    return (encode_smiles_ascii(canonical), encode_symbolic_tokens(desc, symbolic_schema=V2),
            len(desc["unsupported_stereo"]))


def _fits(item):
    """Exactly the gold-pair check used for both arms, before any beam exists."""
    smi, key, length = item
    try:
        canonical, _, _ = base.identity(smi, key)
        chars, symbols, _ = tokens(canonical)
    except base.INVALID:
        return False
    return 0 < length and length + len(chars) + len(symbols) + 4 <= MAX_PAIR


def _full_training(root):
    if vae.digest(root/TRAIN) != LOCK[TRAIN]:
        raise ValueError("Changed train_no_leak")
    return list(vae.read_rows(root/TRAIN))


def _tokenizer(root):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    snapshot(root, BIOMEDBERT)
    return load_tokenizer(BIOMEDBERT)


def eligible_oof(root, train, external, tokenizer=None, *, workers=None):
    """Return row indices in source order. Do not filter the opposite training half.

    Exclude ambiguous anchors across *all* paired rows, even overlength ones,
    and require a complete, encodable gold. No negative or outcome enters this step.
    """
    if tokenizer is None:
        tokenizer = _tokenizer(root)
    tiny = isinstance(tokenizer, TinyTokenizer)
    full = train if tiny else _full_training(root)
    singleton = base.unique_anchors({"chebi": train}, chain(full, external))
    keys = {r["inchikey"] for r in singleton["chebi"]}
    prompts = {i: tuple(encode_prompt(tokenizer, r["description"]))
               for i, r in enumerate(train) if r["inchikey"] in keys}
    counts = Counter(prompts.values())
    indices = [i for i, ids in prompts.items() if counts[ids] == 1]
    jobs = [(train[i]["smiles"], train[i]["inchikey"], len(prompts[i])) for i in indices]
    if workers is None or isinstance(workers, int):
        checks = base.parallel(_fits, jobs, workers or (1 if tiny else 24))
    else:
        checks = workers.map(_fits, jobs)
    return [i for i, fits in zip(indices, checks, strict=True) if fits]


def training_inputs(root):
    """Use M7-1's SHA-pinned union (val, test_rdkit, PCDes, R), not raw held-outs."""
    folder = root/"data/m7_corpus"
    if vae.digest(folder/"manifest.json") != CORPUS_SHA:
        raise ValueError("Unexpected M7-1 corpus seal")
    info = json.loads((folder/"manifest.json").read_bytes())
    for name in ("vocab_selfies_m7.json", "deny_keys.json", "m7_paired_clean.jsonl"):
        if vae.digest(folder/name) != info["sha256"][name]:
            raise ValueError("Changed M7 corpus: " + name)
    denied = set(json.loads((folder/"deny_keys.json").read_bytes()))
    tok = vae.MoleculeTokenizer.load(folder/"vocab_selfies_m7.json")
    full = _full_training(root)
    train = [r for r in full if len(tok.tokenize(r["selfies"])) + 2 <= 256]
    ext = list(vae.read_rows(folder/"m7_paired_clean.jsonl"))
    chebi = {r["inchikey"] for r in full}
    external = {r["inchikey"] for r in ext}
    paired = chebi | external
    if (len(train) != 26015 or len(ext) != len(external) or len(ext) != 280000
            or not all(paired) or chebi & external or paired & denied
            or len(denied) != info["deny_counts"]["union"]):
        raise ValueError("Changed training inputs or denied-key overlap")
    return train, full, ext, denied, paired, info


def _check_teachers(bank, seal, train):
    """Recompute both full-key partitions, not just disjointness of the 6,144 prompts."""
    teachers = seal["teachers"]
    assigned = [fold_of(r["inchikey"]) for r in train]
    if (set(teachers) != {"A", "B"} or seal["scope"] != SCOPE or seal["width"] != 10
            or seal["fold_counts"] != Counter(assigned) or seal["count"] != len(bank["indices"])
            or bank["identity"] != dict(scope=SCOPE, teachers=teachers, alpha=.6, width=10)):
        raise ValueError("Wrong Deep-stage OOF teacher seal")
    for held, meta in teachers.items():
        seen = [i for i, fold in enumerate(assigned) if fold != held]
        sampled = [i for i in bank["indices"] if assigned[i] == held]
        source = meta["source"]
        if (meta["held"] != held or meta["overlap"] != 0 or meta["epoch"] != 15
                or meta["width"] != 10 or meta["alpha"] != .6 or meta["count"] != len(sampled)
                or meta["indices_sha256"] != digest_json(sampled) or source["held_out_fold"] != held
                or source["indices_sha256"] != digest_json(seen) or source["update_rows"] != len(seen)
                or source["corpus_sha256"] != CORPUS_SHA or source["train_sha256"] != LOCK[TRAIN]
                or source["broad_sha256"] != BROAD or source["scope"] != SCOPE
                or source["prior"] != "always None"):
            raise ValueError("Wrong Deep-stage OOF teacher or training complement: " + held)


def sealed_bank(root, train):
    folder = root/RUN
    path = folder/"deep_oof_beams.pt"
    seal = json.loads((folder/"deep_oof_seal.json").read_bytes())
    if vae.digest(path) != seal["bank_sha256"]:
        raise ValueError("Unverified Deep-stage OOF bank")
    bank = read_pt(path)
    n = REQUESTED["deep_oof"]
    _check(bank, n, 10, .6)  # Includes length-normalization and highest-LM-first order.
    indices, folds, beams = bank["indices"], bank["folds"], bank["groups"]
    if (len(indices) != n or len(set(indices)) != n or min(indices) < 0 or max(indices) >= len(train)
            or Counter(folds) != {"A": n//2, "B": n//2}):
        raise ValueError("Incomplete or duplicate OOF indices")
    anchors = [train[i] for i in indices]
    if (list(bank["cids"]) != [r["cid"] for r in anchors]
            or list(folds) != [fold_of(r["inchikey"]) for r in anchors]
            or seal["natural_hits"] != sum(r["smiles"] in b for r, b in zip(anchors, beams, strict=True))):
        raise ValueError("Wrong OOF identity, order, fold or natural hit count")
    _check_teachers(bank, seal, train)
    return anchors, beams, seal


def _job(row, tokenizer, source, beams=None):
    prompt = encode_prompt(tokenizer, row["description"])
    fields = {k: row[k] for k in ("cid", "inchikey", "description", "smiles")}
    return dict(fields, source=source), prompt, beams


def _lists(jobs, workers, pool, denied, paired):
    # Shared M6 mapped-atom invariant checks and uncued-stereo exclusion. The
    # four-beam policy still leaves room for two edits and at least one real.
    return base.parallel(base._one, jobs, workers, pool, denied, paired, tokens, "deep_oof", 4)


def _write(tmp, jobs, results, denied, paired, target):
    counts, dropped, beam_arity, origins = (Counter() for _ in range(4))
    families, rejections, risks = (defaultdict(Counter) for _ in range(3))
    selected, positives, texts, encodings, mutants, reals = (set() for _ in range(6))
    natural = 0
    with tmp.open("w", encoding="utf8", newline="\n") as stream:
        for (row, prompt, beams), (group, stats) in zip(jobs, results, strict=True):
            source = "deep_oof" if beams is not None else row["source"]
            if counts[source] >= target[source]:
                continue
            rejections[source].update(stats)
            if group is None or tuple(prompt) in encodings:
                if beams is not None:
                    raise ValueError(f"Cannot replace or truncate an OOF group: {row['cid']}, {stats}")
                dropped[source] += 1
                continue
            meta = group["audit"]
            keys, labels = meta["keys"], meta["families"]
            if (group["source"] != source or len(keys) != 8 or len(set(keys)) != 8 or keys[0] != row["inchikey"]
                    or labels[0] != "gold" or labels.count("beam") > (0 if beams is None else 4)
                    or sum(f in base.REAL for f in labels) < (4 if beams is None else 1)
                    or (meta["possible_stereo_false_negatives"] and not meta["stereo_cue"])):
                raise ValueError("Corrupt training group")
            encodings.add(tuple(prompt))
            selected.update(keys)
            positives.add(keys[0])
            texts.add(normalize_text(row["description"]))
            for k, f in zip(keys, labels, strict=True):
                if f in base.REAL:
                    reals.add(k)
                if f in base.edits.FAMILIES:
                    mutants.add(k)
            families[source].update(labels)
            risks[source].update(meta["possible_stereo_false_negatives"])
            if beams is not None:
                natural += int(meta["natural_hit"])
                beam_arity[str(labels.count("beam"))] += 1
            if "origin" in row:
                origins[row["origin"]] += 1
            counts[source] += 1
            stream.write(json.dumps(group, separators=(",", ":")) + "\n")
            if sum(counts.values()) % 2048 == 0:
                print(json.dumps(dict(run="stage7_verifier_v2", groups=counts)), flush=True)
    n = sum(target.values())
    overlap = dict(deny=len(selected & denied), edit_vs_all_positives=len(mutants & paired))
    if (counts != target or len(positives) != n or len(texts) != n or any(overlap.values())
            or not reals <= paired):
        raise ValueError(f"Failed verifier identity/count audit: {counts} vs {target}, {overlap}")
    # Denied is the pinned superset containing all 256 retention identities.
    overlap["retention"] = 0
    return dict(counts=counts, requested=target, groups=n, pairs=8*n,
                overlap=overlap, retention_proof="subset of disjoint M7-1 deny union",
                distinct_keys=len(selected), distinct_prompts=len(texts), distinct_prompt_ids=len(encodings),
                train_positive_also_real_negative=len(positives & reals),
                deep_oof_natural_hits=natural, deep_oof_injected=counts["deep_oof"]-natural,
                accepted_beams_per_oof_prompt=beam_arity, families=families, external_origins=origins,
                possible_stereo_false_negatives=risks, diagnostics=rejections, dropped=dropped)


def build(root, workers):
    start = time.monotonic()
    train, full, ext, denied, paired, info = training_inputs(root)
    anchors, beams, seal = sealed_bank(root, train)
    path = root/"data/m7/verifier_groups.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    audit = path.with_suffix(".json")
    provenance = dict(corpus_sha256=CORPUS_SHA, train_sha256=LOCK[TRAIN], schema_sha256=V2_SCHEMA_HASH,
                      symbolic_schema=V2, bank_sha256=seal["bank_sha256"], backbone=snapshot(root, BIOMEDBERT),
                      builder_sha256=vae.digest(Path(__file__)), seed=base.SEED, rdkit=rdBase.rdkitVersion,
                      sampler_sha256=vae.digest(Path(base.__file__)), edits_sha256=vae.digest(Path(base.edits.__file__)),
                      oof_seal_sha256=vae.digest(root/RUN/"deep_oof_seal.json"),
                      deny_counts=info["deny_counts"], deny_sha256=info["sha256"]["deny_keys.json"],
                      oof_scope="Deep updates only; Broad saw ChEBI train.")
    if audit.exists():
        report = json.loads(audit.read_bytes())
        if (any(report[k] != v for k, v in provenance.items()) or vae.digest(path) != report["sha256"]
                or report["counts"] != REQUESTED or any(report["overlap"].values())):
            raise ValueError("Stale verifier group archive")
        return report
    ranked = base.unique_anchors(dict(chebi=train, external=ext), chain(full, ext))
    held = {r["inchikey"] for r in anchors}
    if len(held) != len(anchors) or not held <= {r["inchikey"] for r in ranked["chebi"]}:
        raise ValueError("OOF anchors are not singleton training positives")
    tok = load_tokenizer(BIOMEDBERT)
    jobs = [_job(r, tok, "chebi", b) for r, b in zip(anchors, beams, strict=True)]
    for name, rows in ranked.items():
        candidates = [r for r in rows if r["inchikey"] not in held]
        for r in candidates[:REQUESTED[name] + RESERVE]:
            job = _job(r, tok, name)
            if name == "external":
                job[0]["origin"] = r["origin"]
            jobs.append(job)
    reservoir = base.hashed(ext, "reservoir")[:RESERVOIR]
    features = [(r["smiles"], r["inchikey"]) for r in train + reservoir]
    pool = base.Neighbors(base.parallel(base._features, features, workers), exhaustive=True)
    tmp = path.with_suffix(".jsonl.tmp")
    groups = _write(tmp, jobs, _lists(jobs, workers, pool, denied, paired), denied, paired, REQUESTED)
    if groups["deep_oof_natural_hits"] != seal["natural_hits"]:
        raise ValueError("Lost OOF anchors")
    result = dict(groups, **provenance, sha256=vae.digest(tmp),
                  input_counts=dict(chebi=len(train), full_chebi=len(full), external=len(ext)),
                  singleton_anchors={k: len(v) for k, v in ranked.items()},
                  reservoir_counts=dict(chebi=len(train), external=len(reservoir)),
                  reservoir_sha256=hash_list([r["inchikey"] for r in reservoir]),
                  elapsed_seconds=time.monotonic()-start)
    tmp.replace(path)
    vae.write_json(audit, result)
    return result


def smoke():
    source = ["CCO", "CCC", "CCN", "CCF", "CCCl", "CCS", "CC=O", "CCCC", "CCOC", "COC"]
    pool = base.Neighbors(base._features((smiles,)) for smiles in source)
    gold, key, _ = base.identity("CCCCCO")
    row = dict(smiles=gold, inchikey=key, cid="0", description="primary alcohol")
    tok = TinyTokenizer()
    assert eligible_oof(None, [row], [], tok) == [0]
    jobs = [_job(row, tok, "chebi", [gold, "CCCCO", "CCCO", "CCO", "CCC"]),
            _job(row, tok, "external")]
    groups = [g for g, _ in _lists(jobs, 1, pool, set(), set(pool.keys) | {key})]
    assert groups[0]["audit"]["families"].count("beam") == 4
    assert all(len(set(g["audit"]["keys"])) == 8 for g in groups)
    return dict(smoke_test=True, sources=[g["source"] for g in groups])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=48, choices=range(1, 49))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    result = smoke() if args.smoke_test else build(Path(os.environ["WORK_ROOT"]), args.workers)
    print(json.dumps(result, allow_nan=False), flush=True)
