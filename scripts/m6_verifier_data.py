"""Build matched, pre-tokenized verifier lists from the sealed M6-1B training bank.

No generator, held-out text, latent export or model forward is required. The
M6Data identity audit is the only code allowed access to benchmark identities.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import re
import time

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdMolDescriptors

import m6_negatives as edits
from m6_fold_bank import _check, digest_json
from m6_splits import (LOCK, M6Data, digest, hash_list, load_splits, normalize_text,
                       read_pt, vae)
from t2s.utils.symbolic import SCHEMA_HASH, encode_smiles_ascii, encode_symbolic_tokens, s

SPLITS = "6d2bcf74069cac98a45261e3a2965a3b75a4e6943bc100a3354b2fa667280fdc"
BANK = "6db535c6e08b35036c8905ef990af5e0d2d1a6c351de944aaaca5086fe87c73f"
TEACHER = "5e62e02de9b9c1949c1359071cf20f499eb210b181f8cdac7319279b025a0852"
ARCHIVED_PUB_Z = "51df75c4abefc863b1e59f6ae39af1a6a68bb28e62e63a50d63ca6ed0dad8ff7"
REQUESTED = dict(fold_d=3072, chebi=5120, pubchem=4096)
SEED = 42
REAL = ("isomer", "adjacent", "morgan", "heavy_bin")
INVALID = (ValueError, RuntimeError, OverflowError, IndexError, KeyError, RecursionError)


class IdentityReplay(M6Data):
    def _build(self, pub, params, deny, idx, audit):
        """Replay m6_splits.py except its unused T4-only z_norm.pt export.

        The historical z digest is provenance, NOT a claim of re-export on
        Ampere. Recompute all source, index, order and exclusion checks, and
        require byte identity to the published split before publishing it.
        """
        source = json.loads(self.z_path.with_name("manifest.json").read_bytes())
        if (source["sha256"] != LOCK["data/pubchemstm/pubchemstm_clean.jsonl"]
                or source["stats_sha256"] != LOCK["latent_cache/latent_stats.pt"]
                or source["stage1_sha256"] != self.lock["sha256"]
                or any(source["overlap"].values()) or any(source["cid_overlap"].values())):
            raise ValueError("Bad PubChemSTM archive")
        obj = dict(sources=LOCK, params=params, audit=audit, deny=deny, indices=idx,
                   pub_z_sha256=ARCHIVED_PUB_Z, index_basis="eligible source-file order, zero based")
        raw = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != SPLITS:
            raise ValueError("M6 partition replay mismatch: " + sha)
        path = self.root / "data/m6/splits.json"
        path.parent.mkdir(exist_ok=True, parents=True)
        for dest, content in ((path, raw), (path.with_suffix(".sha256"), (sha+"\n").encode())):
            if dest.exists():
                if dest.read_bytes() != content:
                    raise ValueError("Refusing to replace changed " + dest.name)
            else:
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(content)
                tmp.replace(dest)
        self.manifest, self.splits_sha256 = load_splits(self.root)


def sealed_bank(root, rows):
    path = root / "runs/stage6_hybrid_v3/fold_d_beams.pt"
    if vae.digest(path) != BANK:
        raise ValueError("Unverified Fold D bank")
    bank = read_pt(path)
    identity = bank["identity"]
    ids = [(r["source"], r["cid"]) for r in rows]
    if (identity["teacher_sha256"] != TEACHER or identity["broad_epoch"] != 3
            or identity["source"]["splits_sha256"] != SPLITS
            or identity["ids_sha256"] != digest_json(ids)
            or list(zip(bank["sources"], bank["cids"], strict=True)) != ids):
        raise ValueError("Fold D teacher or prompt order mismatch")
    _check(bank, REQUESTED["fold_d"], 10, .6)
    if sum(r["smiles"] in b for r, b in zip(rows, bank["groups"], strict=True)) != 758:
        raise ValueError("Sealed Fold D natural hit count changed")
    return bank["groups"]


def hashed(rows, salt):
    return sorted(rows, key=lambda r: digest(f"verifier:{SEED}:{salt}:{r['inchikey']}"))


def unique_anchors(rows, all_rows):
    """Only singleton answers/captions, including all length-ineligible positives."""
    keys, captions = Counter(), Counter()
    for r in all_rows:
        keys[r["inchikey"]] += 1
        captions[normalize_text(r["description"])] += 1
    return {source: hashed([r for r in group if keys[r["inchikey"]] == 1 and
                            captions[normalize_text(r["description"])] == 1], source)
            for source, group in rows.items()}


def stereo_cue(text):
    # Do not case-fold R/S and D/L into English words, or count substrings.
    return bool(re.search(
        r"(?<!\w)(?:(?:\d+[a-z]?|\()[RSEZ](?=[),\s-]|$)|[RSEZ](?=[),-])|[DL][-‐‑])"
        r"|(?<![a-zA-Z])(?i:cis|trans|alpha|beta|α|β)(?![a-zA-Z])", text))


def identity(smiles, expected=None):
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumAtoms():
        raise ValueError("Invalid molecule")
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    mol = Chem.MolFromSmiles(canonical)
    key = Chem.MolToInchiKey(mol)
    if not key or (expected is not None and expected != key):
        raise ValueError("Molecular identity changed")
    return canonical, key, mol


@lru_cache(maxsize=2048)
def tokens(canonical):
    desc = s(canonical)
    return (encode_smiles_ascii(canonical), encode_symbolic_tokens(desc),
            len(desc.get("unsupported_stereo", [])))


def _features(item):
    smi, key, mol = identity(*item)
    return (smi, key, edits.MORGAN.GetFingerprint(mol), edits.connectivity(mol),
            rdMolDescriptors.CalcMolFormula(mol), Chem.GetFormalCharge(mol), edits.elements(mol))


class Neighbors:
    """Train-only read-only pool; O(pool_size) temporary scores per CPU worker."""
    def __init__(self, features, *, exhaustive=False):
        self.exhaustive = exhaustive
        # Stable sorting of the similarity vector then breaks ties by key, row.
        ordered = sorted(features, key=lambda x: x[1])
        smi, keys, fps, graphs, forms, charges, counts = zip(*ordered)
        self.smiles, self.keys, self.fps = smi, keys, list(fps)
        self.graphs, self.forms, self.charges = map(np.array, (graphs, forms, charges))
        self.z = sorted({z for c in counts for z in c if z > 1})
        self.heavy = np.array([[c[z] for z in self.z] for c in counts], dtype=np.int16)
        self.bins = self.heavy.sum(1) // 5

    def rank(self, mol, graph, rng):
        fp = edits.MORGAN.GetFingerprint(mol)
        sim = np.array(DataStructs.BulkTanimotoSimilarity(fp, self.fps))
        order = np.argsort(-sim, kind="stable")
        same = (self.forms == rdMolDescriptors.CalcMolFormula(mol)) & (self.graphs != graph)
        elements = edits.elements(mol)
        vector = np.array([elements[z] for z in self.z], dtype=np.int16)
        distance = np.abs(self.heavy - vector).sum(1)
        distance += sum(n for z, n in elements.items() if z > 1 and z not in self.z)
        near = (distance >= 1) & (distance <= 2) & (self.charges == Chem.GetFormalCharge(mol))
        composition = (("isomer", order[same[order]]), ("adjacent", order[near[order]]))
        if self.exhaustive:
            # M7 uses nearest *eligible* real neighbors even if the first 64 fail.
            return (*composition, ("morgan", order))
        backfill = np.flatnonzero(self.bins == mol.GetNumHeavyAtoms() // 5).tolist()
        rng.shuffle(backfill)
        return (*composition, ("morgan", order[:64]), ("heavy_bin", backfill))


def variants(mol, rng, stats, cue):
    """Use §3.2's mapped-atom checks; cycle at most 24 proposals across families."""
    try:
        sites = edits.stereo_sites(mol)
    except INVALID:
        stats["cip_failure"] += 1
        return
    todo = edits.proposals(mol, sites)
    if not cue:
        stats["skipped_uncued_edit_sites"] += len(todo["stereo"])
        todo["stereo"].clear()
    for choices in todo.values():
        rng.shuffle(choices)
    order = edits.FAMILIES
    i = rng.randrange(len(order))
    for _ in range(24):
        if not any(todo.values()):
            return
        while not todo[order[i]]:
            i = (i+1) % len(order)
        family = order[i]
        i = (i+1) % len(order)
        spec = todo[family].pop()
        stats[family + ":attempt"] += 1
        try:
            product, smiles, mapping = edits._edit(mol, family, spec)
            if not edits._verify(mol, sites, product, mapping, family, spec):
                stats[family + ":invariant"] += 1
                continue
        except INVALID:
            stats[family + ":invalid"] += 1
            continue
        yield family, smiles, spec


def assemble(item, pool, denied, all_paired, encoder=None, beam_source="fold_d", beam_limit=3,
             max_prompt=222):
    """Defaults reproduce M6. M7 can spend one extra slot on an admissible beam."""
    if beam_limit not in (3, 4):
        raise ValueError("Reserve two edit slots and at least one real neighbor")
    encode = encoder or tokens
    row, prompt, beams = item
    source = beam_source if beams is not None else row["source"]
    gold, own, mol = identity(row["smiles"], row["inchikey"])
    if max_prompt not in (222, 382) or own in denied or not 0 < len(prompt) <= max_prompt:
        raise ValueError("Invalid or blocked anchor")
    cue, graph = stereo_cue(row["description"]), edits.connectivity(mol)
    rng = random.Random(digest(f"edit:{SEED}:{own}"))
    stats, chosen, seen = Counter(), {}, set()
    stereo_risk = []

    def add(smiles, family, expected=None):
        try:
            canonical, key, candidate = identity(smiles, expected)
            if key in denied or (family in edits.FAMILIES and key in all_paired):
                stats[family + ":blocked"] += 1
                return False
            if key in chosen or canonical in seen:
                # All selected texts have exactly one known answer, already in chosen.
                stats[family + ":duplicate_or_answer"] += 1
                return False
            stereo_only = family != "gold" and edits.connectivity(candidate) == graph
            if stereo_only and not cue:
                stats[family + ":uncued"] += 1
                return False
            ascii_ids, symbol_ids, unsupported = encode(canonical)
        except INVALID:
            stats[family + ":invalid"] += 1
            return False
        if len(prompt) + len(ascii_ids) + len(symbol_ids) + 4 > 512:
            stats[family + ":overflow"] += 1
            return False
        if stereo_only:
            stereo_risk.append(family)
        seen.add(canonical)
        stats["unsupported_stereo"] += unsupported
        chosen[key] = (ascii_ids, symbol_ids, family)
        return True

    if not add(gold, "gold", own):
        return None, stats
    if beams is not None:
        for smi in beams:
            add(smi, "beam")
            if len(chosen) == 1 + beam_limit:
                break
    accepted = set()
    for family, smi, spec in variants(mol, rng, stats, cue):
        if family not in accepted and add(smi, family):
            accepted.add(family)
            if family == "chain":
                stats[f"chain:delta:{spec[0]}"] += 1
            if family == "stereo":
                stats["stereo:tetra" if len(spec) == 1 else "stereo:double"] += 1
        if len(accepted) == (2 if beams is not None else 3):
            break
    real_start = len(chosen)
    for family, order in pool.rank(mol, graph, rng):
        if len(chosen) == 8:
            break
        for j in order:
            if family in ("isomer", "adjacent") and len(chosen) >= real_start + 2:
                break
            add(pool.smiles[j], family, pool.keys[j])
            if len(chosen) == 8:
                break
    minimum_real = 7 - beam_limit - 2 if beams is not None else 4
    if len(chosen) != 8 or len(chosen) - real_start < minimum_real:
        stats["neighbor_shortage"] += 1
        return None, stats
    chars, symbols, families = map(list, zip(*chosen.values()))
    # Positions are randomized every epoch by the trainer, not encoded here.
    audit = dict(origin=row["source"], cid=row["cid"], keys=list(chosen), families=families,
                 possible_stereo_false_negatives=stereo_risk, stereo_cue=cue,
                 natural_hit=None if beams is None else row["smiles"] in beams)
    return dict(source=source, prompt_ids=prompt, smiles_ids=chars, symbol_ids=symbols,
                positive=0, audit=audit), stats


def _init(*args):
    global _context
    _context = args
    rdBase.DisableLog("rdApp.*")


def _one(item):
    return assemble(item, *_context)


def parallel(fn, jobs, workers, *args):
    if workers == 1:
        if fn is _one:
            for item in jobs:
                yield assemble(item, *args)
        else:
            yield from map(fn, jobs)
    else:
        # Linux fork shares the reservoir and block lists; workers never use CUDA.
        ctx = get_context("fork" if os.name == "posix" else "spawn")
        with ctx.Pool(workers, _init, args) as pool:
            yield from pool.imap(fn, jobs, chunksize=16)


def build(root, workers):
    started = time.monotonic()
    data = IdentityReplay(root, vae.load_config(vae.ROOT / "configs/default_t4.yaml"), build=True)
    rows = data.rows
    beams = sealed_bank(root, rows["fold_d"])
    deny = set(data.manifest["deny"])
    ret = {r["inchikey"] for r in rows["retention"]}
    paired = data.blocked - deny
    print(f"Verified splits={SPLITS} bank={BANK}", flush=True)
    chebi, pub = rows["train_no_D"], rows["pubchem_train_no_D"]
    all_rows = (r for name in ("chebi20/train_no_leak.jsonl", "pubchemstm/pubchemstm_clean.jsonl")
                for r in vae.read_rows(root / "data" / name))
    ranked = unique_anchors(dict(chebi=chebi, pubchem=pub), all_rows)
    reservoir = hashed(pub, "reservoir")[:16384]
    if len({r["inchikey"] for r in reservoir}) != 16384:
        raise ValueError("Changed PubChem reservoir")
    pool = Neighbors(parallel(_features, [(r["smiles"], r["inchikey"]) for r in chebi+reservoir],
                              workers))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from t2s.models.verifier import encode_prompt, load_tokenizer
    tokenizer = load_tokenizer()

    def job(r, bank=None):
        # Never send unused tensors or augmented views through the worker queue.
        fields = ("source", "cid", "inchikey", "description", "smiles")
        return {k: r[k] for k in fields}, encode_prompt(tokenizer, r["description"]), bank

    jobs = [job(r, b) for r, b in zip(rows["fold_d"], beams, strict=True)]
    for name, candidates in ranked.items():
        # Deterministic overflow reserve. Take only the first eligible rows in hash order.
        jobs.extend(job(r) for r in candidates[:REQUESTED[name]+512])
    print(f"Prepared {len(jobs)} anchors incl. overflow reserve; pool={len(pool.keys)}", flush=True)
    target, counts, natural = Counter(REQUESTED), Counter(), 0
    omitted, dropped = Counter(), Counter()
    rejections, families, risks = (defaultdict(Counter) for _ in range(3))
    selected, positives, texts, mutants, reals = (set() for _ in range(5))
    path = root / "data/m6/verifier_groups.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as stream:
        results = parallel(_one, jobs, workers, pool, deny | ret, paired)
        for (row, _, bank), (group, stats) in zip(jobs, results, strict=True):
            source = "fold_d" if bank is not None else row["source"]
            if counts[source] >= target[source]:
                continue
            rejections[source].update(stats)
            if group is None:
                dropped[source] += 1
                if source == "fold_d":
                    # §3.4: never truncate a molecule or call a replacement a D beam group.
                    target[source] -= 1
                    target[row["source"]] += 1
                    omitted[row["source"] + ":" + next(iter(stats))] += 1
                continue
            meta = group["audit"]
            keys = meta["keys"]
            if (len(set(keys)) != 8 or keys[0] != row["inchikey"]
                    or sum(f in REAL for f in meta["families"]) < 2):
                raise ValueError("Corrupt training group")
            selected.update(keys)
            positives.add(keys[0])
            texts.add(normalize_text(row["description"]))
            for k, f in zip(keys, meta["families"], strict=True):
                if f in REAL:
                    reals.add(k)
                if f in edits.FAMILIES:
                    mutants.add(k)
            families[source].update(meta["families"])
            risks[source].update(meta["possible_stereo_false_negatives"])
            natural += int(bool(meta["natural_hit"]))
            counts[source] += 1
            stream.write(json.dumps(group, separators=(",", ":")) + "\n")
            if sum(counts.values()) % 1024 == 0:
                print(f"groups={dict(counts)} D omissions={dict(omitted)} "
                      f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    n = sum(REQUESTED.values())
    overlap = dict(deny=len(deny & selected), retention=len(ret & selected),
                   edit_vs_all_positives=len(mutants & paired))
    if (counts != target or len(positives) != n or len(texts) != n or any(overlap.values())
            or not reals <= paired):
        raise ValueError(f"Verifier group audit failed: {counts}, {target}, {overlap}")
    summary = dict(sha256=vae.digest(tmp), splits_sha256=SPLITS, bank_sha256=BANK,
                   schema_sha256=SCHEMA_HASH, builder_sha256=vae.digest(Path(__file__)),
                   archived_pub_z_sha256=ARCHIVED_PUB_Z, pub_z_recomputed=False,
                   rdkit=rdBase.rdkitVersion, seed=SEED, requested=REQUESTED, groups=n, pairs=8*n,
                   counts=counts, overlap=overlap, distinct_keys=len(selected),
                   distinct_prompts=len(texts), train_positive_also_real_negative=len(positives & reals),
                   fold_d_omitted=omitted, fold_d_natural_hits=natural, fold_d_bank_natural_hits=758,
                   fold_d_injected=counts["fold_d"]-natural, dropped=dropped,
                   families=families, possible_stereo_false_negatives=risks, diagnostics=rejections,
                   input_counts={k: len(v) for k, v in rows.items()},
                   singleton_anchors={k: len(v) for k, v in ranked.items()},
                   reservoir_sha256=hash_list([r["inchikey"] for r in reservoir]),
                   reservoir_counts=dict(chebi=len(chebi), pubchem=len(reservoir)),
                   elapsed_seconds=time.monotonic()-started)
    tmp.replace(path)
    vae.write_json(path.with_suffix(".json"), summary)
    return summary


def smoke():
    cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
    origin = ["CCO", "CCC", "CCN", "CCF", "CCCl", "CCS", "CC=O", "CCCC", "CCOC", "COC"]
    pool = Neighbors(map(_features, [(smiles,) for smiles in origin]))
    gold, key, _ = identity("CCCCCO")
    row = dict(smiles=gold, inchikey=key, source="chebi", cid="0", description="primary alcohol")
    out = []
    for beams in ([gold, "CCCCO", "CCCO", "CCO"], None):
        group, _ = assemble((row, [1, 2], beams), pool, set(), set(pool.keys) | {key})
        assert len(set(group["audit"]["keys"])) == 8
        out.append(group["source"])
    return dict(groups=len(out), sources=out, seed=cfg["project"]["seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 48:
        parser.error("workers must be 1..48")
    result = smoke() if args.smoke_test else build(Path(os.environ["WORK_ROOT"]), args.workers)
    print(json.dumps(result, allow_nan=False), flush=True)
