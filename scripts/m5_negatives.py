"""Cache one exact training-neighbour and one local SELFIES mutant per ChEBI pair."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
import selfies as sf

from prepare_views import selfies_to_canonical_smiles

MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
CACHE = "m5_negatives.pt"


def nearest(bits, keys, device, chunk=512):
    """Exact Tanimoto; exclude every row sharing the key and break ties by row order."""
    import torch

    labels = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    if len(labels) < 2 or bits.shape != (len(keys), 2048) or not ((bits == 0) | (bits == 1)).all():
        raise ValueError("Expected distinct keys and binary Morgan fingerprints")
    ids = torch.tensor([labels[k] for k in keys], device=device)
    # A sum of up to 2048 binary products is exactly representable in FP16.
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    x = bits.to(device=device, dtype=dtype)
    counts = x.sum(1, dtype=torch.float32)
    if not counts.min() > 0:
        raise ValueError("Empty Morgan fingerprint")
    indices, scores = [], []
    for i in range(0, len(x), chunk):
        sl = slice(i, i+chunk)
        inter = (x[sl] @ x.T).float()
        sim = inter / (counts[sl, None] + counts - inter)
        sim.masked_fill_(ids[sl, None] == ids, -1.)
        value, index = sim.max(dim=1)
        indices.append(index.cpu())
        scores.append(value.cpu())
    return torch.cat(indices), torch.cat(scores)


def edits(tokens, vocab, rng):
    """Prefer local stereo, substituent, and chain-length changes over general edits."""
    stereo, local, other = [], [], []
    atoms = [s for s in ("[C]", "[N]", "[O]", "[F]", "[Cl]", "[S]", "[P]", "[Br]") if s in vocab]
    for i, t in enumerate(tokens):
        if "@" in t:
            flip = t.replace("@@", "@") if "@@" in t else t.replace("@", "@@")
            if flip in vocab:
                stereo.append((i, 1, flip))
        if t == "[C]" and i and tokens[i-1] == "[C]":
            local.extend([(i, 1, ""), (i, 0, "[C]")])
        if t in atoms:
            for a in atoms:
                if a == t:
                    continue
                group = local if {a, t} <= {"[F]", "[Cl]", "[Br]"} or {a, t} == {"[N]", "[O]"} else other
                group.append((i, 1, a))
    seen = set()
    for group in (stereo, local, other):
        rng.shuffle(group)
        for i, width, replacement in group:
            s = "".join(tokens[:i]) + replacement + "".join(tokens[i+width:])
            if s not in seen:
                seen.add(s)
                yield s, 1
    # Some ions and metal complexes have no neutral atom tokens; their saturated
    # termini also make a simple prefix/suffix ineffective. Try internal sites.
    original = "".join(tokens)
    rng.shuffle(atoms)
    for i, t in enumerate(tokens):
        if t not in atoms and t != "." and "Branch" not in t and "Ring" not in t:
            for a in atoms:
                yield "".join(tokens[:i]) + a + "".join(tokens[i+1:]), 1
            yield "".join(tokens[:i] + tokens[i+1:]), 1
    for i in range(1, len(tokens)):
        for a in atoms:
            yield "".join(tokens[:i]) + a + "".join(tokens[i:]), 1
    for a in atoms:
        yield a + original, 1
        yield original + a, 1
    for a in atoms:
        for b in atoms:
            yield a + b + original, 2
            if a != tokens[0]:
                yield a + b + "".join(tokens[1:]), 2


def mutant(text, mol, fp, tokenizer, limit, blocked, seed):
    """Count edits *before* canonicalization, which may reorder the whole graph."""
    tokens = tokenizer.tokenize(text)
    best = None
    atoms = mol.GetNumHeavyAtoms()
    checks = 0
    for edited, n in edits(tokens, tokenizer.token_to_id, random.Random(seed)):
        try:
            smi = selfies_to_canonical_smiles(edited)
            if not smi:
                continue
            changed = Chem.MolFromSmiles(smi)
            if not changed or abs(changed.GetNumHeavyAtoms()-atoms) > 2:
                continue
            key = Chem.MolToInchiKey(changed)
            if not key or key in blocked:
                continue
            canon = sf.encoder(smi)
            encoded = tokenizer.tokenize(canon)
            if (len(encoded)+2 > limit or "".join(encoded) != canon
                    or any(t not in tokenizer.token_to_id for t in encoded)
                    or selfies_to_canonical_smiles(canon) != smi):
                continue
        except (ValueError, RuntimeError, sf.EncoderError, IndexError, KeyError, OverflowError):
            continue
        sim = DataStructs.TanimotoSimilarity(fp, MORGAN.GetFingerprint(changed))
        if best is None or sim > best["similarity"]:
            best = dict(smiles=smi, selfies=canon, inchikey=key, similarity=sim,
                        edited=edited, edits=n)
        checks += 1
        if sim >= .45 or checks >= 4:
            break
    return best


def _init(tok, limit, blocked, seed):
    global _settings
    _settings = tok, limit, blocked, seed


def _worker(item):
    tok, limit, blocked, seed = _settings
    i, smiles, text = item
    mol = Chem.MolFromSmiles(smiles)
    fp = MORGAN.GetFingerprint(mol)
    row = mutant(text, mol, fp, tok, limit, blocked, seed+i)
    if not row:
        raise ValueError(f"No admissible local mutant at train index {i}: {smiles}")
    return DataStructs.BitVectToBinaryText(fp), row


def _inputs(data, z, stats):
    import torch
    from stage2_data import read_pt, vae, verified

    cfg = data.cfg["chem_vae"]
    shape = len(data.train), cfg["num_latents"], cfg["latent_dim"]
    if (z.shape != shape or z.device.type != "cpu" or z.dtype != torch.float16
            or not torch.isfinite(z).all()):
        raise ValueError("Expected finite canonical train latents on CPU")
    source = dict(version=2, limit=data.limit, seed=data.cfg["project"]["seed"],
                  stage1_sha256=data.lock["sha256"], rdkit=rdBase.rdkitVersion, selfies=version("selfies"),
                  z_sha256=hashlib.sha256(z.contiguous().numpy()).hexdigest())
    if data.smoke:
        def key(r):
            return Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"]))
        keys = list(map(key, data.train))
        sets = dict(zip(vae.SPLITS, (set(keys), set(map(key, data.val)), set())))
        source["stats_sha256"] = hashlib.sha256(torch.stack(
            [stats[k] for k in ("z_mean", "z_std")]).numpy()).hexdigest()
    else:
        folder = data.root / "latent_cache"
        path = folder / "latent_stats.pt"
        locked = read_pt(path)
        manifest = json.loads((folder / "manifest.json").read_text())
        m3 = json.loads((data.root / "runs/stage3_eval/lock.json").read_text())["lock"]["provenance"]
        if (data.lock["name"] != "best_a.pt" or data.limit != 256
                or vae.digest(folder / "manifest.json") != m3["manifest"]
                or vae.digest(path) != manifest["summary"]["stats_sha256"]
                or not (locked["stage1_sha256"] == m3["stage1_sha256"] == data.lock["sha256"])
                or locked["stage2_sha256"] != m3["stage2_sha256"]
                or any(not torch.equal(stats[k], locked[k]) for k in ("z_mean", "z_std"))):
            raise ValueError("Expected the locked M1 EMA and M2 stats")
        # Include overlength entries and the failed test SELFIES conversion.
        sets = {n: {r["inchikey"] for r in verified(data.folder, n)} for n in vae.SPLITS}
        keys = [r["inchikey"] for r in data.train]
        source.update(m2_manifest_sha256=m3["manifest"], stats_sha256=manifest["summary"]["stats_sha256"],
                      vocab_sha256=vae.digest(data.root / "data/stage1_unlabeled" / vae.VOCAB),
                      split_sha256={n: vae.digest(data.folder / n) for n in sets})
    train, val, test = (sets[k] for k in vae.SPLITS)
    if train & (val | test) or not set(keys) <= train or not all(keys):
        raise ValueError("Invalid or leaking ChEBI split")
    source["order_sha256"] = hashlib.sha256(json.dumps(
        [(r["cid"], k) for r, k in zip(data.train, keys, strict=True)]).encode()).hexdigest()
    return keys, sets, source


def prepare(data, z, stats, workers=None):
    """Return CPU FP16 [N,2,K,D]. Never change an M2 file or recompute its statistics."""
    import torch
    from stage2_data import atomic_save, encode, normalize, read_pt, vae

    path = data.folder / CACHE
    manifest = path.with_suffix(".json")
    keys, sets, source = _inputs(data, z, stats)
    if not manifest.exists():
        args = data.tok, data.limit, set.union(*sets.values()), source["seed"]
        items = [(i, r["smiles"], r["selfies"]) for i, r in enumerate(data.train)]
        workers = workers or (1 if data.smoke else min(4, os.cpu_count() or 1))
        if workers == 1:
            _init(*args)
            results = list(map(_worker, items))
        else:
            results = []
            with get_context("spawn").Pool(workers, _init, args) as pool:
                for i, result in enumerate(pool.imap(_worker, items, chunksize=32), 1):
                    results.append(result)
                    if i % 2000 == 0:
                        print(f"Mutants {i}/{len(keys)}", flush=True)
        packed, rows = zip(*results)
        bits = np.frombuffer(b"".join(packed), dtype=np.uint8).reshape(len(keys), -1)
        idx, sims = nearest(torch.from_numpy(np.unpackbits(bits, axis=1)), keys, data.device)
        mutants = {r["inchikey"] for r in rows}
        overlap = {name: len(mutants & group) for name, group in sets.items()}
        if any(overlap.values()) or any(keys[i] == keys[j] for i, j in enumerate(idx.tolist())):
            raise ValueError("Unusable or leaking hard negatives")
        samples, _ = vae.encode_rows(data.tok, rows, [], data.limit)
        if len(samples) != len(keys):
            raise ValueError("Mutant overflow")
        mu = encode(data.model(), [t for t, _ in samples], data.device, data.amp)
        hard = torch.stack([z[idx], normalize(mu, stats).half()], dim=1)
        if not torch.isfinite(hard).all():
            raise ValueError("Nonfinite hard negatives")
        summary = dict(count=len(keys), shape=list(hard.shape), source=source,
                       distinct_mutants=len(mutants), overlap=overlap,
                       edits=dict(Counter(str(r["edits"]) for r in rows)),
                       nearest_mean_tanimoto=sims.double().mean().item(),
                       mutant_mean_tanimoto=sum(r["similarity"] for r in rows)/len(rows))
        atomic_save(dict(hard=hard, nearest=idx, mutants=rows, summary=summary), path)
        vae.write_json(manifest, dict(summary, sha256=vae.digest(path)))
    meta = json.loads(manifest.read_text())
    if meta["source"] != source or vae.digest(path) != meta["sha256"]:
        raise ValueError("Stale or corrupt hard-negative cache")
    saved = read_pt(path)
    hard = saved["hard"]
    if (meta != dict(saved["summary"], sha256=meta["sha256"]) or any(meta["overlap"].values())
            or hard.shape != (len(keys), 2, *z.shape[1:]) or hard.dtype != torch.float16
            or not torch.isfinite(hard).all() or not torch.equal(hard[:, 0], z[saved["nearest"]])):
        raise ValueError("Hard-negative cache mismatch")
    return hard, meta


def main():
    import torch
    from stage2_data import ChemicalData, read_pt, vae

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
            data = ChemicalData(Path(tmp), cfg, True)
            bundle = data.prepare()
            batch = data, bundle["train"], bundle["stats"]
            hard, summary = prepare(*batch, workers=args.workers)
            assert torch.equal(prepare(*batch)[0], hard) and hard.shape == (8, 2, 4, 16)
    else:
        from cache_latents_v2 import locked_targets
        root = Path(os.environ["WORK_ROOT"]).resolve()
        if Path("/content") not in root.parents:
            parser.error("Full preparation is Colab-only")
        cfg = vae.load_config(vae.ROOT / "configs/default_t4.yaml")
        data = ChemicalData(root, cfg, False, export_only=True)
        m2 = json.loads((root / "latent_cache/manifest.json").read_text())
        z = locked_targets(root, "train_no_leak", data.train, m2["shards"]["train_no_leak"])
        _, summary = prepare(data, z, read_pt(root / "latent_cache/latent_stats.pt"), args.workers)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
