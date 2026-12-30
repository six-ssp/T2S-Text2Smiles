"""Mine typed RDKit edits and exact ChEBI train_no_D neighbours; never query held-out rows."""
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
import time

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdCIPLabeler, rdMolDescriptors
import selfies as sf

from m5_negatives import MORGAN, selfies_to_canonical_smiles

FAMILIES = ("chain", "stereo", "position", "element")
CACHE = "m6_negatives.pt"
HALOGENS = (9, 17, 35)
FLIP = {"R": "S", "S": "R", "r": "s", "s": "r", "Z": "E", "E": "Z"}


def elements(mol):
    counts = Counter(a.GetAtomicNum() for a in mol.GetAtoms())
    counts[1] += sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    return counts


def connectivity(mol):
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    return Chem.MolToSmiles(copy)


def _alkyl(a):
    return (a.GetAtomicNum() == 6 and not a.IsInRing() and not a.GetFormalCharge()
            and a.GetHybridization() == Chem.HybridizationType.SP3
            and not a.GetIsotope() and not a.GetNumRadicalElectrons())


def longest_chain(mol):
    """Diameter in atoms of the longest acyclic saturated carbon component."""
    remaining = {a.GetIdx() for a in mol.GetAtoms() if _alkyl(a)}
    diameter = 0

    def visit(i):
        nonlocal diameter
        remaining.remove(i)
        arms = [visit(a.GetIdx()) for a in mol.GetAtomWithIdx(i).GetNeighbors()
                if a.GetIdx() in remaining]
        arms.sort(reverse=True)
        diameter = max(diameter, 1 + sum(arms[:2]))
        return 1 + (arms[0] if arms else 0)

    while remaining:
        visit(next(iter(remaining)))
    return diameter


def stereo_sites(mol, order=None):
    """Assigned CIP labels keyed by source atom(s), not SMILES text or neighbour order."""
    ids = order if order is not None else range(mol.GetNumAtoms())
    rdCIPLabeler.AssignCIPLabels(mol, maxRecursiveIterations=250000)
    sites = {(ids[i],): label for i, label in Chem.FindMolChiralCenters(
        mol, includeUnassigned=True, useLegacyImplementation=False)}
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and b.HasProp("_CIPCode"):
            site = tuple(sorted((ids[b.GetBeginAtomIdx()], ids[b.GetEndAtomIdx()])))
            sites[site] = b.GetProp("_CIPCode")
    return sites


def _ring_edits(mol):
    """Move a side group or swap two distinct attachment bonds on one ring."""
    for ring in mol.GetRingInfo().AtomRings():
        attachments, free = [], []
        for i in ring:
            a = mol.GetAtomWithIdx(i)
            if a.GetChiralTag() or a.GetAtomicNum() != 6 or a.GetFormalCharge():
                continue
            if a.GetNumImplicitHs():
                free.append(i)
            for b in a.GetBonds():
                j = b.GetOtherAtomIdx(i)
                if (not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
                        and not mol.GetAtomWithIdx(j).GetChiralTag() and not b.GetBondDir()):
                    attachments.append((i, j))
        for t, (i, j) in enumerate(attachments):
            for k in free:
                if k != i:
                    yield (i, j, k, None)
            for k, other in attachments[:t]:
                if k != i:
                    yield (i, j, k, other)


def proposals(mol, sites):
    """Enumerate source-atom edits without yet constructing any product molecules."""
    choices = {family: [] for family in FAMILIES}
    choices["stereo"] = [site for site, code in sites.items() if code in FLIP]
    choices["position"] = list(_ring_edits(mol))
    for a in mol.GetAtoms():
        i, z = a.GetIdx(), a.GetAtomicNum()
        if a.GetIsotope() or a.GetFormalCharge() or a.GetNumRadicalElectrons():
            continue
        if (_alkyl(a) and a.GetDegree() == 1 and a.GetNumImplicitHs() == 3
                and _alkyl(a.GetNeighbors()[0]) and a.GetNeighbors()[0].GetDegree() <= 2):
            choices["chain"].extend([(1, i), (2, i)])
            # A cut must leave an ordinary sp3 carbon that can recover an implicit H.
            prev, curr = i, a.GetNeighbors()[0]
            if curr.GetNumImplicitHs() >= 2:
                choices["chain"].append((-1, i))
                rest = [u for u in curr.GetNeighbors() if u.GetIdx() != prev]
                if (curr.GetNumImplicitHs() == 2 and len(rest) == 1 and _alkyl(rest[0])
                        and rest[0].GetNumImplicitHs() >= 2):
                    choices["chain"].append((-2, i, curr.GetIdx()))
        if z in HALOGENS and a.GetDegree() == 1:
            choices["element"].extend((i, z, other) for other in HALOGENS if other != z)
        if a.GetIsAromatic() and a.GetDegree() == 2 and (z, a.GetTotalNumHs()) in ((6, 1), (7, 0)):
            choices["element"].append((i, z, 13-z))
    return choices


def _edit(mol, family, spec):
    out = Chem.RWMol(mol)
    origin = list(range(mol.GetNumAtoms()))
    if family == "chain":
        delta, i, *_ = spec
        for _ in range(delta):
            j = out.AddAtom(Chem.Atom(6))
            origin.append(j)
            out.AddBond(i, j, Chem.BondType.SINGLE)
            i = j
        if delta < 0:
            for idx in sorted(spec[1:], reverse=True):
                out.RemoveAtom(idx)
                origin.pop(idx)
    elif family == "stereo":
        if len(spec) == 1:
            out.GetAtomWithIdx(spec[0]).InvertChirality()
        else:
            bond = out.GetBondBetweenAtoms(*spec)
            toggle = {Chem.BondStereo.STEREOCIS: Chem.BondStereo.STEREOTRANS,
                      Chem.BondStereo.STEREOTRANS: Chem.BondStereo.STEREOCIS,
                      Chem.BondStereo.STEREOE: Chem.BondStereo.STEREOZ,
                      Chem.BondStereo.STEREOZ: Chem.BondStereo.STEREOE}
            if len(bond.GetStereoAtoms()) != 2:
                raise ValueError("Unassigned double bond")
            bond.SetStereo(toggle[bond.GetStereo()])
            Chem.SetDoubleBondNeighborDirections(out)
    elif family == "position":
        i, j, k, other = spec
        out.RemoveBond(i, j)
        if other is not None:
            out.RemoveBond(k, other)
            out.AddBond(i, other, Chem.BondType.SINGLE)
        out.AddBond(k, j, Chem.BondType.SINGLE)
    elif family == "element":
        i, _, z = spec
        atom = out.GetAtomWithIdx(i)
        atom.SetAtomicNum(z)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
    else:
        raise ValueError("Unknown edit")
    Chem.SanitizeMol(out)
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    smiles = Chem.MolToSmiles(out)
    # Canonical serialization permutes atoms. Transport source IDs separately so
    # atom-map numbers never alter symmetry perception or CIP priority.
    order = [origin[i] for i in json.loads(out.GetProp("_smilesAtomOutputOrder"))]
    product = Chem.MolFromSmiles(smiles)
    if not product or product.GetNumAtoms() != len(order) or Chem.MolToSmiles(product) != smiles:
        raise ValueError("Canonical reparse failed")
    return product, smiles, order


def _verify(mol, sites, product, order, family, spec):
    if (Chem.GetFormalCharge(mol) != Chem.GetFormalCharge(product)
            or len(Chem.GetMolFrags(mol)) != len(Chem.GetMolFrags(product))
            or mol.GetRingInfo().NumRings() != product.GetRingInfo().NumRings()
            or any(a.GetNumRadicalElectrons() for a in product.GetAtoms())):
        return False
    expected = elements(mol)
    if family == "chain":
        delta = spec[0]
        if longest_chain(product) - longest_chain(mol) != delta:
            return False
        expected[6] += delta
        expected[1] += 2*delta
    elif family == "element":
        _, old, new = spec
        expected[old] -= 1
        expected[new] += 1
        if old in (6, 7):
            expected[1] += 1 if new == 6 else -1
    else:
        if rdMolDescriptors.CalcMolFormula(product) != rdMolDescriptors.CalcMolFormula(mol):
            return False
        if (connectivity(product) == connectivity(mol)) != (family == "stereo"):
            return False
    if +expected != +elements(product):
        return False
    after = stereo_sites(product, order)
    if family == "stereo":
        changed = dict(sites)
        changed[spec] = FLIP[sites[spec]]
        return changed == after
    # Conservative: also skip priority changes, even if the local tag survived.
    def assigned(items):
        return {k: v for k, v in items.items() if v != "?"}
    return assigned(after) == assigned(sites)


def mine(mol, tok, limit, blocked, seed, attempts=24):
    """Seeded cyclic family order; at most one accepted variant in each family."""
    rng = random.Random(seed)
    start = rng.randrange(len(FAMILIES))
    order = FAMILIES[start:] + FAMILIES[:start]
    own = Chem.MolToInchiKey(mol)
    fp = MORGAN.GetFingerprint(mol)
    try:
        sites = stereo_sites(mol)
    except (ValueError, RuntimeError, OverflowError):
        # No graph edit is safe if this source's CIP audit cannot complete.
        # Its checked key and fingerprint still permit the two-real fallback.
        return [], Counter(source_stereo_failure=1)
    options = proposals(mol, sites)
    for choices in options.values():
        rng.shuffle(choices)
    accepted, counts = [], Counter()
    seen = {own}
    for _ in range(min(attempts, 24)):
        family = next((f for f in order if options[f]), None)
        if not family:
            break
        n = order.index(family) + 1
        order = order[n:] + order[:n]
        spec = options[family].pop()
        counts[family + ":attempts"] += 1
        try:
            product, smiles, mapping = _edit(mol, family, spec)
            if not _verify(mol, sites, product, mapping, family, spec):
                counts[family + ":invariant"] += 1
                continue
            key = Chem.MolToInchiKey(product)
            if not key or key in seen or key in blocked:
                counts[family + ":key"] += 1
                continue
            text = sf.encoder(smiles)
            tokens = tok.tokenize(text)
            if len(tokens)+2 > limit:
                counts[family + ":length"] += 1
                continue
            if "".join(tokens) != text or any(t not in tok.token_to_id for t in tokens):
                counts[family + ":vocab"] += 1
                continue
            if selfies_to_canonical_smiles(text) != smiles:
                counts[family + ":round_trip"] += 1
                continue
        except (ValueError, RuntimeError, IndexError, OverflowError, KeyError, sf.EncoderError):
            counts[family + ":invalid"] += 1
            continue
        accepted.append(dict(family=family, edit=spec, smiles=smiles, selfies=text, inchikey=key,
                             similarity=DataStructs.TanimotoSimilarity(fp, MORGAN.GetFingerprint(product))))
        seen.add(key)
        options[family].clear()
        if len(accepted) == 2:
            break
    return accepted, counts


def descriptors(mol):
    return (DataStructs.BitVectToBinaryText(MORGAN.GetFingerprint(mol)),
            connectivity(mol), rdMolDescriptors.CalcMolFormula(mol),
            Chem.GetFormalCharge(mol), elements(mol))


def nearest(descr, keys, device, k=8, chunk=512):
    """Reserve at most the last slot for the best isomer, else adjacent composition.

    Ranking is Morgan Tanimoto, then full key and source row. Keep distinct keys,
    including where several captions share one identity. No N×N persistent matrix.
    """
    import torch

    n, unique = len(keys), len(set(keys))
    if not (n == len(descr) and 1 <= k < unique and all(keys)):
        raise ValueError("Not enough distinct training keys")
    packed, graph, formula, charge, counts = zip(*descr)
    bits = np.frombuffer(b"".join(packed), dtype=np.uint8).reshape(n, 256)
    # At most 2048 binary products: intersections are exact even on FP16 T4.
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    x = torch.from_numpy(np.unpackbits(bits, axis=1)).to(device=device, dtype=dtype)
    size = x.sum(1, dtype=torch.float32)
    if size.min() <= 0:
        raise ValueError("Empty fingerprint")

    def codes(values):
        ids = {v: i for i, v in enumerate(dict.fromkeys(values))}
        return torch.tensor([ids[v] for v in values], device=device)

    labels, conn, forms, charges = map(codes, (keys, graph, formula, charge))
    atoms = sorted({a for c in counts for a in c if a > 1})
    heavy = torch.tensor([[c[a] for a in atoms] for c in counts], dtype=torch.float32, device=device)
    perm = torch.tensor(sorted(range(n), key=keys.__getitem__), device=device)
    ordered = x[perm].T.contiguous()
    indices, scores, profile = [], [], Counter()
    inverse = perm.argsort()
    for start in range(0, n, chunk):
        sl = slice(start, start+chunk)
        inter = (x[sl] @ ordered).float()
        sim = inter / (size[sl, None] + size[perm] - inter)
        sim.masked_fill_(labels[sl, None] == labels[perm], -1.)
        same = (forms[sl, None] == forms[perm]) & (conn[sl, None] != conn[perm])
        dist = torch.cdist(heavy[sl], heavy[perm], p=1)
        adjacent = (dist >= 1) & (dist <= 2) & (charges[sl, None] == charges[perm])
        si, ii = sim.masked_fill(~same, -1.).max(dim=1)
        sa, ia = sim.masked_fill(~adjacent, -1.).max(dim=1)
        preferred = torch.where(si >= 0, perm[ii], torch.where(sa >= 0, perm[ia], -1))
        profile["isomer"] += int((si >= 0).sum())
        profile["adjacent"] += int(((si < 0) & (sa >= 0)).sum())
        # Stable over columns already sorted by key and original index.
        top = sim.argsort(dim=1, descending=True, stable=True)[:, :k+n-unique]
        selected = []
        for ranked, special in zip(perm[top].tolist(), preferred.tolist()):
            picked = {}
            for j in ranked:
                picked.setdefault(keys[j], j)
                if len(picked) == k:
                    break
            if special >= 0 and special not in picked.values():
                if keys[special] not in picked:
                    picked.popitem()
                picked[keys[special]] = special
                profile["reserved"] += 1
            selected.append(list(picked.values()))
        idx = torch.tensor(selected, device=device)
        indices.append(idx.cpu())
        scores.append(sim.gather(1, inverse[idx]).cpu())
    return torch.cat(indices), torch.cat(scores), dict(profile)


def _init(*args):
    global _settings
    _settings = args


def _worker(item):
    i, smiles, key = item
    tok, limit, blocked, seed = _settings
    mol = Chem.MolFromSmiles(smiles)
    if not mol or Chem.MolToInchiKey(mol) != key:
        raise ValueError(f"ChEBI training identity mismatch at {i}")
    desc = descriptors(mol)
    variants, counts = mine(mol, tok, limit, blocked, seed+i)
    return desc, variants, counts


def _build(data, rows, keys, blocked, stats, source, workers):
    import torch
    from stage2_data import encode, normalize, vae

    started = time.monotonic()
    args = data.tok, data.limit, blocked, source["seed"]
    items = [(i, row["smiles"], keys[i]) for i, row in enumerate(rows)]
    results = []
    if workers == 1:
        _init(*args)
        results = list(map(_worker, items))
    else:
        with get_context("spawn").Pool(workers, _init, args) as pool:
            for result in pool.imap(_worker, items, chunksize=16):
                results.append(result)
                if len(results) % 1000 == 0:
                    print(f"Typed edits {len(results)}/{len(rows)} "
                          f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    desc, groups, counters = zip(*results)
    reason = Counter()
    for counter in counters:
        reason.update(counter)
    edits = [v for group in groups for v in group]
    for i, variant in enumerate(edits):
        variant["z_idx"] = i
    mutants = {r["inchikey"] for r in edits}
    overlap = len(mutants & blocked)
    if overlap or any(len(g) > 2 or len({r["family"] for r in g}) != len(g)
                      or len({r["inchikey"] for r in g}) != len(g) for g in groups):
        raise ValueError("Duplicate or leaking mutant")
    k = min(8, len(set(keys))-1) if data.smoke else 8
    idx, sims, profile = nearest(desc, keys, data.device, k=k)
    if (k < 2 or (sims < 0).any()
            or any(len({keys[i], *(keys[j] for j in js)}) != k+1 for i, js in enumerate(idx.tolist()))):
        raise ValueError("Repeated training neighbour identity")
    if edits:
        samples, _ = vae.encode_rows(data.tok, edits, [], data.limit)
        if len(samples) != len(edits):
            raise ValueError("Unexpected M1 token overflow")
        mu = encode(data.model(), [t for t, _ in samples], data.device, data.amp)
        z = normalize(mu, stats).half()
    else:
        z = torch.empty((0, *stats["z_mean"].shape[-2:]), dtype=torch.float16)
    if not torch.isfinite(z).all():
        raise FloatingPointError("Nonfinite mutant latents")
    accepted = {family: sum(e["family"] == family for e in edits) for family in FAMILIES}
    mean = {f: sum(e["similarity"] for e in edits if e["family"] == f)/n if n else None
            for f, n in accepted.items()}
    summary = dict(source=source, count=len(keys), variants=len(edits), shape=list(z.shape),
                   distinct_mutants=len(mutants), overlap=overlap, accepted=accepted,
                   attempts_and_rejections=dict(reason), mean_tanimoto=mean,
                   anchors_by_variants={str(i): sum(len(g) == i for g in groups) for i in range(3)},
                   chain_delta=dict(Counter(str(e["edit"][0]) for e in edits if e["family"] == "chain")),
                   stereo_sites=dict(Counter("tetra" if len(e["edit"]) == 1 else "double"
                                             for e in edits if e["family"] == "stereo")),
                   neighbors=profile, nearest_mean_tanimoto=sims[:, 0].double().mean().item(),
                   seconds=time.monotonic()-started)
    return dict(nearest=idx, similarities=sims, connectivity=[d[1] for d in desc],
                variants=list(groups), z_norm=z, summary=summary)


def _digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def prepare(data, rows, stats, workers=None):
    """Return the hash-bound CPU cache and its compact coverage manifest."""
    import torch
    from stage2_data import atomic_save, read_pt, vae

    if data.smoke:
        def key(r):
            return Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"]))
        keys = list(map(key, rows))
        blocked = set(keys) | set(map(key, data.val)) | getattr(data, "blocked", set())
    else:
        if (len(rows) != 23967 or data.limit != 256 or data.lock["name"] != "best_a.pt"
                or [r["inchikey"] for r in rows] != [r["inchikey"] for r in data.train]
                or any(not torch.equal(stats[k], data.stats[k]) for k in ("z_mean", "z_std"))):
            raise ValueError("Expected M6 train_no_D in order and locked M1 statistics")
        keys, blocked = [r["inchikey"] for r in rows], data.blocked
        if not set(keys) <= blocked:
            raise ValueError("Missing positives in blocklist")
    source = dict(version=1, seed=data.cfg["project"]["seed"], limit=data.limit,
                  rdkit=rdBase.rdkitVersion, selfies=version("selfies"),
                  splits_sha256=getattr(data, "splits_sha256", "smoke"),
                  stage1_sha256=data.lock["sha256"], vocab_sha256=_digest(data.tok.token_to_id),
                  blocked_sha256=_digest(sorted(blocked)),
                  order_sha256=_digest([(r["cid"], k) for r, k in zip(rows, keys)]),
                  stats_tensor_sha256=hashlib.sha256(torch.stack(
                      [stats[k] for k in ("z_mean", "z_std")]).numpy()).hexdigest())
    path = data.root / "data/m6" / CACHE
    manifest = path.with_suffix(".json")
    if not manifest.exists():
        workers = workers or (1 if data.smoke else min(4, os.cpu_count() or 1))
        result = _build(data, rows, keys, blocked, stats, source, workers)
        atomic_save(result, path)
        vae.write_json(manifest, dict(result["summary"], sha256=vae.digest(path)))
    meta = json.loads(manifest.read_text(encoding="utf8"))
    if meta["source"] != source or not path.exists() or vae.digest(path) != meta["sha256"]:
        raise ValueError("Stale or corrupt M6 negatives")
    saved = read_pt(path)
    z = saved["z_norm"]
    if (meta != dict(saved["summary"], sha256=meta["sha256"]) or meta["overlap"]
            or z.shape != (meta["variants"], *stats["z_mean"].shape[-2:])
            or z.dtype != torch.float16 or not torch.isfinite(z).all()):
        raise ValueError("M6 negatives cache mismatch")
    return saved, meta


def main():
    import torch
    from stage2_data import ChemicalData, vae

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
            data = ChemicalData(Path(tmp), cfg, True)
            stats = data.prepare()["stats"]
            cache, summary = prepare(data, data.train, stats, args.workers)
            replay, _ = prepare(data, data.train, stats)
            assert summary["variants"] > 0 and torch.equal(cache["z_norm"], replay["z_norm"])
    else:
        from m6_splits import M6Data
        root = Path(os.environ["WORK_ROOT"]).resolve()
        if Path("/content") not in root.parents:
            parser.error("Full preparation is Colab-only")
        cfg = vae.load_config(vae.ROOT / "configs/default_t4.yaml")
        data = M6Data(root, cfg, False)
        _, summary = prepare(data, data.train, data.stats, args.workers)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
