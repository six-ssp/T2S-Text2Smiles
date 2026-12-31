"""Evaluate the selected M9-1 EMA and v5 aligner; export training/validation text only.

The corpus and both checkpoints are locked before reading held-out prompts. Pool
sizes are fixed, and every retrieval query ranks the entire corresponding panel.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

import m9_data as data
import train_align_v5 as align
import train_vae_m9 as xl
from select_stage1 import encoder
from stage2_data import atomic_save, encode, normalize, read_pt, vae
from train_align import retrieval
from t2s.utils.chemistry import smiles_to_selfies, smiles_to_inchikey

RUN = "stage9_m9_1"
CACHE = Path("latent_cache/m9_v5")
RECON = ("val_len256", "val_len384", "test_len256", "test_len384", "pcdes_570")
CACHE_INPUTS = dict(train_no_leak="paired", external="paired", val="val_len384", retention="retention_m9")
SHARD_SIZE = 8192  # multiple of the online 256-row text batch
# Published rounded percentages, not re-estimated on M9 features. See docs/RESULTS.md, M7-2.
V4_R1 = {"test_len256": (70.82, 71.40), "pcdes_583": (37.22, 40.48), "pcdes_570": (37.37, 41.05)}


def _log(**row):
    print(json.dumps(dict(run=RUN, **row), allow_nan=False), flush=True)


def _read(path):
    return json.loads(path.read_bytes())


@contextmanager
def _locks(root, folder):
    with ExitStack() as stack:
        for path in [folder / "eval.lock", *(root / "runs" / s / "train.lock" for s in (xl.RUN, align.RUN))]:
            handle = stack.enter_context(path.open("a" if path.parent == folder else "rb"))
            if os.name == "posix":
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _selection(root, smoke):
    paths = [root / "runs" / s / "metrics.json" for s in (xl.RUN, align.RUN)]
    v, a = map(_read, paths)
    if (not v["training_complete"] or not a["complete"] or a["smoke"] != smoke
            or bool(v["source"].get("synthetic")) != smoke or bool(a["provenance"].get("synthetic")) != smoke):
        raise ValueError("Incomplete or mixed production/synthetic selections")
    stats = root / xl.CACHE / "latent_stats.pt"
    if (v["winner"]["sha256"] != v["best_sha256"] or a["leaders"]["hard"]["sha256"] != a["best_sha256"]
            or any(data.sha(root / "checkpoints" / stage / "best.pt") != report["best_sha256"]
                   for stage, report in ((xl.RUN, v), (align.RUN, a))) or data.sha(stats) != v["stats_sha256"]):
        raise ValueError("Changed selected EMA, alignment or statistics")
    meta = {"paired_count": 8} if smoke else data.verify(root)
    manifest = "synthetic" if smoke else data.sha(root / xl.MANIFEST)
    if not smoke:
        source = dict(corpus_sha256=manifest, vocab_sha256=meta["sha256"][data.VOCAB])
        expected = dict(source, stage1_sha256=v["best_sha256"], stats_sha256=v["stats_sha256"])
        if (meta.get("smoke") is not False or any(v["source"][k] != h for k, h in source.items())
                or any(a["provenance"][k] != h for k, h in expected.items())
                or a["provenance"]["count"] != meta["paired_count"]):
            raise ValueError("Training reports reference different M9 inputs")
    c = a["config"]["alignment"]
    lock = dict(smoke=smoke, vae_sha256=v["best_sha256"], align_sha256=a["best_sha256"],
                stats_sha256=v["stats_sha256"], manifest_sha256=manifest,
                vae_metrics_sha256=data.sha(paths[0]), align_metrics_sha256=data.sha(paths[1]),
                text_model_name=c["text_model_name"], text_model_revision=c["text_model_revision"],
                tokenizer_sha256=a["provenance"]["tokenizer_sha256"])
    return lock, meta, v, a


def _sealed(path, value=None):
    """Publish one immutable JSON object and verify it on every reuse."""
    seal = path.with_suffix(".sha256")
    if path.exists():
        if seal.read_text().strip() != data.sha(path) or (value is not None and _read(path) != value):
            raise ValueError("Changed sealed M9 artifact: " + path.name)
    else:
        if seal.exists() or value is None:
            raise ValueError("Missing sealed M9 artifact: " + path.name)
        data.write_json(path, value)
        tmp = seal.with_suffix(".sha256.tmp")
        tmp.write_text(data.sha(path) + "\n", encoding="ascii")
        tmp.replace(seal)
    return data.sha(path)


def _synthetic():
    tok, train, val, _ = vae.tiny_data()

    def rows(smiles, source):
        return [dict(smiles=s, selfies=smiles_to_selfies(s), inchikey=smiles_to_inchikey(s),
                     source=source, text="synthetic " + s) for s in smiles]

    paired = rows([r["smiles"] for r in train], "external")
    for r in paired[:4]:
        r["source"] = "chebi"
    paired[-1]["source"] = "iupac"
    valid = rows([r["smiles"] for r in val], "chebi")
    test = rows(["CCCN", "COC", "CNC"], "chebi")
    pcdes = rows(["CCCOC", "CCOCN", "CCCSN"], "pcdes")
    splits = dict(unlabeled=paired, paired=paired, val_len256=valid[:2], val_len384=valid,
                  test_len256=test[:2], test_len384=test, pcdes_583=pcdes, pcdes_570=pcdes[::2],
                  retention_m9=rows(["CCCNF", "CCNCC"], "external"))
    return tok, lambda name: iter(splits[name])


def _subset(parent, child):
    # Use the original embeddings for both PCDes denominators, even under BF16.
    def key(row):
        return row.get("index"), row["inchikey"], row["text"]

    index = defaultdict(deque)
    for i, row in enumerate(parent):
        index[key(row)].append(i)
    try:
        return [index[key(r)].popleft() for r in child]
    except IndexError as exc:
        raise ValueError("Changed strict PCDes subset") from exc


def _assess(root, rows, tok, stats, net, model, v, a, meta):
    smoke, device, amp = model.data.smoke, model.data.device, model.data.amp
    train = {r["smiles"] for r in rows("unlabeled")}
    if len(train) != stats["count"]:
        raise ValueError("Unlabeled novelty reference does not match selected statistics")
    panels = {s: list(rows(s)) for s in (*RECON, "pcdes_583", "retention_m9")}
    if not smoke:
        deny = set(_read(root / data.RUN / "deny_keys.json")["inchikeys"])
        sizes = dict(val_len256=3274, test_len256=3273, pcdes_570=570, pcdes_583=583, retention_m9=512)
        if (any(len(panels[k]) != n for k, n in sizes.items())
                or any(len(rows_) != meta["split_counts"][k] for k, rows_ in panels.items())
                or any(r["inchikey"] not in deny for panel in panels.values() for r in panel)):
            raise ValueError("Changed M9 denominators or deny-list")
        for split in ("val", "test"):
            short, full = (panels[f"{split}_len{n}"] for n in (256, 384))
            if [r["inchikey"] for r in full if r["length"] <= 256] != [
                    r["inchikey"] for r in short]:
                raise ValueError("Changed ChEBI validation/test membership")
    strict = _subset(panels["pcdes_583"], panels["pcdes_570"])
    reconstruction, scores = {}, {}
    for name in ("val_len256", "val_len384", "test_len256", "test_len384", "pcdes_583", "pcdes_570"):
        panel = panels[name]
        ids = [torch.tensor(tok.encode(r["selfies"], max_len=net.max_len+1)) for r in panel]
        if any(len(x) > net.max_len or len(x) != r.get("length", len(x)) for x, r in zip(ids, panel)):
            raise ValueError("Evaluation target would be truncated: " + name)
        if name in RECON:
            reconstruction[name] = xl.evaluate(net, tok, panel, device, amp, train, compute_fcd=not smoke)
            result = reconstruction[name]
            result.update(exact_count=round(result["exact_match"]*len(panel)),
                          valid_count=round(result["validity"]*len(panel)))
        if name == "pcdes_570":
            text, mol = pcdes
            text, mol = text[strict], mol[strict]
        else:
            z = normalize(encode(net, ids, device, amp), stats).half()
            text, mol = align.embed_text(model, panel, projected=True), align._mol(model, z, 256)
            if name == "pcdes_583":
                pcdes = text, mol
        scores[name] = retrieval(text, mol)
        scores[name]["oov_rows"] = sum(tok.unk_id in x for x in ids)
        if not smoke and name.startswith("val_"):
            if any(a[name][k] != n for k, n in scores[name].items() if "_r@" in k):
                raise ValueError("Selected v5 validation retrieval drift")
            if name == "val_len384" and v[name]["exact_match"] != reconstruction[name]["exact_match"]:
                raise ValueError("Selected native-384 EMA reconstruction drift")
        _log(phase="scored", split=name, count=len(panel))
    return reconstruction, scores


def _order(batch):
    h = hashlib.sha256()
    for i, r in batch:
        h.update(json.dumps([i, r["source"], r.get("cid"), r["inchikey"], r["text"]],
                            separators=(",", ":"), ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def _batches(rows):
    # Every paired row goes to exactly one training partition, in original order.
    buckets = {name: [] for name in CACHE_INPUTS}
    for split in dict.fromkeys(CACHE_INPUTS.values()):
        for i, row in enumerate(rows(split)):
            if split == "paired":
                key = "train_no_leak" if row["source"] == "chebi" else "external"
            else:
                key = "val" if split == "val_len384" else "retention"
            batch = buckets[key]
            batch.append((i, row))
            if len(batch) == SHARD_SIZE:
                yield key, batch
                buckets[key] = []
    for key, batch in buckets.items():
        if batch:
            yield key, batch


@torch.inference_mode()
def _vectors(model, batch, pooled):
    tokens = model.tokenize([r for _, r in batch])
    e_text, raw = [], []
    for idx in vae.batches(range(len(batch)), 256):
        with model.data.amp():
            hidden, _ = model.text(*model.inputs(tokens, idx))
            e_text.append(model.project.encode_text(hidden).half().cpu())
            if pooled:
                raw.append(hidden.half().cpu())
    out = dict(e_text=torch.cat(e_text), row_index=torch.tensor([i for i, _ in batch], dtype=torch.int32),
               source=[r["source"] for _, r in batch])
    if pooled:
        out["pooled"] = torch.cat(raw)
    return out


def _check_shard(path, info, batch, dims):
    if info["order_sha256"] != _order(batch) or info["sha256"] != data.sha(path) or info["count"] != len(batch):
        raise ValueError("Changed cached order or shard: " + path.name)
    out = read_pt(path)
    if (set(out) != {"source", "row_index", *dims} or out["row_index"].tolist() != [i for i, _ in batch]
            or out["source"] != [r["source"] for _, r in batch]):
        raise ValueError("Changed row identities")
    for k, dim in dims.items():
        x = out[k]
        if x.shape != (len(batch), dim) or x.dtype != torch.float16 or not torch.isfinite(x).all():
            raise ValueError("Invalid FP16 text cache")
    return out


def _export(root, rows, model, weights, paired_count):
    folder = root / CACHE
    folder.mkdir(parents=True, exist_ok=True)
    final, cursor = folder / "manifest.json", folder / "progress.json"
    cfg = model.cfg["alignment"]
    if final.exists() or cursor.exists():
        meta = _read(final if final.exists() else cursor)
        if meta["weights_sha256"] != weights:
            raise ValueError("Stale M9 pooled cache")
    else:
        dims = dict(e_text=cfg["align_dim"])
        need = (paired_count+4000) * (2*(cfg["text_in_dim"]+cfg["align_dim"])+32)
        if model.data.smoke or shutil.disk_usage(root).free >= (12 << 30) + need + (128 << 20):
            dims["pooled"] = cfg["text_in_dim"]
        else:
            model.data.reserve((paired_count+4000)*(2*cfg["align_dim"]+32))
        meta = dict(weights_sha256=weights, dims=dims, dtype="float16", complete=False,
                    pooled_omitted_for_space="pooled" not in dims, splits={
                        name: dict(input=split, shards=[]) for name, split in CACHE_INPUTS.items()})
    dims = meta["dims"]
    expected = {"e_text": cfg["align_dim"]}
    if not meta["pooled_omitted_for_space"]:
        expected["pooled"] = cfg["text_in_dim"]
    if dims != expected:
        raise ValueError("Changed cache dimension")
    counts, chunks = Counter(), Counter()
    for name, batch in _batches(rows):
        shards = meta["splits"][name]["shards"]
        path = folder / name / f"{chunks[name]:05d}.pt"
        new = len(shards) == chunks[name]
        if new:
            if final.exists():
                raise ValueError("Missing shard in completed cache")
            model.data.reserve(2*len(batch)*sum(dims.values()) + (1 << 20))
            vectors = _vectors(model, batch, "pooled" in dims)
            atomic_save(vectors, path)
            shards.append(dict(file=path.name, count=len(batch), order_sha256=_order(batch),
                               sha256=data.sha(path), bytes=path.stat().st_size))
        restored = _check_shard(path, shards[chunks[name]], batch, dims)
        if new and any(not torch.equal(restored[k], vectors[k]) for k in dims):
            raise ValueError("Text export changed on disk")
        if name == "val":
            online = align.embed_text(model, [r for _, r in batch], projected=True)
            if not torch.equal(online, restored["e_text"]):
                raise ValueError("Online/cached validation embedding drift")
        counts[name] += len(batch)
        chunks[name] += 1
        if new:
            data.write_json(cursor, meta)
            _log(phase="export", split=name, count=counts[name])
    if (counts["train_no_leak"] + counts["external"] != paired_count
            or any(not counts[k] or chunks[k] != len(meta["splits"][k]["shards"]) for k in CACHE_INPUTS)):
        raise ValueError("Incomplete text cache")
    if not final.exists():
        meta.update(complete=True, counts=dict(counts), online_bit_exact_rows=counts["val"])
        data.write_json(cursor, meta)
        cursor.replace(final)
    if not meta["complete"] or meta["counts"] != dict(counts):
        raise ValueError("M9 text cache count mismatch")
    return dict(sha256=data.sha(final), counts=dict(counts), dims=dims, online_bit_exact_rows=counts["val"])


def _comparison(scores):
    return {split: {"v4_r1_percent": dict(zip(("t2m", "m2t"), rates)),
                    "delta_pp": {d: 100*scores[split][f"{d}_r@1"] - v
                                 for d, v in zip(("t2m", "m2t"), rates)}} for split, rates in V4_R1.items()}


def run(root, smoke=False):
    root = Path(root)
    if smoke:
        torch.set_num_threads(1)
        xl.run(root, True, auto_resume=True)
        align.run(root, True, auto_resume=True)
    else:
        data.space(root, .125)
    folder = root / "runs" / RUN
    folder.mkdir(parents=True, exist_ok=True)
    with _locks(root, folder):
        lock, meta, v, a = _selection(root, smoke)
        path, metrics = folder / "eval_m9_1.json", folder / "scores.json"
        selected = folder / "weights.json"
        if (path.exists() or metrics.exists()) and not selected.exists():
            raise ValueError("Missing prior evaluation lock")
        weights = _sealed(selected, lock)
        _log(phase="locked", weights_sha256=weights)
        device = torch.device("cpu" if smoke else "cuda")
        if smoke:
            tok, rows = _synthetic()
        else:
            tok = vae.MoleculeTokenizer.load(root / data.CORPUS / data.VOCAB)
            rows = lambda name: data.read_rows(root, name)
        stats = read_pt(root / xl.CACHE / "latent_stats.pt")
        if stats["stage1_sha256"] != lock["vae_sha256"] or stats["source"] != v["source"]:
            raise ValueError("Changed latent statistics lineage")
        stats["z_std"] = stats["z_std"].clamp_min(1e-3)
        model = align.load_aligner(root, device, smoke)
        if metrics.exists() or path.exists():
            _sealed(metrics)
            report = _read(metrics)
            if report["weights_sha256"] != weights:
                raise ValueError("Stale evaluation scores")
        else:
            net = encoder(tok, v["config"], device, root / "checkpoints" / xl.RUN / "best.pt")
            recon, scores = _assess(root, rows, tok, stats, net, model, v, a, meta)
            del net
            report = dict(lock, weights_sha256=weights, reconstruction=recon, retrieval=scores,
                          active_dims=stats["active_dims"], retuned=False, test_previously_seen=not smoke,
                          comparison_m7_2_v4={} if smoke else _comparison(scores))
            _sealed(metrics, report)  # A failed export should never require another held-out pass.
        cache = _export(root, rows, model, weights, meta["paired_count"])
        report.update(complete=True, text_cache=cache)
        digest = _sealed(path, report)
        _log(phase="complete", eval_sha256=digest, cache_sha256=cache["sha256"])
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test and args.work_root is None:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            run(tmp, True)
    else:
        run(args.work_root or Path(os.environ["WORK_ROOT"]), args.smoke_test)
