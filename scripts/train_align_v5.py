"""M9-1: frozen XL chemical means, pinned BiomedBERT and full-batch retrieval.

The two FP16 chemical banks live in host RAM, not on the A800 data volume.
The hard pool is selected once with the broad winner from training data only.
No test or PCDes prompts are read here; final evaluation lives in eval_m9_1.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch
from torch import nn

from cache_latents_v3 import tokenizer_hash
from m6_splits import normalize_text
from m9_backbone import FULL, LARGE, resolve
from m9_data import CORPUS, RUN as CORPUS_RUN, VOCAB, read_rows, sha as _sha, space, verify
from select_stage1 import encoder
from stage2_data import encode, fit_stats, normalize, read_pt, vae
from train_align import TinyText, retrieval
from train_align_v2 import optimizer_for
from train_align_v3 import (_checkpointing, _labels, _restore, _rng, objective,
                            selection, train_epoch)
from t2s.models import ChemTextAligner, SciBERTTextBackbone
from t2s.utils.config import enable_tf32


RUN = "stage9_align_v5"
VAE = "stage9_vae_xl"
CONFIG = vae.ROOT / "configs/m9_1.yaml"
PANELS = ("val_len256", "val_len384", "retention_m9")
BACKBONES = {LARGE: (24, 1024), FULL: (12, 768)}


def _log(**event):
    print(json.dumps(dict(run=RUN, **event), allow_nan=False), flush=True)


def configuration(root, smoke=False, config=CONFIG):
    cfg = vae.load_config(config)
    c = cfg["alignment"]
    if smoke:
        tiny = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
        for name in ("project", "data", "chem_vae", "alignment"):
            cfg[name].update(tiny[name])
        c.update(text_model_revision="synthetic", batch_size=8)
        for p in c["phases"].values():
            p.update(epochs=1, validate=[1])
    else:
        pin = resolve(root)
        c.update(pin)
        if (c["chem_in_dim"] != 2048 or c["align_dim"] != 512 or c["batch_size"] != 512
                or c["grad_accum"] != 1 or c["freeze_text_layers"] != 0):
            raise ValueError("Expected 2048->512 with a single 512-way contrastive loss")
    if list(c["phases"]) != ["broad", "hard"]:
        raise ValueError("Expected broad then hard")
    c["epochs"] = sum(p["epochs"] for p in c["phases"].values())
    return cfg


class Runtime:
    def __init__(self, root, cfg, device, smoke):
        self.root, self.cfg, self.smoke = Path(root), cfg, smoke
        self.device = torch.device(device)
        self.enabled = self.device.type == "cuda"
        self.dtype, self.scale = vae.resolve_amp_dtype(cfg["project"]["precision"], self.device)
        self.tf32 = enable_tf32(self.device)

    def amp(self):
        return torch.amp.autocast(self.device.type, dtype=self.dtype,
                                  enabled=self.enabled and self.dtype != torch.float32)

    def reserve(self, size):
        if not self.smoke and shutil.disk_usage(self.root).free < (12 << 30) + size + (128 << 20):
            raise OSError("M9 alignment would leave less than 12 GiB free")


class PinnedText(SciBERTTextBackbone):
    """Keep the historical masked-mean + pooler forward, but never resolve main."""
    def __init__(self, cfg, where):
        nn.Module.__init__(self)
        from transformers import AutoModel
        name = cfg["text_model_name"]
        if name not in BACKBONES:
            raise ValueError("Only pure BiomedBERT pretraining is permitted")
        self.backbone = AutoModel.from_pretrained(name, **where)
        self.hidden_size = int(self.backbone.config.hidden_size)
        if ((len(self.backbone.encoder.layer), self.hidden_size) != BACKBONES[name]
                or self.hidden_size != cfg["text_in_dim"]
                or not all(p.requires_grad for p in self.backbone.parameters())):
            raise ValueError("Missing or frozen BiomedBERT layers")


class AlignmentV5(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data, self.cfg = data, data.cfg
        self.limit = self.cfg["data"]["max_text_len"]
        c = self.cfg["alignment"]
        self.tokenizer = None
        if data.smoke:
            self.text = TinyText(c["text_in_dim"])
        else:
            from transformers import AutoTokenizer
            where = dict(revision=c["text_model_revision"], local_files_only=True,
                         cache_dir=str(data.root / "hf_cache/hub"))
            self.text = PinnedText(c, where)
            self.tokenizer = AutoTokenizer.from_pretrained(c["text_model_name"], **where)
            if self.tokenizer.pad_token_id != 0:
                raise ValueError("Expected BERT padding ID zero")
        self.project = ChemTextAligner(**{k: c[k] for k in (
            "chem_in_dim", "text_in_dim", "align_dim", "proj_hidden_dim", "dropout", "init_temperature")})
        self.to(data.device)

    def tokenize(self, rows):
        # Retain packed int32 IDs rather than millions of boxed Python integers.
        tokens = []
        for batch in vae.batches(rows, 4096):
            texts = [r["text"] for r in batch]
            if self.tokenizer is None:
                ids = [[b + 1 for b in s.encode()[:self.limit]] for s in texts]
            else:
                ids = self.tokenizer(texts, truncation=True, max_length=self.limit,
                                     return_attention_mask=False, return_token_type_ids=False)["input_ids"]
            tokens.extend(np.asarray(t, dtype=np.int32) for t in ids)
        return tokens

    def inputs(self, tokens, idx):
        width = min(self.limit, 8 * math.ceil(max(len(tokens[i]) for i in idx) / 8))
        padded = np.zeros((len(idx), width), dtype=np.int64)
        for j, i in enumerate(idx):
            padded[j, :len(tokens[i])] = tokens[i]
        ids = torch.from_numpy(padded).to(self.data.device)
        return ids, ids.ne(0).long()


@torch.inference_mode()
def embed_text(model, rows, batch_size=256, *, projected=False):
    """Unprojected pooled states or unit-normalized alignment features, FP16 CPU."""
    model.eval()
    tokens = model.tokenize(rows)
    out = []
    for idx in vae.batches(range(len(rows)), batch_size):
        with model.data.amp():
            pooled, _ = model.text(*model.inputs(tokens, idx))
            out.append((model.project.encode_text(pooled) if projected else pooled).half().cpu())
    return torch.cat(out)


@torch.inference_mode()
def _mol(model, z, batch_size):
    model.eval()
    out = []
    for x in vae.batches(z, batch_size):
        with model.data.amp():
            out.append(model.project.encode_chem(x.to(model.data.device, dtype=torch.float32)).half().cpu())
    return torch.cat(out)


def evaluate(model, rows, z_norm, batch_size=256):
    """Global stable rankings (never an average of minibatch retrieval scores)."""
    if len(rows) != len(z_norm) or len(rows) < 2:
        raise ValueError("Unpaired retrieval set")
    return retrieval(embed_text(model, rows, batch_size, projected=True), _mol(model, z_norm, batch_size))


def _lineage(root):
    """Recheck the corpus seal and selected upstream artifacts, even on a completed resume."""
    verify(root)
    cache = root / "latent_cache" / VAE
    source = dict(stage1_sha256=_sha(root / "checkpoints" / VAE / "best.pt"),
                  stats_sha256=_sha(cache / "latent_stats.pt"),
                  views_sha256=_sha(cache / "views.jsonl.gz"),
                  vocab_sha256=_sha(root / CORPUS / VOCAB),
                  corpus_sha256=_sha(root / CORPUS_RUN / "manifest.json"))
    report = json.loads((root / "runs" / VAE / "metrics.json").read_bytes())
    if (not report["training_complete"] or report["best_sha256"] != source["stage1_sha256"]
            or report["stats_sha256"] != source["stats_sha256"]
            or any(report["source"][k] != source[k] for k in ("corpus_sha256", "vocab_sha256", "views_sha256"))):
        raise ValueError("Changed XL EMA, statistics, views, vocabulary or corpus")
    return source


def load_aligner(root, device, smoke=False):
    root = Path(root)
    report = json.loads((root / "runs" / RUN / "metrics.json").read_bytes())
    best = root / "checkpoints" / RUN / "best.pt"
    if report["smoke"] != smoke or not report["complete"] or report["best_sha256"] != _sha(best):
        raise ValueError("Incomplete or changed alignment selection")
    state = read_pt(best)
    cfg = state["config"]
    if (cfg != report["config"] or state["extra"]["phase"] != "hard"
            or state["extra"]["provenance"] != report["provenance"]):
        raise ValueError("Alignment lineage mismatch")
    if not smoke:
        pin = resolve(root)
        if any(cfg["alignment"][k] != v for k, v in pin.items()):
            raise ValueError("Text snapshot changed")
        if any(report["provenance"][k] != v for k, v in _lineage(root).items()):
            raise ValueError("Changed upstream inputs since alignment")
    model = AlignmentV5(Runtime(root, cfg, device, smoke))
    if tokenizer_hash(model) != report["provenance"]["tokenizer_sha256"]:
        raise ValueError("Changed text vocabulary")
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


def _prepare(data):
    """Gather only the paired train rows and the three permissible validation panels."""
    root, cfg = data.root, data.cfg
    path = None
    if data.smoke:
        tok, rows, val, _ = vae.tiny_data()
        for i, r in enumerate(rows + val):
            r.update(inchikey=f"tiny{i}", text="synthetic " + r["smiles"],
                     source="chebi" if i < 4 else "pubchem")
        rows[-1]["source"] = "iupac"
        panels = dict(val_len256=val[:2], val_len384=val, retention_m9=val[1:])
        views = ((r["inchikey"], torch.tensor(tok.encode(r["views"][0]))) for r in rows)
        source = dict(synthetic=True)
    else:
        from train_vae_m9 import views as iter_views
        source = _lineage(root)
        path = root / "checkpoints" / VAE / "best.pt"
        stats = read_pt(root / "latent_cache" / VAE / "latent_stats.pt")
        if stats["stage1_sha256"] != source["stage1_sha256"]:
            raise ValueError("Latent statistics do not match selected EMA")
        stats["z_std"] = stats["z_std"].clamp_min(1e-3)
        tok = vae.MoleculeTokenizer.load(root / CORPUS / VOCAB)
        rows = list(read_rows(root, "paired"))
        deny = json.loads((root / CORPUS_RUN / "deny_keys.json").read_bytes())
        keys, blocks, cids = (set(deny[k]) for k in ("inchikeys", "connectivity", "cids"))
        if any(r["inchikey"] in keys or r["inchikey"][:14] in blocks or str(r.get("cid")) in cids
               or len(r["inchikey"]) != 27 or not r["text"].strip() for r in rows):
            raise ValueError("Leaking identity or incomplete M9 pair")
        panels = {name: list(read_rows(root, name)) for name in PANELS}
        views = iter_views(root)
    rows.sort(key=lambda r: r["source"] != "chebi")
    n = sum(r["source"] == "chebi" for r in rows)
    if not 0 < n < len(rows):
        raise ValueError("Expected both ChEBI and external pairs")
    net = encoder(tok, cfg, data.device, path)
    limit = cfg["data"]["max_mol_len"]

    def means(chunk):
        ids = [torch.tensor(tok.encode(r["selfies"], max_len=limit+1)) for r in chunk]
        if any(len(seq) > limit or len(seq) != r.get("length", len(seq)) for r, seq in zip(chunk, ids)):
            raise ValueError("Refusing a truncated chemical target")
        return encode(net, ids, data.device, data.amp)

    if data.smoke:
        stats = fit_stats(means(rows))

    def norm(mu):
        z = normalize(mu, stats).half()
        if not torch.isfinite(z).all():
            raise FloatingPointError("Nonfinite chemical targets")
        return z

    z = torch.empty((len(rows), *stats["z_mean"].shape[-2:]), dtype=torch.float16)
    for i in range(0, len(rows), 8192):
        chunk = rows[i:i+8192]
        z[i:i+len(chunk)] = norm(means(chunk))
        if i % 131072 == 0:
            _log(phase="encode", examples=i+len(chunk), total=len(rows))
    panel_z = {name: norm(means(panel)) for name, panel in panels.items()}
    # One validated randomized view per molecule is shared across all of its captions.
    first, repeats = {}, []
    for i, row in enumerate(rows):
        orig = first.setdefault(row["inchikey"], i)
        if orig != i:
            repeats.append((i, orig))
        row.pop("selfies")
    counts = torch.zeros(len(rows), dtype=torch.long)
    aug = torch.zeros_like(z)
    indices, ids = [], []
    encoded_views = 0

    def flush():
        nonlocal encoded_views
        aug[indices] = norm(encode(net, ids, data.device, data.amp))
        counts[indices] = 1
        encoded_views += len(indices)
        if encoded_views % 131072 == 0:
            _log(phase="encode_views", examples=encoded_views, unique_keys=len(first))
        indices.clear()
        ids.clear()

    for key, view in views:
        if key not in first:
            continue
        indices.append(first[key])
        ids.append(view)
        if len(ids) == 8192:
            flush()
    if ids:
        flush()
    for chunk in vae.batches(repeats, 8192):
        dest, src = map(list, zip(*chunk))
        aug[dest], counts[dest] = aug[src], counts[src]
    if not counts.any():
        raise ValueError("No usable randomized molecular views")
    source.update(view_rows=int(counts.sum()), count=len(rows),
                  sources=dict(Counter(r["source"] for r in rows)), dtype=str(data.dtype), tf32=data.tf32)
    _log(phase="prepared", **source)
    # train_align_v2.augmented tests eligibility via len(train). In v5 all
    # paired molecules, not just the ChEBI prefix, are eligible in both phases.
    cache = dict(all=z, train=z, views=aug.unsqueeze(1), counts=counts)
    return rows, n, cache, panels, panel_z, source


class Targets:
    """Full-key positives, conservative connectivity and ambiguous-caption masks."""
    def __init__(self, rows, n, z):
        self.n, self.z, self.neighbors = n, z, None
        self.keys = _labels(r["inchikey"] for r in rows)
        self.blocks = _labels(r["inchikey"][:14] for r in rows)
        texts = _labels(normalize_text(r["text"]) for r in rows)
        # Store only collisions. A set per caption would cost hundreds of MB.
        first, links = {}, {}
        keys = self.keys.tolist()
        for i, text in enumerate(texts.tolist()):
            j = first.setdefault(text, i)
            if keys[j] != keys[i]:
                links.setdefault(text, {keys[j]}).add(keys[i])
        self.conflicts = {i: links[t] for i, t in enumerate(texts.tolist()) if t in links}

    @torch.inference_mode()
    def mine(self, model, rows, depth=8):
        """Rotate broad-best prompt and structure rivals from external natural pairs."""
        chebi = {row["inchikey"] for row in rows[:self.n]}
        candidates = {}
        for i in range(self.n, len(rows)):
            if rows[i]["source"] != "iupac" and rows[i]["inchikey"] not in chebi:
                candidates.setdefault(rows[i]["inchikey"], i)
        if not candidates:
            raise ValueError("No natural external molecules for hard-negative mining")
        external = list(candidates.values())
        device = model.data.device
        # Avoid forming the entire ChEBI x external matrix or retaining token states.
        bank = torch.cat([_mol(model, self.z[idx], 1024) for idx in vae.batches(external, 8192)])
        bank = nn.functional.normalize(bank.float().to(device))
        prompts = embed_text(model, rows[:self.n], projected=True)
        structures = _mol(model, self.z[:self.n], 1024)
        neighbors = []
        keys, blocks = self.keys.tolist(), self.blocks.tolist()
        for chunk in vae.batches(range(self.n), 256):
            rankings = []
            for query in (prompts, structures):
                x = nn.functional.normalize(query[chunk.start:chunk.stop].float().to(device))
                rankings.append((x @ bank.T).topk(min(4*depth, len(bank))).indices.tolist())
            for i, a, b in zip(chunk, *rankings):
                conflicts = self.conflicts.get(i, ())
                used_blocks = {blocks[i]}
                pool = []
                for ranking in (a, b):
                    column = []
                    for j in ranking:
                        k = external[j]
                        if keys[k] not in conflicts and blocks[k] not in used_blocks:
                            column.append(k)
                            used_blocks.add(blocks[k])
                        if len(column) == depth:
                            break
                    pool.append(column or [-1])
                neighbors.append([[col[j % len(col)] for col in pool] for j in range(depth)])
        self.neighbors = torch.tensor(neighbors)
        if not (self.neighbors >= self.n).any():
            raise ValueError("Empty hard-negative bank")
        _log(phase="mined", anchors=self.n, natural_keys=len(external),
             covered=int((self.neighbors >= self.n).any(2).any(1).sum()))

    def batch(self, batch, hard_epoch=None):
        idx = torch.tensor(batch)
        keys, blocks = self.keys[idx], self.blocks[idx]
        positive = keys[:, None] == keys
        allowed = positive | (blocks[:, None] != blocks)
        for i, j in enumerate(batch):
            if j in self.conflicts:
                allowed[i] &= positive[i] | ~torch.isin(keys, torch.tensor(list(self.conflicts[j])))
        flags = dict(positive=positive, allowed=allowed)
        counts = dict(positives=int(positive.sum()), masked=int((~allowed).sum()))
        hard = None
        if hard_epoch is not None:
            # Replay rows are full in-batch positives, not hard-negative anchors.
            ids = self.neighbors[idx.clamp_max(self.n - 1), (hard_epoch-1) % self.neighbors.size(1)]
            rank = (idx[:, None] < self.n) & (ids >= self.n)
            hard = self.z[ids.clamp_min(0)]
            duplicate = torch.isin(self.keys[ids.clamp_min(0)], keys)
            flags.update(rank=rank, extend=rank & ~duplicate)
            counts.update(rank_terms=int(rank.sum()), extra_terms=int(flags["extend"].sum()))
        return flags, hard, counts


def epoch_batches(tokens, n, size, phase, replay, seed):
    """No omitted long rows, singleton negatives, or split contrastive losses."""
    rng = random.Random(seed)
    if phase == "broad":
        order = list(range(len(tokens)))
    else:
        order = list(range(n)) + rng.sample(range(n, len(tokens)), replay)
    rng.shuffle(order)
    # Choose the residual minibatch *before* length bucketing so the longest
    # natural descriptions do not always lose most of their negatives.
    tail = len(order) % size
    if 0 < tail < size // 2 and len(order) > size:
        tail += size
    remainder = []
    if tail:
        order, remainder = order[:-tail], order[-tail:]
    order.sort(key=lambda i: (len(tokens[i])-1)//16)
    batches = list(vae.batches(order, size))
    if tail:
        remainder.sort(key=lambda i: len(tokens[i]))
        batches.extend(vae.batches(remainder, size if tail <= size else (tail+1)//2))
    rng.shuffle(batches)
    return batches


@contextmanager
def _lock(folder):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "train.lock").open("a") as f:
        if os.name == "posix":
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(root, smoke=False, resume=None, auto_resume=False, *, config=CONFIG, stop_after_broad=False):
    root = Path(root)
    if not smoke:
        space(root)
    with _lock(root / "runs" / RUN):
        cfg = configuration(root, smoke, config)
        data = Runtime(root, cfg, "cpu" if smoke else "cuda", smoke)
        return _run(data, resume, auto_resume, stop_after_broad)


def _run(data, resume, auto_resume, stop_after_broad):
    cfg, root = data.cfg, data.root
    c, seed = cfg["alignment"], cfg["project"]["seed"]
    folder = root / "checkpoints" / RUN
    metrics = root / "runs" / RUN / "metrics.json"
    latest, candidate = folder / "latest.pt", folder / "candidate.pt"
    if auto_resume and metrics.exists():
        old = json.loads(metrics.read_bytes())
        if old.get("complete"):
            if (old["smoke"] != data.smoke or old["config"] != cfg or old["best_sha256"] != _sha(folder / "best.pt")
                    or old["leaders"]["broad"]["sha256"] != _sha(folder / "broad_best.pt")):
                raise ValueError("Completed v5 configuration or winner changed")
            if not data.smoke and any(old["provenance"][k] != v for k, v in _lineage(root).items()):
                raise ValueError("Completed v5 inputs changed")
            return old
    if auto_resume and latest.exists():
        resume = latest
    if not resume and any((folder / f).exists() for f in ("latest.pt", "best.pt", "broad_best.pt")):
        raise FileExistsError("Use --auto-resume; refusing to overwrite an existing M9 alignment")
    data.reserve(0)
    started = time.monotonic()
    vae.set_seed(seed)
    rows, n, cache, panels, panel_z, source = _prepare(data)
    if data.enabled:
        torch.cuda.empty_cache()
    vae.set_seed(seed)
    model = AlignmentV5(data)
    payload = sum(p.numel() * p.element_size() for p in model.parameters())
    data.reserve(3 * payload)
    source.update(tokenizer_sha256=tokenizer_hash(model), text_model_name=c["text_model_name"],
                  text_model_revision=c["text_model_revision"])
    tokens = model.tokenize(rows)
    source["text_at_limit"] = sum(len(t) == model.limit for t in tokens)
    cache["targets"] = targets = Targets(rows, n, cache["all"])
    f = c.get("replay_fraction", .15)
    replay = round(n*f/(1-f))
    if not 0 < replay <= len(rows)-n:
        raise ValueError("Not enough external pairs for replay")
    prep_seconds = time.monotonic()-started
    _log(phase="init", parameters=payload//4, chebi=n, replay=replay, prep_seconds=prep_seconds, **source)
    history, leaders, step, partial, elapsed = [], {}, 0, {}, 0.
    checkpointed = c.get("gradient_checkpointing", False)
    state = read_pt(resume) if resume else None
    if state:
        extra = state["extra"]
        if state["config"] != cfg or extra["provenance"] != source:
            raise ValueError("Resume configuration or M9 lineage changed")
        history, leaders, step = extra["history"], extra["leaders"], state["global_step"]
        elapsed, partial = extra["elapsed"], extra["partial"]
        checkpointed = extra["gradient_checkpointing"]
        targets.neighbors = extra["neighbors"]
        if (len(history) != state["epoch"] or (not partial and history[-1]["global_step"] != step)
                or (extra["phase"] == "hard" and targets.neighbors is None)):
            raise ValueError("Inconsistent v5 resume state")
        _log(phase="resume", epoch=len(history), global_step=step)
        del extra
    if checkpointed:
        _checkpointing(model)
    start = time.monotonic() - elapsed

    def path(p):
        return folder / ("broad_best.pt" if p == "broad" else "best.pt")

    # A disconnect between saving latest and promoting candidate is recoverable.
    for name, winner in leaders.items():
        dest = path(name)
        if not dest.exists() or winner["sha256"] != _sha(dest):
            if not candidate.exists() or winner["sha256"] != _sha(candidate):
                raise ValueError("Missing or changed v5 phase winner")
            candidate.replace(dest)

    def report(**updates):
        best = leaders.get("hard", {})
        result = dict(run=RUN, smoke=data.smoke, complete=False, config=cfg, history=history, leaders=leaders,
                      global_step=step, best_epoch=best.get("epoch"), best_metric=best.get("score"),
                      elapsed=time.monotonic()-start, preparation_seconds=prep_seconds, provenance=source,
                      peak_vram_mb=max((r["peak_vram_mb"] for r in history), default=0))
        result.update(updates)
        vae.write_json(metrics, result)
        return result

    def progress(**event):
        progress_row = dict(phase=phase, epoch=epoch, phase_epoch=local, **event)
        _log(**progress_row)
        report(progress=progress_row, global_step=event["global_step"])

    def checkpoint(current, enabled, cursor):
        data.reserve(payload * 3)  # model + two AdamW moments, while old latest still exists
        extra = dict(provenance=source, phase=phase, history=history, leaders=leaders, partial=cursor,
                     rng=_rng(data.enabled), elapsed=time.monotonic()-start, gradient_checkpointing=enabled,
                     neighbors=targets.neighbors)
        vae.save_checkpoint(latest, model, *optim, epoch=len(history), global_step=current, config=cfg,
                            best_metric=leaders.get(phase, {}).get("score"), extra=extra)

    first = 1
    for phase, params in c["phases"].items():
        end = first + params["epochs"] - 1
        if len(history) >= end:
            first = end + 1
            continue
        broad = phase == "broad"
        count = math.ceil((len(rows) if broad else n + replay) / c["batch_size"])
        optim = optimizer_for(model, data, phase, count)
        if state and state["extra"]["phase"] == phase:
            model.load_state_dict(state["model"])
            for obj, key in zip(optim, ("optimizer", "scheduler", "scaler")):
                obj.load_state_dict(state[key])
            _restore(state["extra"]["rng"])
        elif not broad:
            model.load_state_dict(read_pt(path("broad"))["model"])
            targets.mine(model, rows)
        state = None
        for epoch in range(len(history)+1, end+1):
            local = epoch - first + 1
            batches = epoch_batches(tokens, n, c["batch_size"], phase, replay, seed+epoch)
            if not partial:
                vae.set_seed(seed+epoch)
            elif not 0 < partial["cursor"] < len(batches):
                raise ValueError("Invalid v5 resume cursor")
            # Shared v3 step: full multi-positive InfoNCE + local margin ranking,
            # dynamic checkpointing on peak/OOM with RNG replay, no loss splitting.
            row = train_epoch(data, model, cache, batches, tokens, phase, local, step,
                              optim, checkpointed, partial, checkpoint, progress=progress)
            partial = {}
            step, checkpointed = row["global_step"], row["gradient_checkpointing"]
            row.update(epoch=epoch, replay_rows=0 if broad else replay, min_batch=min(map(len, batches)),
                       full_batches=sum(len(batch) == c["batch_size"] for batch in batches))
            if not broad:
                row["replay_sources"] = dict(Counter(rows[i]["source"] for batch in batches for i in batch if i >= n))
            improved = False
            if local in params["validate"]:
                for name in PANELS:
                    row[name] = evaluate(model, panels[name], panel_z[name])
                score = selection(row["val_len384"])[0]  # Only mean R@1; ties keep earlier winner.
                row.update(selection_score=score)
                improved = phase not in leaders or score > leaders[phase]["score"]
                if improved:
                    data.reserve(payload * 4)
                    vae.save_checkpoint(candidate, model, epoch=epoch, global_step=step, best_metric=score,
                                        config=cfg, extra=dict(provenance=source, phase=phase))
                    leaders[phase] = dict(epoch=epoch, phase_epoch=local, score=score, sha256=_sha(candidate))
            history.append(row)
            checkpoint(step, checkpointed, {})
            if improved:
                candidate.replace(path(phase))
            _log(**row)
            result = report()
        del optim
        if broad and stop_after_broad:
            return result
        first = end + 1
    winner = leaders["hard"]
    model.load_state_dict(read_pt(path("hard"))["model"])
    scores = {name: evaluate(model, panels[name], panel_z[name]) for name in PANELS}
    if any(history[winner["epoch"]-1][name] != scores[name] for name in PANELS):
        raise ValueError("Selected v5 retrieval replay mismatch")
    _log(phase="complete", winner=winner, **scores)
    return report(complete=True, best_sha256=winner["sha256"], **scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test and not args.work_root:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            assert run(tmp, True, config=args.config, stop_after_broad=True)["global_step"] == 1
            assert run(tmp, True, config=args.config, auto_resume=True)["global_step"] == 2
        return
    root = args.work_root or Path(os.environ["WORK_ROOT"])
    run(root, args.smoke_test, args.resume, args.auto_resume, config=args.config)


if __name__ == "__main__":
    main()
