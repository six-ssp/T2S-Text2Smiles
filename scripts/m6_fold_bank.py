"""M6 out-of-sample mining. No reference inputs or reference-based beam pruning."""
import argparse
from functools import partial
import gc
import hashlib
import json
import os
import shutil
import time

import torch
from torch.nn import functional as F

from stage2_data import atomic_save
from stage3 import emit, read_pt, vae
from t2s.utils.chemistry import smiles_to_selfies

TEACHER = "broad_ep3_ema.pt"
BANK = "fold_d_beams.pt"
LOCK = "fold_d_seal.json"


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def headroom(data, phase):
    if not data.smoke:
        free = shutil.disk_usage(data.root).free / 2**30
        if free < 7:
            raise OSError(f"Insufficient space ({free:.2f} GiB free) for {phase}")
        return free


def _publish(path, expected):
    """Only finalize an anchored pending object, never replace a published one."""
    pending = path.with_suffix(".pending.pt")
    if path.exists():
        if vae.digest(path) != expected:
            raise ValueError(f"Changed sealed {path.name}")
    elif pending.exists() and vae.digest(pending) == expected:
        os.replace(pending, path)
    else:
        raise ValueError(f"Missing sealed {path.name}")


def _identity(h, teacher_sha256):
    rows = h.data.rows["fold_d"]
    return dict(split="fold_d", teacher_sha256=teacher_sha256, count=len(rows),
                ids_sha256=digest_json([(r["source"], r["cid"]) for r in rows]),
                config_sha256=digest_json(h.data.cfg), source=h.source,
                beam_size=h.c["beam_size"], length_penalty=h.c["length_penalty"],
                broad_epoch=h.c["fold_admission_epoch"] - 1)


def check_seal(h, teacher_sha256, expected):
    """Require BOTH file hashes, the independently committed lock and source/order."""
    _publish(h.save / TEACHER, teacher_sha256)
    lock = json.loads(h.report.with_name(LOCK).read_text())
    if lock != expected or lock["identity"] != _identity(h, teacher_sha256):
        raise ValueError("Changed Fold D seal")
    _publish(h.report.with_name(BANK), lock["bank_sha256"])
    return lock


def _usable(tok, limit, smiles):
    # Identical eligibility to eval_onmanifold_rerank.reencode. No truncation.
    sf = smiles_to_selfies(smiles)
    if not sf:
        return False
    tokens = tok.tokenize(sf)
    return len(tokens) + 2 <= limit and all(t in tok.token_to_id for t in tokens)


def _decode_row(tok, limit, sequences):
    """CPU worker equivalent of Hybrid.smiles + _usable; no model or reference arguments."""
    row, usable = [], {}
    for seq in sequences:
        sf = tok.decode(seq)
        smiles = "" if "<unk>" in sf else vae.selfies_to_canonical_smiles(sf) or ""
        row.append(smiles)
        if smiles and smiles not in usable:
            usable[smiles] = _usable(tok, limit, smiles)
    return row, usable


def _check(bank, n, beam, alpha):
    rows = bank["groups"]
    if len(rows) != n or any(len(row) != beam for row in rows):
        raise ValueError("Incomplete beam bank")
    for key in ("raw_logp", "logp", "lengths", "valid", "scorable"):
        if bank[key].shape != (n, beam):
            raise ValueError(f"Incomplete bank field: {key}")
    norm = bank["raw_logp"] / bank["lengths"].float().pow(alpha)
    if (not torch.isfinite(norm).all() or not torch.allclose(norm, bank["logp"], atol=1e-5)
            or (bank["logp"][:, 1:] > bank["logp"][:, :-1]).any()
            or (bank["scorable"] & ~bank["valid"]).any()):
        raise ValueError("Invalid beam ordering, scores or masks")


@torch.no_grad()
def generate_bank(h, model, ds, count, *, beam=10, drop=False, progress=None, identity=None,
                  workers=None, slots=320):
    """Incremental KV decode. Only text length influences batching; restore row order.

    For long runs, publish hashed, completed chunks before advancing the cursor.
    Orphaned chunks not pointed to by the atomic progress index are never trusted.
    """
    if model.training or not 0 < count <= len(ds["tokens"]):
        raise ValueError("Expected eval mode and nonempty input")
    if identity and identity.get("width", identity.get("beam_size", beam)) != beam:
        raise ValueError("Beam width disagrees with requested bank identity")
    tok = h.data.tok
    order = sorted(range(count), key=lambda i: len(ds["tokens"][i]))
    alpha, limit = h.c["length_penalty"], h.c["max_mol_len"]
    setup = dict(identity=identity, order_sha256=digest_json(order), beam=beam, count=count, drop=drop)
    # Bound the number of live KV slots, including for the independent B16 search.
    if slots < 10:
        raise ValueError("Expected at least ten KV slots")
    if slots != 320:
        setup["slots"] = slots  # retain byte-compatible default M6-1 progress metadata
    batch = min(slots // 10, max(1, slots // beam)) if beam > 1 else 128
    state = dict(setup=setup, parts=[], seconds=0., retries=0, batch=batch)
    if progress is not None:
        if not identity:
            raise ValueError("Score shards require immutable source identity")
        if progress.exists():
            state = json.loads(progress.read_text())
            if state["setup"] != setup:
                raise ValueError("Stale beam progress")

    def path(i):
        return progress.with_name(f"{progress.stem}_{i}.pt")

    start = time.monotonic() - state["seconds"]
    chunks = []
    usable = {"": False}
    for part, begin in enumerate(range(0, count, 256)):
        end = min(begin + 256, count)
        if part < len(state["parts"]):
            ref = state["parts"][part]
            if ref != dict(begin=begin, end=end, sha256=vae.digest(path(part))):
                raise ValueError("Changed beam partial")
            chunks.append(read_pt(path(part)))
            continue
        cursor, rows, fields = begin, [], {}
        while cursor < end:
            idx = order[cursor:min(end, cursor + state["batch"])]
            try:
                with h.data.amp():
                    seq, lp, trace = model.decode_beam(
                        *h.inputs(ds, idx, drop), tok.bos_id, tok.eos_id, beam_size=beam,
                        length_penalty=alpha, return_trace=True)
            except torch.cuda.OutOfMemoryError:
                if state["batch"] <= 1:
                    raise
                state["batch"] //= 2
                state["retries"] += 1
                seq = None
            if seq is None:
                gc.collect()
                torch.cuda.empty_cache()
                continue
            if not torch.isfinite(lp).all():
                raise FloatingPointError("Nonfinite beam score")
            parents = trace["parents"].cpu().short()
            trace["parents"] = F.pad(parents, (0, limit - 1 - parents.size(2)), value=-1)
            for key, value in dict(trace, logp=lp).items():
                fields.setdefault(key, []).append(value.cpu())
            if workers is None:
                rows.extend([[h.smiles(s) for s in row] for row in seq.tolist()])
            else:
                # Ordered map; only Python IDs + tokenizer cross the process boundary.
                for row, eligibility in workers.map(partial(_decode_row, tok, limit), seq.tolist()):
                    rows.append(row)
                    usable.update(eligibility)
            del seq, lp, trace
            cursor += len(idx)
        for row in rows:
            for s in row:
                if s not in usable:
                    usable[s] = _usable(tok, limit, s)
        piece = dict(groups=rows, valid=torch.tensor([[bool(s) for s in row] for row in rows]),
                     scorable=torch.tensor([[usable[s] for s in row] for row in rows]),
                     **{k: torch.cat(v) for k, v in fields.items()})
        _check(piece, end - begin, beam, alpha)
        chunks.append(piece)
        if progress is not None:
            headroom(h.data, "beam chunk")
            atomic_save(piece, path(part))
            state["parts"].append(dict(begin=begin, end=end, sha256=vae.digest(path(part))))
            state["seconds"] = time.monotonic() - start
            vae.write_json(progress, state)
            emit(beam=beam, decoded=end, count=count, seconds=state["seconds"], batch=state["batch"])
    perm = torch.tensor(order).argsort()
    groups = [row for piece in chunks for row in piece["groups"]]
    bank = {k: torch.cat([piece[k] for piece in chunks])[perm] for k in chunks[0] if k != "groups"}
    bank.update(groups=[groups[i] for i in perm.tolist()], decode_seconds=time.monotonic()-start,
                oom_retries=state["retries"])
    _check(bank, count, beam, alpha)
    return bank


def seal_fold(h, ema, teacher_sha256):
    """Two-phase publish: the hash lock is durable before the bank can be admitted."""
    identity = _identity(h, teacher_sha256)
    _publish(h.save / TEACHER, teacher_sha256)
    lock = h.report.with_name(LOCK)
    path = h.report.with_name(BANK)
    progress = h.report.with_name("fold_d_progress.json")
    if not lock.exists():
        if path.exists():
            raise ValueError("Unanchored Fold D bank")
        teacher = read_pt(h.save / TEACHER)
        if (teacher["config"] != h.data.cfg or teacher["epoch"] != identity["broad_epoch"]
                or teacher["extra"] != dict(source=h.source, phase="broad")):
            raise ValueError("Stale pre-admission EMA")
        ema.load_state_dict(teacher["model"])
        del teacher
        fold = h.prepare("fold_d")
        n = identity["count"]
        ds = dict(tokens=fold["tokens"], prior=fold["prior"])
        bank = generate_bank(h, ema, ds, n, beam=identity["beam_size"], progress=progress, identity=identity)
        bank.update(identity=identity, cids=fold["cids"], sources=[r["source"] for r in h.data.rows["fold_d"]])
        pending = path.with_suffix(".pending.pt")
        headroom(h.data, "seal")
        atomic_save(bank, pending)
        # Only now join the training references for aggregate diagnostics.
        rows = bank["groups"]
        hits = sum(gold in row for gold, row in zip(fold["refs"], rows, strict=True))
        unique = [len(set(row) - {""}) for row in rows]
        seal = dict(identity=identity, count=n, teacher_sha256=teacher_sha256,
                    bank_sha256=vae.digest(pending), natural_hits=hits, natural_hit_rate=hits/n,
                    unique_graphs=len({s for row in rows for s in row if s}),
                    unique_per_prompt=sum(unique)/n, prompts_with_valid=sum(x > 0 for x in unique),
                    prompts_with_8_unique=sum(x >= 8 for x in unique),
                    valid=int(bank["valid"].sum()), scorable=int(bank["scorable"].sum()),
                    seconds=bank["decode_seconds"], oom_retries=bank["oom_retries"])
        vae.write_json(lock, seal)
        emit(fold_d_seal=seal)
    result = check_seal(h, teacher_sha256, json.loads(lock.read_text()))
    if progress.exists():
        for part in range((identity["count"] + 255)//256):
            progress.with_name(f"{progress.stem}_{part}.pt").unlink(missing_ok=True)
        progress.unlink()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", required=True, action="store_true")
    parser.add_argument("--prior-lineage", choices=("m6_v3", "m5_v2"), default="m6_v3")
    args = parser.parse_args()
    from train_hybrid_v3 import smoke
    smoke(args.prior_lineage)
