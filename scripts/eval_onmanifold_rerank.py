"""Replay the locked M3 banks. Select alpha before opening the test trace."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from torch.nn import functional as F

from sample_and_eval import Evaluation, fcd, fp, oracle_diagnostics, quality, similarity
from select_stage1 import encoder
from stage2_data import atomic_save, encode
from stage3 import Stage3, emit, read_pt, vae
from t2s.utils.chemistry import smiles_to_selfies

ALPHAS = [0., .25, .5, .75, 1.]


def consensus(groups):
    """Invalid draws contribute zero; repeated draws retain their empirical mass."""
    out = []
    for row in groups:
        fps = [fp(s) for s in row]
        out.append([sum(similarity(a, b) for j, b in enumerate(fps) if i != j)
                    / max(1, len(row)-1) for i, a in enumerate(fps)])
    return torch.tensor(out)


@torch.inference_mode()
def reencode(data, groups, text, *, return_latents=False, workers=None):
    """Canonical SELFIES only. Never truncate a graph to manufacture a cosine."""
    unique = list(dict.fromkeys(s for row in groups for s in row if s))
    converted = (workers.map(smiles_to_selfies, unique, 32) if workers else map(smiles_to_selfies, unique))
    rows = [dict(smiles=s, selfies=sf) for s, sf in zip(unique, converted, strict=True) if sf]
    _, kept = vae.encode_rows(data.tok, [], rows, data.cfg["data"]["max_mol_len"])
    kept = [r for r in kept if data.tok.unk_id not in r["ids"]]
    lookup = {r["smiles"]: i+1 for i, r in enumerate(kept)}
    idx = torch.tensor([[lookup.get(s, 0) for s in row] for row in groups], device=data.device)
    vectors = text.new_zeros((len(kept)+1, text.shape[-1]), dtype=torch.float32)
    if kept:
        model = encoder(data.tok, data.cfg, data.device, data.vae_path)
        mu = encode(model, [r["ids"] for r in kept], data.device, data.amp)
        z = (mu.to(data.device) - data.mean) / data.std
        vectors[1:] = data.proj(z.flatten(1))
    cos = F.cosine_similarity(vectors[idx], text[:, None].float(), dim=-1)
    if not torch.isfinite(cos).all():
        raise FloatingPointError("Bad re-encoded cosine")
    result = cos.cpu(), idx.ne(0).cpu()
    if return_latents:
        # Preserve the exact M4 re-encoding batch layout for later projector swaps.
        # Index zero denotes a failed encoding, not a valid zero latent.
        width = data.cfg["alignment"]["chem_in_dim"]
        latents = z.flatten(1).cpu() if kept else torch.empty(0, width)
        return (*result, dict(z_norm=latents, index=idx.cpu()))
    return result


def pick(groups, cos, usable, scores):
    # Fall back to the highest original score if all candidates fail re-encoding.
    j = scores.masked_fill(~usable & usable.any(1, keepdim=True), -torch.inf).argmax(1)
    return [row[k] for row, k in zip(groups, j.tolist(), strict=True)], cos[torch.arange(len(j)), j]


def oracle_metrics(groups, refs):
    """Independent reference-aware ceilings, not a deployable joint selector."""
    hits = sum(gold in row for row, gold in zip(groups, refs, strict=True))
    result = dict(exact_count=hits, count=len(refs), exact_match=hits/len(refs))
    for name, fingerprint in (("morgan_fts", fp),
                              ("maccs_fts", lambda s: MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(s)))):
        total = 0.
        for row, gold in zip(groups, refs, strict=True):
            ref = fingerprint(gold)
            total += max((similarity(fingerprint(s), ref) for s in set(row) if s), default=0.)
        result[name] = total/len(refs)
    return result


def metrics(data, pred, refs, cos, missing=(), full=False):
    outputs, gold = pred + [""]*len(missing), refs + list(missing)
    row = vae.evaluate_smiles_predictions(outputs, gold, compute_fcd=False)
    unique = set(pred) - {""}
    row.update(count=len(gold), excluded=len(missing), exact_count=round(row["exact_match"]*len(gold)),
               novelty=len(unique - data.train_smiles)/max(1, len(unique)),
               mean_reenc_align_cos=cos.double().sum().item()/len(gold))
    for key in ("maccs_fts", "rdk_fts", "morgan_fts"):
        row[key] *= row["validity"]
    if full and not data.smoke:
        row.update(fcd(outputs, gold))
    return row


def both(data, chosen, refs, missing):
    pred, cos = chosen
    return {key: metrics(data, pred, refs, cos, extra, True)
            for key, extra in (("test_len256", []), ("test_rdkit", missing))}


def restore_trace(ev, split, z, idx, text):
    """Regenerate the exact M3 joint decode layout from this same candidate bank."""
    old = json.loads(ev.metrics.read_text())
    with ev.data.amp():
        mlp = ev.mlp(text).float()
    columns = torch.stack((mlp, z[:, 0], z[torch.arange(len(z)), idx]))
    pred = ev.data.decode(columns.flatten(0, 1))
    refs = split["smiles"]
    for name, chunk in zip(("mlp", "flow_1", "flow_8"), vae.batches(pred, len(refs)), strict=True):
        row = metrics(ev.data, chunk, refs, torch.zeros(len(refs)))
        for key in ("exact_count", "validity", "bleu4", "morgan_fts", "maccs_fts", "rdk_fts"):
            if abs(row[key]-old["test_len256"][name][key]) > 1e-10:
                raise ValueError(f"M3 replay drift: {name} {key}={row[key]}")
        emit(replayed=name, exact=row["exact_count"])
    saved = dict(lock=old["lock"], gold=refs, z=columns.cpu(), pred=pred)
    atomic_save(saved, ev.folder / "m4_replay.pt")
    return saved


def trace_path(ev):
    path = ev.folder / "heldout.pt"
    return path if path.exists() else ev.folder / "m4_replay.pt"


def bank(ev, split, validation):
    # M3 ran val as 1 + 7, test as 8. Preserve FP16 batch boundaries.
    n = 512 if validation else None
    params = dict(solver="heun", cfg_scale=3., num_steps=ev.steps)
    text = split["e_text"][:n].float()
    if validation:
        first = ev.generate(split, 1, params, 42000, n)
        other = ev.generate(split, 7, params, 42000, n, start=1)
        z = torch.cat([first, other], 1)
        initial = ev.data.decode(first[:, 0])
        rest = ev.data.decode(other.flatten(0, 1))
        groups = [[s]+rest[7*i:7*i+7] for i, s in enumerate(initial)]
    else:
        z = ev.generate(split, 8, params, 73000)
        decoded = ev.data.decode(z.flatten(0, 1))
        groups = list(vae.batches(decoded, 8))
    _, idx, _ = ev.rank(z, text)
    if not validation and not ev.data.smoke:
        path = trace_path(ev)
        saved = read_pt(path) if path.exists() else restore_trace(ev, split, z, idx, text)
        if saved["lock"] != json.loads(ev.lockfile.read_text())["lock"]:
            raise ValueError("Replay lock mismatch")
        expected = saved["z"][1:]
        actual = torch.stack((z[:, 0], z[torch.arange(len(z)), idx])).cpu()
        if saved["gold"] != split["smiles"] or not torch.equal(expected, actual):
            raise ValueError("M3 latent replay mismatch")
        # M3 decoded only these two columns in a separate, differently padded batch.
        a, b = saved["pred"][len(text):2*len(text)], saved["pred"][2*len(text):]
        changes = 0
        for row, j, x, y in zip(groups, idx.tolist(), a, b, strict=True):
            changes += (row[0] != x) + (row[j] != y)
            row[0], row[j] = x, y
        emit(m3_saved_columns_restored=changes)
    cos, ok = reencode(ev.data, groups, text)
    return groups, idx.cpu(), cos, ok, consensus(groups)


def scaling(ev, split, refs, groups, cos, ok, alpha):
    extra = ev.generate(split, 8, dict(solver="heun", cfg_scale=3., num_steps=ev.steps),
                        42000, len(refs), start=8)
    rows = list(vae.batches(ev.data.decode(extra.flatten(0, 1)), 8))
    more_cos, more_ok = reencode(ev.data, rows, split["e_text"][:len(refs)])
    all_rows = [a+b for a, b in zip(groups, rows, strict=True)]
    scores = torch.cat((cos, more_cos), 1)
    mask = torch.cat((ok, more_ok), 1)
    results = {}
    for n in (1, 8, 16):
        prefix = [r[:n] for r in all_rows]
        c, valid = scores[:, :n], mask[:, :n]
        pred, align = pick(prefix, c, valid, alpha*c+(1-alpha)*consensus(prefix))
        results[str(n)] = dict(oracle=oracle_metrics(prefix, refs), unscored=int((~valid).sum()),
                               reranked=metrics(ev.data, pred, refs, align, full=True))
        emit(n=n, **results[str(n)])
    return results


@torch.inference_mode()
def run(data):
    ev = Evaluation(data)
    folder = data.root / "runs/stage4_eval"
    path, lock = folder / "m4a_rerank_metrics.json", folder / "alpha.json"
    if path.exists():
        raise FileExistsError("M4-A already evaluated")
    if not data.smoke:
        old = json.loads(ev.lockfile.read_text())
        protocol = old["lock"]
        if (protocol["sha256"] != ev.hashes or protocol["provenance"] != data.provenance or
                protocol["params"] != dict(solver="heun", cfg_scale=3., num_steps=40) or
                (protocol["validation_seed"], protocol["test_seed"]) != (42000, 73000)):
            raise ValueError("Not the M3 bank")
    if not lock.exists():
        val = data.split("val_len256")
        refs = val["smiles"][:512]
        groups, idx, cos, ok, mbr = bank(ev, val, True)
        oracle = oracle_diagnostics(groups, refs, idx.tolist())
        if not data.smoke and oracle != old["val_oracle"]:
            raise ValueError(f"Validation bank mismatch {oracle}")
        baselines = {}
        for name, js in (("flow_1", torch.zeros_like(idx)), ("flow_8", idx)):
            pred = [row[j] for row, j in zip(groups, js.tolist())]
            baselines[name] = metrics(data, pred, refs, cos[torch.arange(len(js)), js])
        sweep = []
        for alpha in ALPHAS:
            pred, align = pick(groups, cos, ok, alpha*cos+(1-alpha)*mbr)
            sweep.append(dict(alpha=alpha, **metrics(data, pred, refs, align)))
        report = dict(alpha=max(sweep, key=quality)["alpha"], sweep=sweep, oracle=oracle,
                      baselines=baselines, sha256=ev.hashes, provenance=data.provenance,
                      val_unscored=int((~ok).sum()), val_seed=42000, test_seed=73000)
        report["scaling"] = scaling(ev, val, refs, groups, cos, ok, report["alpha"])
        vae.write_json(lock, report)
        emit(alpha=report["alpha"], picked=[r["exact_count"] for r in sweep], oracle=oracle)
        del val
    report = json.loads(lock.read_text())
    a = report["alpha"]
    if (report["sha256"] != ev.hashes or report["provenance"] != data.provenance or
            set(report.get("scaling", {})) != {"1", "8", "16"} or
            a != max(report["sweep"], key=quality)["alpha"]):
        raise ValueError("Stale alpha lock")
    test, missing = ev.test_data()
    groups, _, cos, ok, mbr = bank(ev, test, False)
    report.update(test_unscored=int((~ok).sum()),
                  **both(data, pick(groups, cos, ok, a*cos+(1-a)*mbr), test["smiles"], missing))
    vae.write_json(path, report)
    emit(test_len256=report["test_len256"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as root:
            result = run(Stage3(Path(root), True))
            assert result["test_rdkit"]["count"] == 4
    else:
        run(Stage3(Path(os.environ["WORK_ROOT"]), False))
