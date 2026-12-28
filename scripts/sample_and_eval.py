"""Validation-only sampler selection, then one sealed paired test evaluation."""
import argparse
import itertools
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean

import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from stage3 import RUNS, Stage3, emit, read_pt, vae, verified
from stage2_data import atomic_save
from t2s.models import select_best_by_alignment
from train_align import Alignment, features, retrieval

PROMPTS = [
    "The molecule is a fluorobenzene with one fluorine atom attached to a benzene ring.",
    "The molecule is a fluoropyridine with fluorine at position 3 of pyridine.",
    "The molecule is an acetyl ester of salicylic acid with a free carboxy group ortho to the acetoxy group.",
    "The molecule is an L-alpha-amino acid with a hydroxymethyl side chain.",
    "The molecule is a beta-lactam consisting of a saturated four-membered cyclic amide without substituents.",
    "The molecule is a methyl beta-D-glucoside formed by replacing the anomeric hydroxy group with methoxy.",
    "The molecule is a trimethylxanthine with methyl groups at N-1, N-3 and N-7.",
    "The molecule is a straight-chain saturated fatty acid containing sixteen carbon atoms."
]
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
NAMES = ("mlp", "flow_1", "flow_8")


def fp(smiles):
    return MORGAN.GetFingerprint(Chem.MolFromSmiles(smiles)) if smiles else None


def similarity(a, b):
    return DataStructs.TanimotoSimilarity(a, b) if a is not None and b is not None else 0.


def diversity(preds):
    values, pairs = [], 0
    for row in preds:
        fps = [fp(s) for s in row if s]
        distances = [1 - similarity(a, b) for a, b in itertools.combinations(fps, 2)]
        if distances:
            values.append(mean(distances))
            pairs += len(distances)
    return dict(mean_pairwise_morgan_distance=mean(values) if values else None,
                prompts=len(values), valid_pairs=pairs, total_pairs=sum(len(x)*(len(x)-1)//2 for x in preds))


def quality(row):
    return (row["morgan_fts"] + row["exact_match"], row["exact_match"])


def oracle_diagnostics(groups, refs, chosen):
    """Validation-only coverage diagnostic. Never used to select a molecule."""
    coverage = hits = improved = worse = 0
    oracle = []
    for row, gold, j in zip(groups, refs, chosen, strict=True):
        ref = fp(gold)
        scores = [similarity(fp(s), ref) for s in row]
        oracle.append(max(scores))
        coverage += gold in row
        hits += row[j] == gold
        improved += scores[j] > scores[0]
        worse += scores[j] < scores[0]
    return dict(count=len(refs), oracle_morgan=mean(oracle), contains_exact=coverage,
                picked_exact=hits, improved=improved, worsened=worse)


def length_diagnostics(pred, refs):
    groups = {}
    for s, gold in zip(pred, refs, strict=True):
        n = Chem.MolFromSmiles(gold).GetNumHeavyAtoms()
        bucket = "1-15" if n <= 15 else "16-30" if n <= 30 else "31+"
        row = groups.setdefault(bucket, dict(count=0, exact=0, morgan=0.))
        row["count"] += 1
        row["exact"] += s == gold
        row["morgan"] += similarity(fp(s), fp(gold))
    for row in groups.values():
        row["morgan"] /= row["count"]
    return groups


def fcd(pred, refs):
    try:
        from fcd_torch import FCD
        score = float(FCD(device="cuda", n_jobs=1)(gen=[s for s in pred if s], ref=refs))
        if not math.isfinite(score):
            raise ValueError("Non-finite FCD")
        return dict(fcd=score)
    except Exception as exc:  # Optional backend must never invalidate a sealed evaluation.
        return dict(fcd=None, fcd_error=f"{type(exc).__name__}: {str(exc)[:250]}")


def strict_score(data, pred, refs, z, text, missing=()):
    # Append excluded rows with empty predictions. FTS is zero on each failure;
    # also retain standard valid-only FTS for comparison to M1.
    outputs, gold = pred + [""] * len(missing), refs + list(missing)
    scores = data.score(outputs, gold, z, text)
    valid_only = {}
    for key in ("morgan_fts", "rdk_fts", "maccs_fts"):
        valid_only[key] = scores[key]
        scores[key] *= scores["validity"]
    scores.update(valid_only=valid_only, excluded=len(missing), exact_count=round(
        scores["exact_match"] * len(outputs)))
    scores["mean_align_cos"] *= len(pred) / len(outputs)
    if not data.smoke:
        scores.update(fcd(outputs, gold))
    return scores


class Evaluation:
    def __init__(self, data):
        self.data = data
        self.folder = data.root / "runs/stage3_eval"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.metrics = self.folder / "metrics.json"
        self.lockfile = self.folder / "lock.json"
        self.training, self.hashes = {}, {}
        nets = []
        for kind, run in RUNS.items():
            net = data.model(kind)
            if not data.smoke:
                report = json.loads((data.root / "runs" / run / "metrics.json").read_text())
                path = data.root / "checkpoints" / run / "best.pt"
                digest = vae.digest(path)
                # M4 adds an independent section; it must not invalidate sealed M3 runs.
                def prior_config(cfg):
                    return {k: v for k, v in cfg.items() if k != "hybrid_decoder"}

                if digest != report["best_sha256"] or prior_config(report["config"]) != prior_config(data.cfg):
                    raise ValueError("Changed model or unfinished training")
                saved = read_pt(path)
                if saved["extra"]["provenance"] != data.provenance or saved["epoch"] != report["best_epoch"]:
                    raise ValueError("Checkpoint provenance mismatch")
                net.load_state_dict(saved["model"])
                self.hashes[kind] = digest
                self.training[run] = report
            nets.append(net.eval().requires_grad_(False))
        self.mlp, self.flow = nets
        self.steps = 2 if data.smoke else data.cfg["flow_prior"]["sample_steps"]

    def generate(self, split, n, params, seed, count=None, start=0):
        """Fixed per-candidate seed stream: N=1 is the first candidate even for N=8."""
        e = split["e_text"][:count].float()
        device = e.device
        shape = (len(e), self.flow.num_latents, self.flow.latent_dim)
        noise = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(seed+i))
                             for i in range(start, start+n)], 1).flatten(0, 1).to(device)
        indices = torch.arange(len(e), device=device).repeat_interleave(n)
        generated = []
        with self.data.amp():
            for i, idx in enumerate(indices.split(256)):
                seq, mask = (split[k].index_select(0, idx) for k in ("text_seq", "text_pad_mask"))
                z = self.flow.sample(e[idx], seq, mask, noise=noise[256*i:256*i+len(idx)], **params)
                if not torch.isfinite(z).all():
                    raise FloatingPointError("Non-finite sample")
                generated.append(z)
                if len(indices) > 4096 and i % 10 == 0:
                    emit(generated=i*256+len(idx), total=len(indices))
        return torch.cat(generated).view(len(e), n, *shape[1:])

    def rank(self, candidates, text):
        return select_best_by_alignment(candidates, text, self.data.proj)

    def sweep(self):
        data = self.data
        val = data.split("val_len256")
        if not data.smoke:
            # The optional backend can be installed after the baseline finishes.
            baseline = self.training[RUNS["mlp_baseline"]]
            if baseline["val_len256"]["fcd"] is None:
                with data.amp():
                    z = self.mlp(val["e_text"].float()).float()
                pred = data.decode(z)
                baseline["val_len256"].update(fcd(pred, val["smiles"]))
                vae.write_json(data.root / "runs" / RUNS["mlp_baseline"] / "metrics.json", baseline)
                emit(val_len256=baseline["val_len256"])
        refs, text = val["smiles"][:512], val["e_text"][:512]
        seed = 42000
        sweep, best, winner = [], None, None
        solvers = ["heun"] if data.smoke else ["heun", "diffusers_euler"]
        scales = [1.5, 2., 2.5, 3.]
        for solver, scale in itertools.product(solvers, scales):
            params = dict(num_steps=self.steps, cfg_scale=scale, solver=solver)
            z = self.generate(val, 1, params, seed, len(refs))[:, 0]
            pred = data.decode(z)
            result = data.score(pred, refs, z, text)
            result.update(params)
            emit(sweep=result)
            sweep.append(result)
            if best is None or quality(result) > quality(best):
                best, winner, chosen = result, (z, pred), params
        first, first_pred = winner
        other = self.generate(val, 7, chosen, seed, len(refs), start=1)
        candidates = torch.cat((first[:, None], other), 1)
        decoded = data.decode(other.flatten(0, 1))
        groups = [[p] + decoded[i*7:i*7+7] for i, p in enumerate(first_pred)]
        rerank = {}
        for n in (1, 4, 8):
            z, idx, _ = self.rank(candidates[:, :n], text)
            pred = [row[j] for row, j in zip(groups, idx.tolist())]
            rerank[str(n)] = data.score(pred, refs, z, text)
        preferred = max(rerank, key=lambda n: quality(rerank[n]))
        # N=1/8 are pre-specified contrasts, never selected from test scores.
        lock = dict(params=chosen, validation_seed=seed, test_seed=73000, test_n=[1, 8],
                    preferred_n=int(preferred), rerank_num_candidates=8,
                    sha256=self.hashes, provenance=data.provenance)
        result = dict(lock=lock, sweep=sweep, rerank=rerank, diversity=diversity(groups),
                      val_oracle=oracle_diagnostics(groups, refs, idx.tolist()))
        emit(**{k: v for k, v in result.items() if k != "sweep"})
        vae.write_json(self.lockfile, result)
        return result

    def demos(self, params):
        data = self.data
        if not data.smoke:
            os.environ["HF_HUB_OFFLINE"] = "1"
        model = Alignment(data)
        if not data.smoke:
            model.load_state_dict(read_pt(data.stage2)["model"])
        tokens = model.tokenize([{"description": p} for p in PROMPTS])
        dummy = torch.zeros(len(tokens), data.cfg["alignment"]["chem_in_dim"])
        chunks = list(features(model, data, tokens, dummy, cache=True))
        del model
        batch = {k: torch.cat([x[k] for x in chunks]).to(data.device) for k in chunks[0]}
        if data.smoke:
            batch["text_seq"] = batch["text_seq"].float()
        candidates = self.generate(batch, 8, params, 99000)
        z, idx, cos = self.rank(candidates, batch["e_text"])
        # Pre-specified fluorobenzene -> fatty acid; no searching for smooth examples.
        ts = torch.linspace(0., 1., 5, device=z.device)
        path = torch.lerp(z[0], z[-1], ts[:, None, None])
        decoded = data.decode(torch.cat((z, path[1:-1])))
        demos = [dict(prompt=p, smiles=s, valid=bool(s), candidate=j+1, cosine=cos[i, j].item())
                 for i, (p, s, j) in enumerate(zip(PROMPTS, decoded, idx.tolist()))]
        strings = [decoded[0], *decoded[len(z):], decoded[len(z)-1]]
        fps = [fp(s) for s in strings]
        interp = [dict(alpha=t, smiles=s, valid=bool(s), to_start=similarity(fps[i], fps[0]),
                       to_end=similarity(fps[i], fps[-1]),
                       previous=similarity(fps[i], fps[i-1]) if i else None)
                  for i, (s, t) in enumerate(zip(strings, ts.tolist()))]
        return dict(demos=demos, interpolation=interp)

    def test_data(self):
        data = self.data
        split = data.split("test_len256", locked=True)
        if data.smoke:
            return split, ["CN"]
        rows = verified(data.folder, "test_rdkit.jsonl")
        if len(rows) != 3300 or data.train_keys.intersection(r["inchikey"] for r in rows):
            raise ValueError("Benchmark count or leakage")
        _, kept = vae.encode_rows(data.tok, [], [r for r in rows if r["selfies"]],
                                  data.cfg["data"]["max_mol_len"])
        if (split["cids"] != [r["cid"] for r in kept] or
                split["smiles"] != [r["smiles"] for r in kept]):
            raise ValueError("Held-out sequence mismatch")
        excluded = [r["smiles"] for r in rows if r.get("ids") is None]
        if len(excluded) != 27:
            raise ValueError("Expected 27 benchmark exclusions")
        return split, excluded

    def test(self, lock):
        data = self.data
        # One generation trace shared by both denominators. Keep only on Colab.
        trace = self.folder / "heldout.pt"
        if trace.exists():
            saved = read_pt(trace)
            if saved["lock"] != lock:
                raise ValueError("Refusing to change the held-out protocol")
        else:
            split, missing = self.test_data()
            text = split["e_text"].float()
            with data.amp():
                mlp = self.mlp(text).float()
            candidates = self.generate(split, lock["rerank_num_candidates"], lock["params"], lock["test_seed"])
            best, index, _ = self.rank(candidates, text)
            z = torch.stack([mlp, candidates[:, 0], best])
            predictions = data.decode(z.flatten(0, 1))
            saved = dict(lock=lock, text=text.cpu(), z=z.cpu(), pred=predictions, missing=missing,
                         gold=split["smiles"], retrieval=retrieval(text.cpu(), split["e_mol"].cpu()),
                         chose_first=index.eq(0).float().mean().item())
            atomic_save(saved, trace)
        text, refs = saved["text"].to(data.device), saved["gold"]
        result = dict(test_len256={}, test_rdkit={}, heavy_atom_bins={}, retrieval=saved["retrieval"],
                      rerank_chose_first=saved["chose_first"])
        for i, name in enumerate(NAMES):
            pred = saved["pred"][i*len(refs):(i+1)*len(refs)]
            z = saved["z"][i].to(data.device)
            result["heavy_atom_bins"][name] = length_diagnostics(pred, refs)
            for key, extra in (("test_len256", []), ("test_rdkit", saved["missing"])):
                scores = strict_score(data, pred, refs, z, text, extra)
                result[key][name] = scores
                emit(model=name, split=key, **scores)
        return result

    @torch.no_grad()
    def run(self, final):
        if self.metrics.exists():
            raise FileExistsError("Already evaluated; read metrics.json, do not retest")
        if not self.lockfile.exists():
            if final and not self.data.smoke:
                raise RuntimeError("Run validation without --final first")
            if (self.folder / "heldout.pt").exists():
                raise RuntimeError("Cannot retune after test")
            self.sweep()
        report = json.loads(self.lockfile.read_text())
        lock = report["lock"]
        if lock["sha256"] != self.hashes or lock["provenance"] != self.data.provenance:
            raise ValueError("Stale validation lock")
        winner = max(report["sweep"], key=quality)
        if (lock["params"] != {k: winner[k] for k in ("solver", "cfg_scale", "num_steps")}
                or lock["params"]["num_steps"] != self.steps or lock["test_seed"] != 73000
                or lock["test_n"] != [1, 8] or lock["rerank_num_candidates"] != 8):
            raise ValueError("Protocol differs from validation")
        if final:
            report.update(training=self.training, **self.demos(lock["params"]))
            report.update(self.test(lock))
            vae.write_json(self.metrics, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--final", action="store_true", help="Commit to locked test after validation")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            ev = Evaluation(Stage3(Path(tmp), True))
            report = ev.run(True)
            assert report["test_rdkit"]["flow_8"]["count"] == 4
            assert len(report["demos"]) == 8 and len(report["interpolation"]) == 5
            try:
                ev.run(True)
            except FileExistsError:
                return
            raise AssertionError("Repeated test allowed")
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        Evaluation(Stage3(Path(os.environ["WORK_ROOT"]), False)).run(args.final)


if __name__ == "__main__":
    main()
