"""M10-B. Never loads M10-A outputs. Gate 1 precedes both matched predictors."""
from collections import defaultdict
import math
import random

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
import torch
from torch.nn import functional as F

from m10_common import (SEED, clock, cost, digest_json, index, lossless, metrics, old,
                        paired, repeat, require, seq_lp, start_cost, vae, write_json)
from t2s.models.latent_flow_plan import SharedPlan, graph_log_mass
from t2s.utils.chemistry import smiles_to_inchikey


def panels(run):
    # Keep original order subject only to exact plan eligibility and a real derangement.
    lengths = defaultdict(list)
    for i, row in enumerate(run.val[:512]):
        if run.ids(row["selfies"]):
            lengths[len(row["ids"])].append(i)
    available = {i for group in lengths.values() if len(group) >= 2 for i in group}
    chosen = sorted(available)[:256]
    for group in lengths.values():
        if len(set(group) & set(chosen)) == 1:
            chosen.append(group[1])
    while len(chosen) > 256:
        for i in sorted(chosen, reverse=True):
            if len(set(chosen) & set(lengths[len(run.val[i]["ids"])])) > 2:
                chosen.remove(i)
                break
        else:
            raise ValueError("No paired length panel")
    chosen.sort()
    rng = random.Random(SEED)
    shuffle = {}
    for group in lengths.values():
        ix = [i for i in group if i in chosen]
        if not ix:
            continue
        for _ in range(1000):
            perm = ix.copy()
            rng.shuffle(perm)
            if all(run.val[i]["inchikey"] != run.val[j]["inchikey"] for i, j in zip(ix, perm)):
                break
        else:
            raise ValueError("Cannot derange exact length group")
        shuffle.update(zip(ix, perm))
    large = [i for i, r in enumerate(run.val[:512]) if i not in chosen and
             Chem.MolFromSmiles(r["smiles"]).GetNumHeavyAtoms() >= 31][:64]
    require(len(chosen) == 256 and len(large) == 64 and len(shuffle) == 256, "Panel cardinality")
    return chosen, large, [chosen.index(shuffle[i]) for i in chosen]


def dataset(run):
    rng = random.Random(SEED)
    ix = sorted(run.allowed)
    rng.shuffle(ix)
    ix = ix[:19200]
    rows = [run.train[i] for i in ix]
    keys = run.pool.map(smiles_to_inchikey, [r["smiles"] for r in rows], 32)
    require(len(ix) == 19200 and all(k == r["inchikey"] and run.guard.allowed(k, r.get("cid"))
            for k, r in zip(keys, rows, strict=True)), "Training identity mismatch")
    z = run.means([r["ids"] for r in rows])
    require(z.shape == (19200, 64, 32) and z.dtype == torch.float16, "Expected FP16 means")
    return ix, rows, z


def near_pair(s, group, run):
    ref = Chem.MolFromSmiles(s)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=ref)
    formula = rdMolDescriptors.CalcMolFormula(ref)
    candidates = []
    for other in dict.fromkeys(group):
        if not other or other == s:
            continue
        mol = Chem.MolFromSmiles(other)
        same = rdMolDescriptors.CalcMolFormula(mol) == formula
        if not same and not (scaffold and MurckoScaffold.MurckoScaffoldSmiles(mol=mol) == scaffold):
            continue
        ids = run.ids(lossless(other))
        if ids:
            candidates.append((same, ids))
    return candidates


def distribution(x):
    v = np.asarray(x, dtype=float)
    require(len(v) and np.isfinite(v).all(), "Missing paired evidence")
    return dict(n=len(v), mean=float(v.mean()), positive=int(sum(v > 0)),
                positive_rate=float(np.mean(v > 0)), p05_p50_p95=np.percentile(v, [5, 50, 95]).tolist())


@torch.no_grad()
def interventions(run, rows, panel, plan, z, shuffled):
    data = []
    for j, (r, i) in enumerate(zip(rows, panel)):
        candidates = near_pair(r["smiles"], run.bank["groups"][i], run)
        if candidates:
            same, ids = min(candidates, key=lambda x: (len(x[1]) != len(r["ids"]), not x[0],
                                                        abs(len(x[1])-len(r["ids"]))))
            data.append((j, ids, same))
    require(data, "No scaffold/isomer pairs")
    wrong = run.means([ids for _, ids, _ in data])
    values = defaultdict(list)
    with run.amp():
        for ix in vae.batches(range(len(data)), 32):
            take = [data[i][0] for i in ix]
            batch = [rows[i] for i in take]
            ctx = run.context(batch)
            pos = old.padded([r["ids"] for r in batch], "cuda")
            neg = old.padded([data[i][1] for i in ix], "cuda")
            for k, target in (("true", z[take]), ("wrong", wrong[list(ix)]),
                              ("shuffle", shuffled[take]), ("null", None)):
                c = plan.memory(run.net, ctx, target.cuda() if target is not None else None)
                d = seq_lp(run.net, c, pos)-seq_lp(run.net, c, neg)
                values[k].extend(d.tolist())
    shift = np.subtract(values["true"], values["wrong"])
    return dict(shift=distribution(shift), control=distribution(np.subtract(values["true"], values["shuffle"])),
                by_plan={k: distribution(v) for k, v in values.items()}, values=values,
                indices=[i for i, _, _ in data], same_formula=sum(s for _, _, s in data),
                equal_length=sum(len(rows[i]["ids"]) == len(ids) for i, ids, _ in data))


@torch.no_grad()
def greedy(run, rows, plan, target):
    pred, times = [], []
    start = start_cost()
    with run.amp():
        for ix in vae.batches(range(len(rows)), 64):
            tick = clock()
            ctx = run.context([rows[i] for i in ix])
            z = target[list(ix)].cuda() if target is not None else None
            seq, lp, _ = run.beam(plan.memory(run.net, ctx, z), 1)
            require(lp.isfinite().all(), "Bad greedy likelihood")
            pred.extend(run.strings(seq[:, 0].tolist()))
            times.append(clock()-tick)
    return pred, cost(start, len(rows), times)


def adapt(run, inputs):
    ix, rows, z = inputs
    run.reset()
    run.net.from_latent[0].requires_grad_(True)
    # Use only the input projection and readout. No prediction head updates.
    plan = SharedPlan(run.net).cuda().requires_grad_(False)

    def loss(step, _):
        sl = slice(step*32, (step+1)*32)
        ctx = plan.memory(run.net, run.context(rows[sl]), z[sl].cuda())
        ids = old.padded([r["ids"] for r in rows[sl]], "cuda")
        ce = -seq_lp(run.net, ctx, ids).sum()/ids[:, 1:].ne(0).sum()
        return ce, dict(ce=ce)
    run.fit("read", torch.nn.Identity(), 600, loss, order=ix, dec_lr=1e-5, lr=2e-4)
    return plan


def diagnostic(run, panel, perm, rows, plan):
    from m10_pilots import gate1
    run.status("readability")
    z = run.means([r["ids"] for r in rows])
    d = interventions(run, rows, panel, plan, z, z[perm])
    stats, pred, costs = {}, {}, {}
    for name, target in (("true", z), ("shuffle", z[perm]), ("null", None)):
        pred[name], costs[name] = greedy(run, rows, plan, target)
        stats[name] = run.evaluate(rows, pred[name])
    numbers = {k: s["exact_count"] for k, s in stats.items()}
    good = gate1(numbers["true"], numbers["null"], numbers["shuffle"], d["shift"]["mean"])
    out = dict(passed=good, arms=stats, odds=d, cost=costs, hits=numbers,
               gain_null=numbers["true"]-numbers["null"], gain_shuffle=numbers["true"]-numbers["shuffle"],
               follows_wrong=sum(x == rows[j]["smiles"] for x, j in zip(pred["shuffle"], perm)))
    write_json(run.out/"gate1_paired.json",
               {k: paired(pred["true"], pred[k], rows) for k in ("null", "shuffle")})
    write_json(run.out/"gate1.json", out)
    return out


def mixture_nll(lp, count):
    return -(lp.logsumexp(1)-math.log(lp.size(1))).sum()/count


def train_predictor(run, inputs, point):
    ix, rows, z = inputs
    # Restore exactly the same adapted endpoint (not the previous predictor).
    adapt(run, inputs)
    plan = SharedPlan(run.net, point=point).cuda()

    def loss(step, _):
        sl = slice(step*32, (step+1)*32)
        ctx = run.context(rows[sl])
        ids = old.padded([r["ids"] for r in rows[sl]], "cuda")
        truth = z[sl].float().cuda()
        count = ids[:, 1:].ne(0).sum()
        eps = torch.randn_like(truth)
        t = torch.rand(len(truth), 1, 1, device=truth.device)
        if point:
            estimate = plan.predict_point(run.net, ctx)
            prior = F.mse_loss(estimate, truth)
        else:
            xt = (1-t)*eps+t*truth
            v = plan.velocity(run.net, ctx, xt, t)
            estimate = xt+(1-t)*v
            prior = F.mse_loss(v, truth-eps)
        mix = min(1., (step+1)/420)
        z_read = torch.lerp(truth, estimate, mix)
        ce = -seq_lp(run.net, plan.memory(run.net, ctx, z_read), ids).sum()/count
        if step >= 300 and step % 5 == 4:
            if point:
                plans = estimate.detach().repeat_interleave(2, 0)
            else:
                plans = plan.sample(run.net, repeat(ctx, 2), torch.randn_like(truth.repeat_interleave(2, 0)))
            lp = seq_lp(run.net, plan.memory(run.net, repeat(ctx, 2), plans), ids.repeat_interleave(2, 0))
            ce = mixture_nll(lp.view(-1, 2), count)
        return ce+prior, dict(ce=ce, prior=prior)
    run.fit("mlp" if point else "flow", plan, 600, loss, order=ix, dec_lr=5e-6, lr=2e-4)
    return plan


def cross_score(net, contexts, candidates):
    """Score every distinct, complete path under *each* plan (not only its source)."""
    ids, owners = [], []
    for j, paths in enumerate(candidates):
        owners.extend([j]*len(paths))
        ids.extend(map(list, paths))
    scores = []
    for ix in vae.batches(range(len(ids)), 64):
        token = old.padded([ids[i] for i in ix], contexts[0][0].device)
        take = [owners[i] for i in ix]
        scores.append(torch.stack([seq_lp(net, index(c, take), token) for c in contexts], 1).cpu())
    out, start = [], 0
    matrix = torch.cat(scores) if scores else torch.zeros(0, len(contexts))
    for paths in candidates:
        end = start+len(paths)
        prob = graph_log_mass(list(paths.values()), matrix[start:end])
        out.append(max(prob, key=prob.get, default=""))
        start = end
    return out


def first_loss(trace, gold):
    """Post hoc only: propagate prefix membership down beam parent edges."""
    parents, tokens = trace
    alive = np.ones(parents.shape[0], dtype=bool)
    for j, token in enumerate(gold[1:]):
        if j >= tokens.shape[-1]:
            return j+1
        alive = alive[parents[:, j]] & (tokens[:, j] == token)
        if not alive.any():
            return j+1
    return None


def unique_paths(paths, smiles, eos):
    out = {}
    for p, s in zip(paths, smiles, strict=True):
        if s and eos in p:
            out[tuple(p[:p.index(eos)+1])] = s
    return out


def sample_pair(net, plan, ctx, generator):
    noise = torch.randn((2*len(ctx[0]), 64, 32), generator=generator, device="cuda")
    z = plan.sample(net, repeat(ctx, 2), noise)
    return z[0::2], z[1::2]


@torch.no_grad()
def generate(run, prompts, *, plan=None, width=16, swap=None):
    # Prompts here contain text only; there is no reference argument or XL encoder call.
    mode = "ar" if plan is None else ("mlp" if hasattr(plan, "point") else "flow")
    k = 2 if mode == "flow" else 1
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    order = sorted(range(len(prompts)), key=[len(t) for t in run.align.tokenize(prompts)].__getitem__)
    outputs, batches, traces, changed, saved = {}, [], {}, [], {}
    start = start_cost()
    for ix in vae.batches(order, 32):
        tick = clock()
        with run.amp():
            ctx = run.context([prompts[i] for i in ix], original=plan is None)
            if mode == "ar":
                contexts = [ctx]
            elif mode == "mlp":
                contexts = [plan.memory(run.net, ctx, plan.predict_point(run.net, ctx))]
            else:
                if swap is None:
                    zs = sample_pair(run.net, plan, ctx, generator)
                    saved.update({i: torch.stack([z[j] for z in zs]).cpu() for j, i in enumerate(ix)})
                else:
                    zs = torch.stack([swap[i] for i in ix], 1).cuda().unbind()
                contexts = [plan.memory(run.net, ctx, z) for z in zs]
            merged = tuple(torch.cat(t, 0) for t in zip(*contexts))
            beam, lp, trace = run.beam(merged, width//k, trace_tokens=True)
            require(lp.isfinite().all(), "Nonfinite live likelihood")
            paths = beam.view(k, len(ix), width//k, -1).transpose(0, 1).flatten(1, 2).tolist()
            strings = run.strings([p for row in paths for p in row])
            rows = list(vae.batches(strings, width))
            if mode == "ar":
                top = [g[0] for g in rows]
            else:
                uniq = [unique_paths(p, g, run.tok.eos_id) for p, g in zip(paths, rows)]
                top = cross_score(run.net, contexts, uniq)
                rows = [list(u.values()) for u in uniq]
                if k == 2:
                    changed.extend(bool(g[0] and g[8] and g[0] != g[8])
                                   for g in vae.batches(strings, width))
        outputs.update(zip(ix, zip(top, rows)))
        batches.append(clock()-tick)
        edges = [trace[key].short().cpu().numpy() for key in ("parents", "emissions")]
        for j, i in enumerate(ix):
            traces[i] = [tuple(edge[j+p*len(ix)] for edge in edges) for p in range(k)]
    cost_row = cost(start, len(prompts), batches)
    cost_row.update(width=width, top_changed=sum(changed)/len(prompts) if changed else None)
    return outputs, traces, cost_row, saved


def benchmark(run, rows, **kw):
    out, trace, bill, saved = generate(run, [dict(text=r["text"]) for r in rows], **kw)
    pred, groups = map(list, zip(*(out[i] for i in range(len(rows)))))
    hit = [r["smiles"] if r["smiles"] in g else "" for r, g in zip(rows, groups)]
    drop = []
    for i, r in enumerate(rows):
        steps = [first_loss(t, r["ids"]) for t in trace[i]]
        drop.append(max(steps) if all(steps) else None)
    return dict(pred=pred, coverage=hit, first_prefix_loss=drop, bill=bill,
                scores=run.evaluate(rows, pred, groups)), saved


def gate2(run, panels, original, inputs, baseline):
    # No truth, alignment model or external scoring in any predictor.
    comparisons, delta, results = {}, {}, {}
    for point in (True, False):
        arm = "mlp" if point else "flow"
        plan = train_predictor(run, inputs, point)
        run.status("generation", arm=arm)
        generator = torch.Generator(device="cuda").manual_seed(SEED)
        def samples(ctx):
            zs = [plan.predict_point(run.net, ctx)] if point else sample_pair(run.net, plan, ctx, generator)
            return [plan.memory(run.net, ctx, z) for z in zs]
        delta[arm] = run.retention(samples)-baseline
        for name, rows in panels.items():
            data = results.setdefault(name, dict(raw=original[name]))
            data[arm], plans = benchmark(run, rows, plan=plan)
            if not point:
                swap = {i: plans[(i+37) % len(rows)] for i in range(len(rows))}
                data["shuffle"], _ = benchmark(run, rows, plan=plan, swap=swap)
    run.reset()
    matched = True
    for name, rows in panels.items():
        run.status("matched_ar", panel=name)
        data = results[name]
        target = data["flow"]["bill"]["seconds"]
        elapsed = data["raw"]["bill"]["seconds"]
        # Choose width solely on elapsed time, not coverage. Allow at most 3 measurements.
        width = 16
        trials = []
        for _ in range(3):
            width = min(64, max(17, round(width*target/elapsed)))
            result, _ = benchmark(run, rows, width=width)
            trials.append(result)
            elapsed = result["bill"]["seconds"]
            if abs(elapsed/target-1) <= .05 or width == 64:
                break
        data["timed"] = min(trials, key=lambda x: abs(x["bill"]["seconds"]-target))
        data["timed"]["timing_trials"] = [x["bill"].copy() for x in trials]
        matched &= abs(data["timed"]["bill"]["seconds"]/target-1) <= .05
        for key in ("raw", "mlp", "shuffle", "timed"):
            for endpoint in ("pred", "coverage"):
                comparisons[f"{name}_flow-{key}_{endpoint}"] = paired(
                    data["flow"][endpoint], data[key][endpoint], rows)
    write_json(run.out/"paired.json", comparisons)
    def score(k, metric="oracle", panel="main"):
        return results[panel][k]["scores"][metric]
    tests = dict(coverage=score("flow") >= max(score("raw"), score("mlp"))+6,
                 timed=score("flow") > score("timed"),
                 large=score("flow", panel="large") >= max(score(a, panel="large") for a in ("raw", "mlp"))+2,
                 strict=score("flow", "exact_count") >= max(score(a, "exact_count") for a in ("raw", "mlp"))-2,
                 shuffle=score("flow") >= score("shuffle")+3, retention=delta["flow"] <= .15)
    gain = score("flow")-score("raw")
    seconds = results["main"]["flow"]["bill"]["seconds"]-results["main"]["raw"]["bill"]["seconds"]
    return dict(arms=results, gates=tests, matched=matched, retention_delta=delta,
                seconds_per_extra_hit=seconds/gain if gain > 0 else None,
                verdict=("Go" if all(tests.values()) else "No-Go") if matched else "indeterminate")


def pilot_b(run):
    panel, large, perm = panels(run)
    panels_by_name = dict(main=[run.val[i] for i in panel], large=[run.val[i] for i in large])
    write_json(run.out/"panels.json", dict(main=panel, large=large, permutation=perm, seed=SEED))
    run.status("cache")
    inputs = dataset(run)
    ix, _, z = inputs
    write_json(run.out/"cache.json", dict(count=len(ix), indices=digest_json(ix), bytes=z.numel()*2,
               shape=list(z.shape), dtype=str(z.dtype), device="host RAM", overlap=0))
    run.align.cpu()
    torch.cuda.empty_cache()
    run.status("raw_live")
    baseline = run.retention(original=True)
    original = {k: benchmark(run, rows)[0] for k, rows in panels_by_name.items()}
    write_json(run.out/"raw.json", original)
    plan = adapt(run, inputs)
    gate = diagnostic(run, panel, perm, panels_by_name["main"], plan)
    report = dict(gate1=gate, frozen_nll=baseline, gate2=None)
    if not gate["passed"]:
        return dict(report, verdict="No-Go", stop="Gate 1")
    run.teacher.cpu()
    torch.cuda.empty_cache()
    report["gate2"] = gate2(run, panels_by_name, original, inputs, baseline)
    return dict(report, verdict=report["gate2"]["verdict"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    from m10_pilots import smoke
    smoke()
