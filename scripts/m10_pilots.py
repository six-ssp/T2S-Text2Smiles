"""M10-A natural-list calibration and validation-only controls; independent pilot entry."""
import argparse
from collections import Counter
from contextlib import contextmanager
from copy import copy
import math
from multiprocessing import get_context
import os
import random
import sys
import time
import traceback

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
import torch
from torch import nn

from m10_common import (Firewall, NEURO, ROOT, Run, SEED, _check, clock, cost, digest_json,
                        graph_info, guard_open, index, lossless, metrics, normalize_text, old,
                        paired, read, read_pt, require, seq_lp, start_cost, vae, write_json)
from t2s.models.dual_space_generator import DualSpaceChemGenerator, EOSCalibration
from t2s.models.latent_flow_plan import SharedPlan
from t2s.utils.config import resolve_amp_dtype


# Locked unadapted retention reference. Do not run the bridge during A.
RETENTION_BASE = .319421


def list_loss(base, residual, gold):
    if not gold.any():
        return residual.sum()*0
    logq = (base.detach()+residual).log_softmax(0)
    return -logq[gold].logsumexp(0)


def gate1(true, null, shuffled, shift):
    return true >= max(null, shuffled)+13 and shift > 0


@contextmanager
def _replay_precision(run, historical):
    """Only the frozen validation stack sees this AMP factory. Never change Run.amp."""
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    require(run.pilot == "a" and run.dtype == torch.float16 and
            not (matmul.allow_tf32 or cudnn.allow_tf32), "Unexpected pilot precision")
    if not historical:
        yield
        return
    dtype, scale = resolve_amp_dtype("bf16", "cuda")
    require(not scale and "A800" in torch.cuda.get_device_name(), "Historical replay requires A800")
    saved = run.data.amp
    try:
        matmul.allow_tf32 = cudnn.allow_tf32 = True
        run.data.amp = lambda: torch.amp.autocast("cuda", dtype=dtype)
        yield
    finally:
        run.data.amp = saved
        matmul.allow_tf32 = cudnn.allow_tf32 = False


@torch.no_grad()
def old_stack(run, rows):
    """Frozen v3 + Align replay; no external signal is written to the proposal bank."""
    import m6_fusion as v1
    from m6_runtime import _consensus
    from m7_fusion import choose
    from m7_verifier import describe_bank, encode_prompt
    import m9_2_verifier as v3
    from eval_onmanifold_rerank import reencode
    from train_align_v5 import embed_text

    bank = run.bank.copy()
    text = embed_text(run.align, rows, projected=True)
    data = copy(run.data)
    data.proj = run.align.project.chem_proj
    bank["cos"], mask = reencode(data, bank["groups"], text.cuda(), workers=run.pool)
    require(torch.equal(mask, bank["scorable"]), "Scorable mask drift")
    bank["mbr"] = torch.tensor(run.pool.map(_consensus, bank["groups"], 8))
    state = read_pt(run.root/NEURO)
    tok, model = v3.build(run.root, state["config"], False)
    model.load_state_dict(state["model"])
    model.cuda().eval().requires_grad_(False)
    prompts = [encode_prompt(tok, r["text"]) for r in rows]
    pairs, info = v1._pairs(bank["groups"], mask.tolist(), prompts, describe_bank(bank, run.pool), ())
    scores = torch.zeros_like(mask, dtype=torch.float)
    pairs.sort(key=lambda p: sum(map(len, p[0])))
    for batch in vae.batches(pairs, 64):
        inputs = v1.collate_pairs([r[0] for r in batch], tok, v1.SYMBOLS, "cuda")
        with data.amp():
            values = model(**inputs)
        require(values.isfinite().all(), "Nonfinite reference scores")
        for (_, i, js), value in zip(batch, values.tolist(), strict=True):
            scores[i, js] = value
    return choose(bank, run.val_record["rules"]["neuro"], v1.standardize(scores, mask)), info


def free(row, raw):
    # The historical trace has no tokens. These are path-slot masses, not distinct-token claims.
    graphs = list(dict.fromkeys(filter(bool, row)))
    if not graphs:
        return [""]*3
    prob = torch.tensor(raw, dtype=torch.float64).softmax(0).tolist()
    weights = [sum(p for s, p in zip(row, prob) if s == g) for g in graphs]
    result = [graphs[int(np.argmax(weights))]]
    for gen in (metrics.MORGAN, metrics.CHIRAL):
        fp = [gen.GetFingerprint(Chem.MolFromSmiles(g)) for g in graphs]
        utility = [np.dot(DataStructs.BulkTanimotoSimilarity(f, fp), weights) for f in fp]
        result.append(graphs[int(np.argmax(utility))])
    return result


def bases(group, lp):
    best = {}
    for s, v in zip(group, lp, strict=True):
        if s:
            best[s] = max(best.get(s, -math.inf), v)
    return best


def controls(run, rows, legacy_replay_bf16=False):
    run.status("reference_replay")
    bank = run.bank
    groups = bank["groups"]
    pred = dict(raw=[g[0] for g in groups], drop=[g[0] for g in run.trace("dropped_raw16")["groups"]])
    ref = [r["smiles"] for r in rows]
    hits = {k: metrics.quick(v, ref)["exact_count"] for k, v in pred.items()}
    hits.update(oracle=metrics.oracle(groups, ref)["exact_count"])
    sealed = dict(raw=249, drop=251, stack=275, oracle=369)
    audit = dict(sealed=sealed, replays={}, pilot_amp="fp16", pilot_tf32=False)
    for historical in ([False, True] if legacy_replay_bf16 else [False]):
        precision = "bf16" if historical else "fp16"
        with _replay_precision(run, historical):
            stack, verifier = old_stack(run, rows)
        require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
                and run.dtype == torch.float16, "Precision leaked from reference")
        score = metrics.quick(stack, ref)
        if historical:
            audit["changed_rows"] = sum(a != b for a, b in zip(stack, pred["stack"], strict=True))
        pred["stack"] = stack
        hits["stack"] = score["exact_count"]
        audit["replays"][precision] = dict(hits=hits.copy(), verifier=verifier, tf32=historical,
            morgan=score["morgan_fts"], predictions_sha256={k: digest_json(v) for k, v in pred.items()})
        audit.update(hits=hits.copy(), precision=precision, matched=hits == sealed)
        write_json(run.out/"replay.json", audit)
        run.status("replay_scored", precision=precision, hits=hits)
    require(hits == sealed, f"Replay mismatch: {hits}")
    control = [free(row, raw) for row, raw in zip(groups, bank["raw_logp"].tolist())]
    pred.update(zip(("map_slots", "mbr", "chiral_mbr"), map(list, zip(*control))))
    run.status("free_controls", hits=hits)
    return pred


@torch.no_grad()
def build_lists(run):
    counts = Counter()
    prompts = Counter(normalize_text(r["text"]) for r in run.train)
    rng = random.Random(SEED)
    eligible = []
    for fold in "AB":
        folder = run.root/"runs"/(old.FOLD+fold)
        bank, seal = read_pt(folder/"bank.pt"), read(folder/"seal.json")
        _check(bank, 4096, 16, .6)
        require(bank["identity"] == seal["identity"] and len(set(bank["indices"])) == 4096
                and digest_json(bank["indices"]) == bank["identity"]["indices"], "OOF index drift")
        for i, g, lp in zip(bank["indices"], bank["groups"], bank["logp"].tolist(), strict=True):
            row = run.train[i]
            require(old.fold_of(row["inchikey"]) == fold, "In-fold anchor")
            if row["smiles"] not in g:
                continue
            counts[fold] += 1
            if i in run.allowed and prompts[normalize_text(row["text"])] == 1:
                eligible.append((i, bases(g, lp), g.index(row["smiles"])+1))
        require(counts[fold] == seal["deep_oof_natural_hits"], "Changed natural coverage")
    require(counts == {"A": 2759, "B": 2830}, "Wrong natural hits")
    rng.shuffle(eligible)
    run.status("audit_graphs", natural=dict(counts), eligible=len(eligible))
    graphs = list(dict.fromkeys(s for _, group, _ in eligible for s in group))
    encoded = run.pool.map(graph_info, graphs, 32)
    safe = {}
    for s, (key, sf) in zip(graphs, encoded):
        ids = run.ids(sf)
        if run.guard.allowed(key) and ids:
            safe[s] = (key, ids)
    examples = []
    anchors = set()
    for i, group, rank in eligible:
        row = run.train[i]
        gold = row["smiles"]
        if gold not in safe or safe[gold][0] != row["inchikey"] or row["inchikey"] in anchors:
            continue
        keep = {safe[gold][0]: gold}
        for s in group:
            if s in safe:
                keep.setdefault(safe[s][0], s)
        if len(keep) < 2:
            continue
        require(run.guard.distinct(list(keep)), "Leaking or duplicate label")
        anchors.add(row["inchikey"])
        examples.append((i, group, rank, list(keep.values())))
        if len(examples) == 4096+64:
            break
    size = min(4096, (len(examples)-64)//16*16)
    require(size >= 16, "Insufficient compliant natural lists")
    hold, examples = examples[size:size+64], examples[:size]
    held_keys = {run.train[i]["inchikey"] for i, *_ in hold}
    examples = [(i, b, r, [s for s in g if safe[s][0] not in held_keys]) for i, b, r, g in examples]
    examples = [e for e in examples if len(e[-1]) > 1]
    examples = examples[:len(examples)//16*16]
    require(examples, "Empty negatives after key holdout")
    used = list(dict.fromkeys(s for *_, g in examples+hold for s in g))
    run.status("align_mining", graphs=len(used))
    vectors = []
    for chunk in vae.batches(used, 2048):
        z = run.means([safe[s][1] for s in chunk])
        with run.amp():
            emb = run.align.project.encode_chem(z.float().cuda())
        require(emb.isfinite().all(), "Nonfinite mining features")
        vectors.extend(emb.float().cpu().unbind())
    vec = dict(zip(used, vectors))
    arms = dict(uniform=[], near=[], hold=[])
    audit = []
    for j, (i, group, rank, g) in enumerate(examples+hold):
        gold, neg = g[0], g[1:]
        sim = {s: float(vec[s] @ vec[gold]) for s in neg}
        record = dict(index=i, rank=rank, available=len(g), raw_correct=rank == 1,
                      gold_b=group[gold], holdout=j >= len(examples))
        for name in (["hold"] if record["holdout"] else ["uniform", "near"]):
            selected = (sorted(neg, key=sim.get, reverse=True) if name == "near"
                        else rng.sample(neg, len(neg)))[:7]
            order = [gold]+selected
            rng.shuffle(order)
            record[name] = dict(size=len(order), position=order.index(gold),
                                mean_cos=sum(sim[x] for x in selected)/len(selected),
                                graph_order=digest_json(order))
            arms[name].append((i, [safe[s][1] for s in order], [group[s] for s in order],
                               order.index(gold)))
        audit.append(record)
    write_json(run.out/"lists.json", dict(natural=dict(counts), eligible=len(eligible),
               distinct_before=len(graphs), safe=len(safe), protected_overlap=0,
               duplicate_labels=0, train=len(examples), holdout=len(hold), groups=audit))
    return arms


def a_loss(net, head, context, examples, eos):
    owners, ids, scores, gold = [], [], [], []
    for i, (_, group, b, label) in enumerate(examples):
        gold.append(len(ids)+label)
        owners.extend([i]*len(group))
        ids.extend(group)
        scores.extend(b)
    seq = old.padded(ids, context[0].device)
    ctx = index(context, owners)
    hidden = net.prefix_hidden(*ctx, seq)
    residual = head(net.eos_hidden(*ctx, seq, eos, hidden=hidden))
    lp = seq_lp(net, ctx, seq, hidden)
    win = torch.zeros_like(lp, dtype=torch.bool)
    win[gold] = True
    base = lp.new_tensor(scores)
    ce = -lp[win].sum()/seq[win, 1:].ne(0).sum()
    losses = []
    for start, (_, group, _, label) in zip(gold, examples):
        sl = slice(start-label, start-label+len(group))
        losses.append(list_loss(base[sl], residual[sl], win[sl]))
    rank = torch.stack(losses).mean()
    return ce+rank, dict(ce=ce, list_loss=rank, winner=lp[win].mean(), loser=lp[~win].mean(),
                         mean_abs_d=residual.abs().mean())


@torch.no_grad()
def reread(run, head, ctx, lists, enc):
    owners, ids, positions = [], [], []
    for i, choices in enumerate(lists):
        for s in choices:
            if enc[s]:
                owners.append(i)
                ids.append(enc[s])
                positions.append((i, s))
    d = {}
    for sl in vae.batches(list(range(len(ids))), 96):
        seq = old.padded([ids[j] for j in sl], "cuda")
        h = run.net.eos_hidden(*index(ctx, [owners[j] for j in sl]), seq, run.tok.eos_id)
        for j, v in zip(sl, head(h).tolist()):
            require(math.isfinite(v), "Nonfinite EOS score")
            d[positions[j]] = v
    return [max(b, key=lambda s: b[s]+d.get((i, s), 0.), default="") for i, b in enumerate(lists)]


@torch.no_grad()
def rescore(run, rows, head, live=False):
    # The shuffled control is timed separately and cannot affect live likelihoods.
    order = sorted(range(len(rows)), key=[len(x) for x in run.align.tokenize(rows)].__getitem__)
    shuffle = [rows[(i+193) % len(rows)] for i in range(len(rows))]
    candidates, pred, zero, shuffled = {}, {}, {}, {}
    elapsed, missing, total, unique_paths = [], 0, 0, 0
    start_cost()
    peak = 0
    with run.amp():
        for ix in vae.batches(order, 32):
            start = clock()
            ctx = run.context([rows[i] for i in ix])
            if live:
                paths, scores, trace = run.beam(ctx, 16)
                require(scores.isfinite().all(), "Bad proposal scores")
                paths = paths.tolist()
                unique_paths += sum(len(set(map(tuple, g))) for g in paths)
                flat = run.strings([p for g in paths for p in g])
                groups = list(vae.batches(flat, 16))
            else:
                groups = [run.bank["groups"][i] for i in ix]
                scores = run.bank["logp"][ix]
            lists = [bases(g, v) for g, v in zip(groups, scores.tolist())]
            strings = list(dict.fromkeys(s for b in lists for s in b))
            enc = {s: run.ids(sf) for s, sf in zip(strings, run.pool.map(lossless, strings, 8))}
            total += sum(map(len, lists))
            missing += sum(not enc[s] for b in lists for s in b)
            pred.update(zip(ix, reread(run, head, ctx, lists, enc)))
            elapsed.append(clock()-start)
            peak = max(peak, torch.cuda.max_memory_allocated())
            candidates.update(zip(ix, groups))
            zero.update(zip(ix, [max(b, key=b.get, default="") for b in lists]))
            if live:
                shuffled_ctx = run.context([shuffle[i] for i in ix])
                shuffled.update(zip(ix, reread(run, head, shuffled_ctx, lists, enc)))
                torch.cuda.reset_peak_memory_stats()
    telemetry = cost(clock()-sum(elapsed), len(rows), elapsed)
    telemetry.update(peak_gib=peak/2**30, fallback=missing, total=total, distinct_paths=unique_paths)
    def restore(d):
        return [d[i] for i in range(len(d))]
    return restore(pred), restore(candidates), restore(zero), restore(shuffled) if live else None, telemetry


def pilot_a(run, legacy_replay_bf16=False):
    rows = run.val[:512]
    pred = controls(run, rows, legacy_replay_bf16)
    arms = build_lists(run)
    # Keep only tokenizer and padding helpers. Physically remove all external modules.
    del run.teacher, run.align.text, run.align.project, run.net.bridge
    torch.cuda.empty_cache()
    report = dict(frozen_nll=RETENTION_BASE, null_nll=run.retention(), arms={}, telemetry={},
                  primary="near", amp="fp16", tf32=False, bridge=False, list_weight=1.,
                  graph_map="raw beam-slot probability; token paths unavailable",
                  shuffle_offset=193, seed=SEED)
    for arm in ("uniform", "near"):
        run.reset()
        head = EOSCalibration(run.net.lm_head.in_features).cuda()
        def loss(step, micro):
            j = 16*step+8*micro
            ex = arms[arm][j:j+8]
            ctx = run.context([run.train[i] for i, *_ in ex])
            return a_loss(run.net, head, ctx, ex, run.tok.eos_id)
        run.fit(arm, head, len(arms[arm])//16, loss, accum=2, order=[x[0] for x in arms[arm]])
        run.status("fixed", arm=arm)
        with torch.no_grad(), run.amp():
            hold = []
            for ex in vae.batches(arms["hold"], 8):
                ctx = run.context([run.train[i] for i, *_ in ex])
                hold.append({k: float(v) for k, v in a_loss(run.net, head, ctx, ex, run.tok.eos_id)[1].items()})
            report[arm+"_holdout"] = hold
        pred[arm], _, _, _, report["telemetry"][arm] = rescore(run, rows, head)
        report[arm+"_nll"] = run.retention()
    run.status("live_near")
    pred["live"], groups, pred["d0"], pred["shuffle"], report["telemetry"]["live"] = rescore(
        run, rows, head, live=True)
    run.status("paired_analysis")
    for key, out in pred.items():
        group = (groups if key in ("live", "d0", "shuffle") else
                 run.trace("dropped_raw16")["groups"] if key == "drop" else run.bank["groups"])
        report["arms"][key] = run.evaluate(rows, out, group)
    stats = report["arms"]
    live = stats["live"]
    n = live["exact_count"]
    tests = dict(fixed=stats["near"]["exact_count"] >= 270, live=n >= 272, coverage=live["oracle"] >= 364,
                 gain=n-stats["d0"]["exact_count"] >= 10, shuffle=n-stats["shuffle"]["exact_count"] >= 5,
                 retention=report["near_nll"]-RETENTION_BASE <= .15,
                 validity=live["validity"] >= stats["stack"]["validity"]-.005)
    strong = n >= 276 and live["oracle"] >= 369
    report.update(gates=tests, verdict=("Strong Go" if strong else "Go") if all(tests.values()) else "No-Go")
    comparisons = [(k, b) for k in pred for b in ("raw", "stack") if k != b]
    comparisons.extend([("near", "uniform"), ("live", "d0"), ("live", "shuffle")])
    paired_stats = {a+"-"+b: paired(pred[a], pred[b], rows) for a, b in comparisons}
    ref = [r["smiles"] for r in rows]
    def coverage(g):
        return [s if s in group else "" for s, group in zip(ref, g)]
    paired_stats["oracle_live-raw"] = paired(coverage(groups), coverage(run.bank["groups"]), rows)
    write_json(run.out/"paired.json", paired_stats)
    hits = {k: [int(metrics.canonical(x) == metrics.canonical(y)) for x, y in zip(p, ref, strict=True)]
            for k, p in pred.items()}
    require(all(sum(v) == stats[k]["exact_count"] for k, v in hits.items()), "Strict audit mismatch")
    write_json(run.out/"hits.json", hits)
    return report


def smoke():
    from t2s.models import PerceiverChemVAE
    from t2s.utils.config import load_config

    class Text(nn.Embedding):
        def forward(self, ids, mask):
            seq = super().forward(ids)
            return seq.mean(1), seq

    torch.set_num_threads(2)
    cfg = load_config(vae.ROOT/"configs/smoke_cpu.yaml")
    va = PerceiverChemVAE(21, d_model=32, max_len=cfg["data"]["max_mol_len"], n_heads=2, d_ff=48,
                          num_latents=4, latent_dim=6, n_enc_layers=1, n_dec_layers=2)
    ids = torch.tensor([[1, 5, 2, 0], [1, 6, 3, 2]])
    for name in ("a", "b"):
        net = DualSpaceChemGenerator(va, Text(20, 12), 12, 0., 1.).eval().requires_grad_(False)
        net.decoder.layers.requires_grad_(True)
        extra = EOSCalibration(32) if name == "a" else SharedPlan(net)
        params = [*net.decoder.parameters(), *extra.parameters()]
        opt = torch.optim.AdamW(params)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            ctx = net.memory(ids, ids.ne(0), skip_bridge=True)
            if name == "a":
                ex = [(i, ids.tolist(), [-2., -3.], i) for i in range(2)]
                loss = a_loss(net, extra, ctx, ex, 2)[0]
            else:
                z = torch.randn(2, 4, 6)
                v = extra.velocity(net, ctx, z, torch.rand(2))
                loss = (v-z).square().mean()-seq_lp(net, extra.memory(net, ctx, v), ids).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--pilot", choices=("a", "b"))
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--legacy-replay-bf16", action="store_true",
                        help="A only: repeat frozen validation stack at historical precision")
    args = parser.parse_args()
    if args.legacy_replay_bf16 and (args.pilot != "a" or args.smoke_test):
        parser.error("historical precision is restricted to the A reference replay")
    if args.smoke_test:
        return smoke()
    require(args.pilot and args.auto_resume and os.environ["WORK_ROOT"] == str(ROOT), "Use m10_job.sh")
    sys.addaudithook(guard_open)
    RDLogger.DisableLog("rdApp.*")
    run = Run(args.pilot, ROOT, float(os.environ["M10_START"]))
    try:
        with get_context("fork").Pool(8) as pool:
            run.load(pool)
            if args.pilot == "a":
                report = pilot_a(run, args.legacy_replay_bf16)
            else:
                from m10_b import pilot_b
                report = pilot_b(run)
            write_json(run.out/"metrics.json", report)
        run.status("complete", verdict=report["verdict"])
    except Exception as exc:
        run.status("indeterminate", error=str(exc), traceback=traceback.format_exc()[-3000:])
        raise


if __name__ == "__main__":
    main()
