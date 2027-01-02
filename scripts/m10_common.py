"""M10 validation-only runtime. No M9 catch-all loaders (some hash held-out splits)."""
from collections import Counter
from functools import partial
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import torch
from torch.nn import functional as F

import m6_metrics as metrics
from m6_fold_bank import digest_json, _check
from m6_splits import normalize_text
from m9_data import CORPUS, VOCAB, read_rows, sha, space, write_json
import train_m9_2 as old
from stage2_data import atomic_save, read_pt, vae
from train_align_v5 import AlignmentV5, tokenizer_hash
from t2s.utils.chemistry import (smiles_to_inchikey, smiles_to_selfies, selfies_to_canonical_smiles,
                                 canonicalize_smiles)
from t2s.utils.config import resolve_amp_dtype, set_seed

SEED = 42
ROOT = Path("/root/autodl-tmp/t2s_work")
LOCK = "3174cd67a335dd69bfa1a932add88a575eed005abafaabf7a0d1dd1a6a144253"
VAL = "runs/stage9_m9_2"
GEN = "checkpoints/stage9_2_dualspace_large/best.pt"
NEURO = "checkpoints/stage9_verifier_v3/neuro_symbolic_v3/best.pt"


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def guard_open(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0]).lower().replace("\\", "/")
        if any(x in name for x in ("test_rdkit", "test_len", "chebi_predictions", "pcdes_predictions",
                                    "chebi20/test", "/chebi_raw", "/pcdes", "/stage9_m9_3/", "/stage9_3_")):
            raise PermissionError("Held-out input prohibited")


class Firewall:
    def __init__(self, keys, blocks, cids):
        self.keys = set(keys)
        self.blocks = set(blocks)
        self.cids = set(map(str, cids))

    def allowed(self, key, cid=None):
        return bool(key and key not in self.keys and key.split("-")[0] not in self.blocks
                    and (cid is None or str(cid) not in self.cids))

    def distinct(self, keys):
        return len(keys) == len(set(keys)) and all(map(self.allowed, keys))


def preflight(root, pilot):
    pins = {}

    def check(path, expected):
        actual = sha(root/path)
        require(actual == expected, "SHA mismatch: " + str(path))
        pins[str(path)] = actual

    def sealed(path, expected):
        check(path, expected)
        return read(root/path)

    folder = root/VAL
    require((folder/"weights.lock.sha256").read_text().strip() == LOCK, "Wrong validation lock")
    lock = sealed(VAL+"/weights.json", LOCK)
    src = lock["source"]
    val = sealed(VAL+"/validation.json", lock["validation_sha256"])
    require((folder/"validation.sha256").read_text().strip() == lock["validation_sha256"]
            and val["rules"] == lock["rules"] and val["count"] == 512, "Validation drift")
    report = sealed("runs/"+old.SFT+"/metrics.json", src["training"])
    require(report["training_complete"] and report["leaders"]["deep"]["guard_pass"]
            and report["best_sha256"] == src["generator"] and report["source"]["deep"] == 26155
            and not any(report["source"]["overlap"].values()), "Deep provenance")
    check(GEN, src["generator"])
    if pilot == "a":
        check(NEURO, src["verifier"]["neuro_symbolic_v3"])
    for path, pin in list(old.PINS.items())[:3]:
        require(pin == report["source"]["pins"][path], "XL/Align drift")
        check(path, pin)
    manifest = sealed("runs/stage9_corpus/manifest.json", old.enum.CORPUS_SHA)
    require(manifest["complete"] and not any(any(x.values()) for x in manifest["overlap"].values()),
            "Invalid corpus overlap audit")
    check("runs/stage9_corpus/deny_keys.json", manifest["deny_sha256"])
    for name in (VOCAB, "val_len256.jsonl.gz", "retention_m9.jsonl.gz", "paired.jsonl.gz"):
        check(CORPUS/name, manifest["sha256"][name])
    enum = sealed(old.enum.CACHE/"manifest.json", report["source"]["enum_sha256"])
    check(old.enum.CACHE/"blocked.json", enum["blocked_sha256"])
    check(old.enum.TRAIN, enum["source"]["train"])
    for fold in "AB":
        base = "runs/"+old.FOLD+fold+"/"
        seal = sealed(base+"seal.json", src["groups"]["seals"][fold])
        teacher = sealed(base+"metrics.json", seal["metrics_sha256"])
        require((root/base/"seal.sha256").read_text().strip() == pins[base+"seal.json"]
                and seal["enum"] == pins[str(old.enum.CACHE/"manifest.json")]
                and not any(seal["overlap"].values()) and not seal["held_out_keys_in_deep_updates"]
                and teacher["source"]["held_out_fold"] == seal["fold"] == fold
                and teacher["source"]["broad_sha256"] == report["leaders"]["broad"]["sha256"]
                and teacher["training_complete"] and teacher["epoch"] == 20, "Bad OOF lineage")
        check(base+"bank.pt", seal["bank_sha256"])
    for name in ("raw16", "dropped_raw16"):
        path = VAL+"/val_"+name+".progress"
        cursor = sealed(path+".json", val["cursors"][name])
        identity = cursor["setup"]["identity"]
        require(identity["split"] == "val" and identity["prompts"] == val["prompts_sha256"]
                and identity["source"] == digest_json(src) and identity["mode"] == 0
                and identity["alpha"] == .6 and identity["width"] == 16, "Wrong validation trace")
        for j, part in enumerate(cursor["parts"]):
            check(f"{path}_{j}.pt", part["sha256"])
    return val, pins


def graph_info(s):
    """Graph-only worker for training; no label-dependent edits or truncation."""
    key = smiles_to_inchikey(s)
    return key, lossless(s)


def lossless(s):
    sf = smiles_to_selfies(s)
    return sf if sf and selfies_to_canonical_smiles(sf) == s else None


def decode(tok, seq):
    sf = tok.decode(seq)
    return "" if "<unk>" in sf else selfies_to_canonical_smiles(sf) or ""


def error(a, b):
    if not a:
        return "invalid"
    x, y = map(Chem.MolFromSmiles, (a, b))
    if Chem.MolToSmiles(x, False) == Chem.MolToSmiles(y, False):
        return "stereo"
    if rdMolDescriptors.CalcMolFormula(x) == rdMolDescriptors.CalcMolFormula(y):
        return "same_formula"
    def atoms(m):
        return Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum() > 1)
    u, v = atoms(x), atoms(y)
    dif = (u-v)+(v-u)
    if set(dif) == {"C"} and dif["C"] in (1, 2):
        return "carbon"
    return "atom" if sum(dif.values()) == 1 else "other"


def paired(pred, base, rows):
    ref = [r["smiles"] for r in rows]
    out = metrics.compare(pred, base, ref, [r["text"] for r in rows])
    for k, a, b in (("won", pred, base), ("lost", base, pred)):
        out[k] = dict(Counter(error(y, z) for x, y, z in zip(a, b, ref, strict=True)
                              if metrics.canonical(x) == metrics.canonical(z) != metrics.canonical(y)))
    return out


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def start_cost():
    torch.cuda.reset_peak_memory_stats()
    return clock()


def cost(t0, n, batches):
    secs = clock()-t0
    return dict(seconds=secs, ms_per_prompt=1000*secs/n,
                batch_ms_p50_p95=(1000*np.percentile(batches, [50, 95])).tolist(),
                peak_gib=torch.cuda.max_memory_allocated()/2**30)


def repeat(context, k):
    return tuple(x.repeat_interleave(k, dim=0) for x in context)


def index(context, idx):
    return tuple(x[idx] for x in context)


def seq_lp(net, context, ids, hidden=None):
    target = ids[:, 1:]
    logits = (net._prefix_logits(*context, ids[:, :-1]) if hidden is None
              else net.lm_head(hidden[:, :-1]))
    lp = logits.float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return lp.masked_fill(target.eq(net.pad_id), 0).sum(1)


class Run:
    def __init__(self, pilot, root, start):
        self.pilot, self.root, self.start = pilot, root, start
        self.name = "stage10_pilot_"+pilot
        self.out, self.save = [root/x/self.name for x in ("runs", "checkpoints")]
        self.latest = self.save/"latest.pt"
        for path in (self.out, self.save):
            require(path.resolve() == path, "Not a private output path")
            path.mkdir(exist_ok=True, parents=True)
        self.min_free = float("inf")

    def status(self, phase, **details):
        free = shutil.disk_usage(self.root).free/2**30
        self.min_free = min(self.min_free, free)
        event = dict(pilot=self.pilot, phase=phase, start=self.start, elapsed_s=time.time()-self.start,
                     free_gib=free, min_free_gib=self.min_free, cap_s=9900, **details)
        write_json(self.out/"status.json", event)
        print(json.dumps(event), flush=True)
        if phase not in ("complete", "indeterminate"):
            space(self.root, .55)
            if time.time() > self.start + 9840:
                raise TimeoutError("Pilot budget reached")

    def load(self, workers):
        self.pool = workers
        self.status("preflight")
        self.val_record, self.pins = preflight(self.root, self.pilot)
        self.base = self.pins[GEN]
        write_json(self.out/"preflight.json", dict(sha256=self.pins, seed=SEED,
                   revision=os.environ["T2S_REVISION"], scope="validation-only",
                   frozen_val512_retrieval=self.val_record["retrieval"]))
        self.status("sealed")
        require("A800" in torch.cuda.get_device_name(), "Expected A800")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        self.dtype, scale = resolve_amp_dtype("fp16", "cuda")
        require(self.dtype == torch.float16 and scale, "FP16 AMP required")
        set_seed(SEED)
        root = self.root
        xl, stats, align = list(old.PINS)[:3]
        state = read_pt(root/align)
        stats = read_pt(root/stats)
        require(stats["stage1_sha256"] == self.pins[xl] and state["extra"]["phase"] == "hard",
                "Different normalization or Align selection")
        cfg = state["config"]
        d = SimpleNamespace(root=root, device=torch.device("cuda"), cfg=cfg, smoke=False,
                            amp=self.amp, vae_path=root/xl, mean=stats["z_mean"].cuda(),
                            std=stats["z_std"].cuda().clamp_min(1e-3))
        self.align = AlignmentV5(d).eval().requires_grad_(False)
        self.align.load_state_dict(state["model"])
        require(tokenizer_hash(self.align) == state["extra"]["provenance"]["tokenizer_sha256"],
                "Wrong tokenizer")
        del state
        self.tok = d.tok = vae.MoleculeTokenizer.load(root/CORPUS/VOCAB)
        self.teacher = old.encoder(self.tok, cfg, d.device, root/xl)
        self.net = old.generator(self.teacher, self.align, d, old.config()).eval().requires_grad_(False)
        deep = read_pt(root/GEN)
        require(deep["extra"]["phase"] == "deep" and deep["epoch"] == 42, "Wrong EMA")
        self.net.load_state_dict(deep["model"], strict=True)
        del deep
        self.initial = {k: p.detach().cpu().clone() for k, p in self.net.named_parameters()
                        if k.startswith(("decoder.layers.6.", "decoder.layers.7.", "from_latent.0."))}
        self.data = d
        self.status("membership")
        self.train, _ = old.enum.load(root, self.tok)
        self.val = list(read_rows(root, "val_len256"))
        self.ret = list(read_rows(root, "retention_m9"))
        for r in self.val+self.ret:
            # Keep M9's entire strict denominator, even when a reference has an OOV.
            # Never use those encodings as true plans or corrected candidate spellings.
            r["ids"] = self.tok.encode(r["selfies"], max_len=384)
            require(len(r["ids"]) == r["length"], "Truncated reference")
        require(all(self.tok.unk_id not in r["ids"] for r in self.ret), "Retention OOV")
        require(len(self.ret) == 512 and digest_json([r["text"] for r in self.val[:512]])
                == self.val_record["prompts_sha256"], "Changed validation prompts")
        deny = read(root/"runs/stage9_corpus/deny_keys.json")
        deep_blocked = set(read(root/old.enum.CACHE/"blocked.json"))
        keys = deep_blocked | set(deny["inchikeys"])
        blocks = set(deny["connectivity"]) | {k.split("-")[0] for k in keys}
        self.guard = Firewall(keys, blocks, deny["cids"])
        # Deep's historical seal covers the ChEBI contract, not the entire auxiliary
        # deny universe. Re-filter new updates against the broader union, never weaken it.
        train_keys = {r["inchikey"] for r in self.train}
        require(not deep_blocked.intersection(train_keys), "Deep seal overlap")
        self.allowed = {i for i, r in enumerate(self.train)
                        if self.guard.allowed(r["inchikey"], r.get("cid"))}
        require(not keys.intersection(self.train[i]["inchikey"] for i in self.allowed), "Pilot overlap")
        write_json(self.out/"firewall.json", dict(deep=len(self.train), legacy_overlap=0,
                   extra_denied_keys=len(keys & train_keys), after_all_guards=len(self.allowed),
                   remaining_overlap=0, protected_blocks=len(blocks), protected_keys=len(keys)))
        self.train_smiles = {r["smiles"] for r in vae.read_rows(root/old.enum.TRAIN)}
        self.union = self.train_smiles | {r["smiles"] for r in read_rows(root, "paired")}
        self.bank = self.trace("raw16")
        self.status("ready", train=len(self.train), allowed=len(self.allowed))

    def trace(self, name):
        require(name in ("raw16", "dropped_raw16"), "Unknown validation bank")
        cursor = self.root/VAL/("val_"+name+".progress.json")
        info = read(cursor)
        order = sorted(range(512), key=[len(x) for x in self.align.tokenize(self.val[:512])].__getitem__)
        require(info["setup"]["order_sha256"] == digest_json(order), "Changed batch ordering")
        chunks = [read_pt(cursor.with_name(cursor.stem+f"_{i}.pt"))
                  for i in range(len(info["parts"]))]
        perm = torch.tensor(order).argsort()
        rows = [row for chunk in chunks for row in chunk["groups"]]
        bank = {k: torch.cat([p[k] for p in chunks])[perm] for k in chunks[0] if k != "groups"}
        bank["groups"] = [rows[i] for i in perm.tolist()]
        _check(bank, 512, 16, .6)
        return bank

    def amp(self):
        require(self.dtype == torch.float16 and not torch.backends.cuda.matmul.allow_tf32
                and not torch.backends.cudnn.allow_tf32, "Expected FP16 pilot without TF32")
        return torch.amp.autocast("cuda", dtype=self.dtype)

    def ids(self, sf):
        if not sf or len(self.tok.tokenize(sf))+2 > 384:
            return None
        ids = self.tok.encode(sf, max_len=384)
        return ids if self.tok.unk_id not in ids and self.tok.decode(ids) == sf else None

    def inputs(self, rows):
        return self.align.inputs(self.align.tokenize(rows), range(len(rows)))

    def context(self, rows, original=False):
        return self.net.memory(*self.inputs(rows), skip_bridge=not original)

    def beam(self, context, width, *, trace_tokens=False):
        return self.net._beam_from_memory(context[1].long(), *context, self.tok.bos_id,
                                          self.tok.eos_id, width, .6, None, True, trace_tokens=trace_tokens)

    def strings(self, seqs):
        return self.pool.map(partial(decode, self.tok), seqs, 32)

    @torch.no_grad()
    def means(self, rows):
        # Keep FP16 standardized means only. No disk cache for text or evaluation plans.
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        zs = []
        for ix in vae.batches(order, 128):
            ids = old.padded([rows[i] for i in ix], "cuda")
            with self.amp():
                z, ok = self.net.canonical_targets(self.teacher, ids)
            require(ok.all() and z.half().isfinite().all(), "Bad XL targets")
            zs.append(z.half().cpu())
        return torch.cat(zs)[torch.tensor(order).argsort()]

    def reset(self):
        self.net.requires_grad_(False)
        with torch.no_grad():
            for name, p in self.net.named_parameters():
                if name in self.initial:
                    p.copy_(self.initial[name])
        self.net.decoder.layers[-2:].requires_grad_(True)
        set_seed(SEED)

    def evaluate(self, rows, pred, groups=None):
        ref = [r["smiles"] for r in rows]
        report = metrics.generation(pred, ref, self.train_smiles, self.union)
        if groups is not None:
            cov = [bool(metrics.canonical(g)) and metrics.canonical(g) in
                   {metrics.canonical(s) for s in group if s} for group, g in zip(groups, ref, strict=True)]
            report.update(oracle=sum(cov), selected=report["exact_count"]/max(1, sum(cov)),
                          unique_graphs=float(np.mean([len(set(g)-{""}) for g in groups])))
        return report

    @torch.no_grad()
    def retention(self, plans=None, original=False):
        nll, tokens = 0., 0
        with self.amp():
            for batch in vae.batches(self.ret, 32):
                ctx = self.context(batch, original)
                ids = old.padded([r["ids"] for r in batch], "cuda")
                ctxs = [ctx] if plans is None else plans(ctx)
                lp = torch.stack([seq_lp(self.net, c, ids) for c in ctxs])
                nll -= (lp.logsumexp(0)-math.log(len(ctxs))).sum().item()
                tokens += ids[:, 1:].ne(0).sum().item()
        require(math.isfinite(nll), "Bad retention NLL")
        return nll/tokens

    def fit(self, arm, extra, steps, batch_fn, *, accum=1, order, dec_lr=5e-6, lr=1e-4):
        """Only upper decoder + opt-in adapter parameters. Never serialize the base."""
        self.status("fit", arm=arm, steps=steps)
        params = {"base."+k: p for k, p in self.net.named_parameters() if p.requires_grad}
        params.update({"extra."+k: p for k, p in extra.named_parameters() if p.requires_grad})
        config = dict(base=self.base, arm=arm, steps=steps, accum=accum, dec_lr=dec_lr, lr=lr,
                      order=digest_json(order), seed=SEED, params=sum(p.numel() for p in params.values()))
        def apply(state):
            require(state["config"] == config and state["model"].keys() == params.keys(),
                    "Restart identity mismatch")
            with torch.no_grad():
                for k, p in params.items():
                    p.copy_(state["model"][k])

        final = self.save/(arm+".pt")
        if final.exists():
            require(sha(final) == read(self.out/(arm+".json"))["sha256"], "Delta changed")
            apply(read_pt(final))
            return
        opt = torch.optim.AdamW([dict(params=[p for k, p in params.items() if k.startswith("base.decoder")],
                                      lr=dec_lr),
                                 dict(params=[p for k, p in params.items() if not k.startswith("base.decoder")],
                                      lr=lr)], weight_decay=.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        log, t0 = [], start_cost()
        if self.latest.exists():
            state = read_pt(self.latest)
            apply(state)
            log = state["log"]
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            torch.cuda.set_rng_state(state["rng"])
            del state
        while len(log) < steps:
            step = len(log)
            opt.zero_grad(set_to_none=True)
            stats = Counter()
            for j in range(accum):
                with self.amp():
                    loss, terms = batch_fn(step, j)
                if not loss.isfinite() or not all(torch.isfinite(t) for t in terms.values()):
                    raise FloatingPointError("Nonfinite loss/diagnostic")
                scaler.scale(loss/accum).backward()
                for k, v in dict(terms, loss=loss).items():
                    stats[k] += float(v.detach())/accum
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.)
            if not norm.isfinite():
                scaler.update()
                if scaler.get_scale() < 1:
                    raise FloatingPointError("Nonfinite gradients")
                print("retry overflow", arm, step, scaler.get_scale())
                continue
            scaler.step(opt)
            scaler.update()
            sched.step()
            log.append(dict(step=step+1, **stats, norm=float(norm), scale=scaler.get_scale()))
            if len(log) % 25 == 0 or len(log) == steps or len(log) == 1:
                self.status("training", arm=arm, steps=steps, **log[-1])
            if len(log) % 100 == 0 or len(log) == steps:
                model = {k: p.detach().cpu() for k, p in params.items()}
                require(all(x.isfinite().all() for x in model.values()), "Nonfinite parameters")
                state = dict(model=model, config=config, epoch=int(len(log) == steps),
                             global_step=len(log), best_metric=None, ema=None)
                space(self.root, .35)
                atomic_save(dict(state, log=log, optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                                 scheduler=sched.state_dict(), rng=torch.cuda.get_rng_state()), self.latest)
                if len(log) == steps:
                    break
        model = {k: p.detach().cpu() for k, p in params.items()}
        atomic_save(dict(model=model, config=config, epoch=1, global_step=steps), final)
        write_json(self.out/(arm+".json"), dict(config=config, log=log, sha256=sha(final),
                   seconds_this_session=clock()-t0, peak_gib=torch.cuda.max_memory_allocated()/2**30))
        self.latest.unlink()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", required=True)
    parser.parse_args()
    from m10_pilots import smoke
    smoke()
