"""Frozen beam replay, validation-only policy selection and one sealed held-out trace."""
from importlib.metadata import version
from multiprocessing import get_context
import os
from pathlib import Path

import torch
from torch.nn import functional as F

import eval_m9_2 as legacy
import eval_m9_3 as domain
import m6_metrics as metrics
import m7_fusion as fusion
import m7_verifier as verifier
import unified_ranking as rank
import unified_train as training
from eval_onmanifold_rerank import reencode
from m6_fold_bank import digest_json, generate_bank
from m6_fusion import _pairs, shuffled
from m6_runtime import _consensus, LOCK
from m9_data import read_rows, sha
from prepare_m8_2_enum import eligible
from stage2_data import atomic_save, read_pt
from t2s.models.dual_space_generator import DualSpaceChemGenerator
from unified_train import align, pc, read, vae

sealed = legacy.sealed
PINS = dict(chebi20=(domain.OLD_LOCK, domain.OLD_REPORT),
            pcdes=("1738e3274eaf6b159a8f6a9ed11fb622202ae35cc0494375d490d9336f98226d",
                   "4be7e37ea979bf42a426f19bbd106862ef91e8db0db7a112e441b7a514a222f1"))
CONTRASTS = (("grid", "independent"), ("gate", "grid"), ("grid", "smiles"), ("grid", "align"),
             ("gate", "smiles"), ("gate", "align"))


def publish(folder, save, source, validation, gate):
    if (folder/"weights.lock.sha256").exists() or (folder/"test.started.json").exists():
        raise ValueError("Cannot select again")
    path = save/"gate.pt"
    if (folder/"validation.sha256").exists():
        old, digest = sealed(folder/"validation.json")
        if old["rules"] != validation["rules"] or old["gate"] != validation["gate"] or old["source"] != source:
            raise ValueError("Interrupted selection changed")
        if sha(path) != old["gate_sha256"]:
            raise ValueError("Changed gate")
    else:
        atomic_save(dict(model=gate.state_dict(), anchor_sha256=source["anchor_sha256"]), path)
        validation.update(source=source, gate_sha256=sha(path))
        _, digest = sealed(folder/"validation.json", validation)
    lock = dict(source=source, rules=validation["rules"], gate=validation["gate"]["selected"],
                gate_sha256=sha(path), validation_sha256=digest,
                criterion="val_512 exact hits, then bit Morgan, then first in fixed enumeration")
    return sealed(folder/"weights.json", lock, folder/"weights.lock.sha256")[1]


def check(folder, save, source, expected):
    lock, key = sealed(folder/"weights.json", seal=folder/"weights.lock.sha256")
    val, digest = sealed(folder/"validation.json")
    if (key != expected or lock["source"] != source or val["source"] != source or
            lock["validation_sha256"] != digest or val["rules"] != lock["rules"] or
            lock["gate"] != val["gate"]["selected"] or val["gate_sha256"] != lock["gate_sha256"] or
            sha(save/"gate.pt") != lock["gate_sha256"]):
        raise ValueError("Invalid validation lock or changed weights")
    return lock


def code_hash():
    return digest_json([legacy.source_hash(), training.training_hash(), sha(Path(__file__)),
                        sha(Path(rank.__file__)), sha(Path(domain.__file__))])


def test_keys(root, pcdes):
    # Identity-only firewall, not a decode or target score.
    if pcdes:
        strings = pc.lines(root, pc.SMILES, 15000)
        return {r["inchikey"] for r in pc.pcdes_block(strings[12000:]) if "inchikey" in r}
    source = "data/chebi20/test_rdkit.jsonl"
    if sha(root/source) != LOCK[source]:
        raise ValueError("Historical test source changed")
    return {r["inchikey"] for r in vae.read_rows(root/source)}


class Study(training.Experiment):
    inputs = training.chebi.Run.inputs
    smoke = False

    def __init__(self, root, branch, workers):
        super().__init__(root, branch)
        self.workers = workers
        reports = {role:self.load(role) for role in training.ROLES}
        self.archive = root/"runs"/(domain.RUN if self.pcdes else legacy.RUN)
        self.old, pin = sealed(self.archive/"weights.json", seal=self.archive/"weights.lock.sha256")
        src = self.old["source"]
        self.val_old, digest = sealed(self.archive/"validation.json")
        if (pin != PINS[branch][0] or digest != self.old["validation_sha256"] or
                src["generator"] != self.source["generator"] or src["smoke"] or
                any(version(k) != v for k,v in src["versions"].items())):
            raise ValueError("Independent reference changed")
        impl = training.pc_groups if self.pcdes else training.chebi_groups
        self.independent_training = {}
        for role, arm in zip(training.ROLES[1:], (impl.NEURO, impl.SMILES), strict=True):
            current = reports[role]
            prior = read(root/"runs"/impl.RUN/arm/"metrics.json")
            if (prior["best_sha256"] != src["verifier"][arm] or
                    prior["source"]["seals"] != current["data"]["seals"] or
                    [r["order_sha256"] for r in current["history"]] !=
                    [r["order_sha256"] for r in prior["history"]]):
                raise ValueError("OOF groups/order do not match historical controls")
            self.independent_training[role] = prior["history"]
        self.source.update(adapters={k:r["sha256"] for k,r in reports.items()},
                           archived_lock=pin, archived_metrics=PINS[branch][1], evaluation=code_hash())
        self.model.requires_grad_(False).eval()
        self.models = {fusion.SYMBOLS:self.model.verifier("verifier_neuro").eval(),
                       fusion.SMILES:self.model.verifier("verifier_smiles").eval()}
        d = self.data
        self.teacher = training.encoder(d.tok, d.cfg, d.device, d.vae_path)
        # The temporary, untouched generator is used only for the parity audit.
        original = align.AlignmentV5(align.Runtime(root, d.cfg, "cpu", False)).text
        self.net = DualSpaceChemGenerator(self.teacher, original, 1024, d.mean, d.std,
                                          self.c["chem_drop_prob"], 384).to(d.device)
        self.net.load_state_dict(self.state())
        self.net.eval().requires_grad_(False)
        self.original = self.net.text
        if training.tensor_hash(self.original) != self.source["anchor_sha256"]:
            raise ValueError("Generator state mismatch")
        self.net.text = self.model.anchor
        self.counts = self.model.accounting()
        common = (training.unified.count(self.net) - self.counts["base"] +
                  training.unified.count(self.teacher))
        self.counts["common_generator_and_vae"] = common
        self.counts["deployment"] = {
            k:dict(parameters=common+self.counts[k], fp32_bytes=4*(common+self.counts[k]))
            for k in ("independent", "grid", "gated")}
        self.model.gate.cpu()

    def checked(self, key):
        if self.source["evaluation"] != code_hash() or any(
                sha(self.save/(role+".pt")) != digest for role,digest in self.source["adapters"].items()):
            raise ValueError("Changed evaluation code or adapter")
        return check(self.folder, self.save, self.source, key)

    def old_trace(self, name, texts):
        data, digest = sealed(self.archive/(name+"_predictions.json"))
        old, pin = sealed(self.archive/"metrics.json")
        expected = old["trace"] if self.pcdes else old["traces"][name]
        if (pin != self.source["archived_metrics"] or digest != expected or
                data["identity"] != dict(corpus=name, weights_sha256=self.source["archived_lock"],
                                         prompts_sha256=digest_json(texts))):
            raise ValueError("Prediction pairing changed")
        return data, old

    @torch.no_grad()
    def parity(self, tokens, bank):
        max_hidden, max_logits = 0., 0.
        order = sorted(range(len(tokens)), key=lambda i:len(tokens[i]))
        for batch in vae.batches(order, 64):
            args = self.align.inputs(tokens, batch)
            with self.data.amp():
                pooled, states = self.original(*args)
                u, z = self.model.encode_text(*args, adapter=None)
                for x,y in ((states,z), (pooled,u)):
                    delta = (x.float()-y.float()).abs().max().item()
                    if not delta < 1.e-6:
                        raise ValueError("Context mismatch")
                    max_hidden = max(delta, max_hidden)
                if batch == order[:64]:
                    prefix = torch.full((len(batch), 1), self.data.tok.bos_id, device=u.device, dtype=torch.long)
                    self.net.text = self.original
                    try:
                        ref = self.net(*args, prefix)
                    finally:
                        self.net.text = self.model.anchor
                    max_logits = float((self.net(*args, prefix).float()-ref.float()).abs().max())
                    if not max_logits < 1.e-5:
                        raise ValueError("First-step logits mismatch")
        ids = order[:64]
        sample = generate_bank(self, self.net, dict(tokens=[tokens[i] for i in ids]), len(ids),
                               beam=16, workers=self.workers, slots=1024)
        diff = (sample["logp"].float()-bank["logp"][ids].float()).abs().max().item()
        if sample["groups"] != [bank["groups"][i] for i in ids] or not diff < 1.e-5:
            raise ValueError(f"Beam replay mismatch: {diff}")
        return dict(context_rows=len(tokens), max_hidden_error=max_hidden, first_logits_error=max_logits,
                    live_rows=ids, matched_draws=len(ids)*16, max_beam_score_error=diff)

    @torch.no_grad()
    def score(self, name, texts, archived=None):
        tokens = self.align.tokenize([dict(text=t) for t in texts])
        if name == "cal":
            progress = self.folder/"cal.progress.json"
            identity = dict(prompts=digest_json(texts), anchor=self.source["anchor_sha256"], width=16,
                            mode=0, alpha=.6)
        else:
            progress = self.archive/(name+"_raw16.progress.json")
            meta = read(progress)
            identity = dict(prompts=digest_json(texts), source=digest_json(self.old["source"]),
                            width=16, split=name, name="raw16", mode=0, drop=False, alpha=.6,
                            lock=None if name=="val" else self.source["archived_lock"])
            if (sha(progress) != archived["cursors"]["raw16"] or
                    len(meta["parts"]) != (len(texts)+255)//256 or meta["parts"][-1]["end"] != len(texts)):
                raise ValueError("Incomplete or changed historical cursor")
        bank = generate_bank(self, self.net, dict(tokens=tokens), len(texts), beam=16,
                             progress=progress, identity=identity, workers=self.workers, slots=1024)
        audit = dict(cursor_sha256=sha(progress))
        if name != "cal":
            if name != "val" and bank["groups"] != archived["groups"]:
                raise ValueError("Archived groups changed")
            audit["parity"] = self.parity(tokens, bank)
        pooled = []
        for idx in vae.batches(range(len(texts)), 64):
            with self.data.amp():
                pooled.append(self.model.encode_text(*self.align.inputs(tokens, idx))[0].float().cpu())
        bank["prompt"] = torch.cat(pooled)
        text = align.embed_text(self.align, [dict(text=t) for t in texts], projected=True)
        cos, mask = reencode(self.data, bank["groups"], text.to(self.data.device), workers=self.workers)
        if not torch.equal(mask, bank["scorable"]):
            raise ValueError("Re-encoding mask drift")
        votes = self.workers.map(_consensus, bank["groups"], 8)
        signals, telemetry, prompts, chem = verifier.score(bank, texts, self.models, self.tok, self.workers)
        eligible_pairs, counts = _pairs(bank["groups"], mask.tolist(), prompts, chem, ())
        abstain = torch.ones(len(texts), dtype=torch.bool)
        for _, i, _ in eligible_pairs:
            abstain[i] = False
        if any(telemetry[k]["abstained"] != int(abstain.sum()) for k in self.models):
            raise ValueError("Abstention mismatch")
        bank.update(cos=cos, mbr=torch.tensor(votes), signals=signals, abstain=abstain)
        if name == "val":
            diagnostics = dict(prompt_shuffle=(shuffled(prompts), ()), candidate_only=([[]]*len(texts), ()),
                               mask_stereo=(prompts, fusion.MASKS["stereo"]),
                               mask_comp=(prompts, fusion.MASKS["composition"]))
            for label,(prompt, hidden) in diagnostics.items():
                arm = fusion.SYMBOLS
                signals[label], telemetry[label] = verifier.verify(
                    bank, prompt, chem, self.models[arm], self.tok, arm, hidden=hidden)
        return bank, dict(audit, verifier=telemetry, coverage=counts)

    def validate(self):
        seal = self.folder/"weights.lock.sha256"
        if seal.exists():
            key = seal.read_text().strip()
            self.checked(key)
            return key
        if any((self.folder/name).exists() for name in ("test.started.json","metrics.json","predictions.json")):
            raise ValueError("Test activity before selection")
        self.status("validation")
        rows = self.data.val
        idx, split = rank.partition(rows, test_keys(self.root, self.pcdes), 971 if self.pcdes else 1024)
        if self.pcdes:
            split["upstream_row_exposure"] = self.old["source"]["upstream_row_exposure"]
        val = rows[:512]
        texts = [r["text"] for r in val]
        refs = [r["smiles"] for r in val]
        bank, audit = self.score("val", texts, self.val_old)
        rules, grid = rank.grid_select(bank, refs)
        self.status("calibration")
        cal, cal_audit = self.score("cal", [rows[i]["text"] for i in idx])
        gate, selection = rank.gate_select(cal, [rows[i]["smiles"] for i in idx], bank, refs, self.cfg["gate"])
        pred = rank.predict(bank, rules, gate)
        for k in ("prompt_shuffle", "candidate_only", "mask_stereo", "mask_comp"):
            pred[k] = fusion.choose(bank, rules["grid"], bank["signals"][k])
        scores = {k:metrics.quick(v, refs) for k,v in pred.items()}
        standalone = {k:metrics.quick(fusion.standalone(bank,v), refs) for k,v in bank["signals"].items()}
        z = training.latent(self.teacher, self.data, val)
        retrieval = align.evaluate(self.align, val, z, batch_size=64)
        validation = dict(rules=rules, grid=grid, gate=selection, split=split, audit=audit, calibration=cal_audit,
                          generation=scores, standalone=standalone, retrieval=retrieval,
                          independent_retrieval=self.val_old["retrieval"], counts=self.counts,
                          independent_generation=self.val_old["generation"],
                          independent_training=self.independent_training, interpretation=rank.interpret(gate, bank, texts))
        key = publish(self.folder, self.save, self.source, validation, gate)
        self.checked(key)
        self.status("sealed", weights_sha256=key)
        print(self.branch, key, scores, flush=True)
        return key

    def test_inputs(self, key):
        if self.pcdes:
            rows, panels = domain.test_inputs(self, key)
            if list(map(len, panels.values())) != [2980, 2998, 3000, 570]:
                raise ValueError("Wrong PCDes panels")
            return rows, panels
        self.checked(key)
        test_keys(self.root, False)
        rows = list(vae.read_rows(self.root/"data/chebi20/test_rdkit.jsonl"))
        short = eligible(rows, self.data.tok, 256)
        if (len(short),len(rows)) != (3273,3300) or not {r["inchikey"] for r in rows} <= self.data.deny:
            raise ValueError("Wrong ChEBI membership")
        for r in rows:
            r.update(text=r["description"], ids=self.data.tok.encode(r["selfies"], max_len=384),
                     eligible=bool(r["selfies"]) and len(self.data.tok.tokenize(r["selfies"]))+2 <= 384)
        return rows, dict(test_len256=short, test_rdkit=list(range(len(rows))))

    @torch.no_grad()
    def retrieval(self, rows, panels):
        ids = [i for i,r in enumerate(rows) if r["eligible"] and r["text"] and
               self.data.tok.unk_id not in r["ids"]]
        z = training.latent(self.teacher, self.data, [rows[i] for i in ids])
        result = {name:{} for name in panels}
        # Independent retrieval comparator only. Never copy any weight to the unified system.
        independent = align.AlignmentV5(self.data)
        path = self.root/"checkpoints"/(domain.align.RUN if self.pcdes else align.RUN)/"best.pt"
        expected = self.old["source"]["alignment"] if self.pcdes else training.chebi.PINS[str(path.relative_to(self.root))]
        if sha(path) != expected:
            raise ValueError("Wrong independent retrieval comparator")
        independent.load_state_dict(read_pt(path)["model"])
        for tag,model in (("independent",independent), ("unified",self.align)):
            t = align.embed_text(model, rows, projected=True).float()
            m = align._mol(model, z, 256).float()
            sim = torch.full((len(rows),len(rows)), -torch.inf)
            cos = F.normalize(t) @ F.normalize(m).T
            if not torch.isfinite(cos).all():
                raise ValueError("Nonfinite retrieval")
            sim[:,ids] = cos
            for name, idx in panels.items():
                view = sim[idx][:,idx]
                ok = view.diag().isfinite()
                out = dict(count=len(idx), encodable=int(ok.sum()))
                for direction, matrix in (("t2m",view), ("m2t",view.T)):
                    order = matrix.argsort(descending=True,stable=True)[:,:10]
                    hits = (order==torch.arange(len(idx))[:,None]) & ok[:,None]
                    for k in (1,5,10):
                        out[f"{direction}_r@{k}"] = int(hits[:,:k].sum())/len(idx)
                result[name][tag] = out
        return result

    def heldout(self, key):
        lock = self.checked(key)
        path = self.folder/"metrics.json"
        trace = self.folder/"predictions.json"
        if path.with_suffix(".sha256").exists():
            result, _ = sealed(path)
            if result["weights_sha256"] != key or result["trace"] != sealed(trace)[1]:
                raise ValueError("Changed locked results")
            self.status("complete", weights_sha256=key)
            return result
        mark = self.folder/"test.started.json"
        if not mark.with_suffix(".sha256").exists():
            sealed(mark, dict(lock=key))
        if sealed(mark)[0]["lock"] != key:
            raise ValueError("Test already started under another policy")
        self.status("locked", weights_sha256=key)
        rows, panels = self.test_inputs(key)
        texts = [r["text"] for r in rows]
        name = "pcdes" if self.pcdes else "chebi"
        old, historical = self.old_trace(name, texts)
        if not trace.with_suffix(".sha256").exists():
            gate = self.model.gate
            gate.load_state_dict(read_pt(self.save/"gate.pt")["model"])
            bank, audit = self.score(name, texts, old)
            pred = rank.predict(bank, lock["rules"], gate)
            if pred["raw16"] != old["predictions"]["raw16"]:
                raise ValueError("Unpaired generator baseline")
            sealed(trace, dict(weights_sha256=key, predictions=pred, audit=audit,
                               interpretation=rank.interpret(gate, bank, texts), prompts=digest_json(texts)))
        saved, pin = sealed(trace)
        if saved["weights_sha256"] != key or saved["prompts"] != digest_json(texts):
            raise ValueError("Changed trace")
        pred = dict(saved["predictions"], independent=old["predictions"]["neuro"])
        self.data.train_smiles = ({r["smiles"] for r in self.data.train} if self.pcdes else
                                  {r["smiles"] for r in vae.read_rows(self.root/training.chebi.enum.TRAIN)})
        self.data.union = self.data.train_smiles | {r["smiles"] for r in read_rows(self.root,"paired")}
        result = dict(weights_sha256=key, trace=pin, counts=self.counts, audit=saved["audit"],
                      interpretation=saved["interpretation"], retrieval=self.retrieval(rows, panels),
                      complete=True, test_previously_seen=True, panels={})
        for panel, idx in panels.items():
            self.status("metrics", panel=panel, weights_sha256=key)
            block = panel_metrics(self.data, rows, pred, idx)
            archive = historical[panel]
            block.update(independent=archive["generation"], oracle16=archive["oracle16"])
            if (block["generation"]["raw16"]["exact_count"] != archive["generation"]["raw16"]["exact_count"]
                    or block["independent_hits"] != archive["generation"]["neuro"]["exact_count"]):
                raise ValueError("Historical hit count changed")
            result["panels"][panel] = block
            print(panel, {k:v["exact_count"] for k,v in block["generation"].items()}, flush=True)
        self.checked(key)
        sealed(path, result)
        self.status("complete", weights_sha256=key)
        return result


def panel_metrics(data, rows, predictions, idx, smoke=False):
    refs = [rows[i]["smiles"] if rows[i]["text"] else None for i in idx]
    prompts = [rows[i]["text"] for i in idx]
    pred = {k:[values[i] or "" for i in idx] for k,values in predictions.items()}
    good = [i for i,r in enumerate(refs) if r]
    fraction = len(good)/len(idx)
    generation = {}
    for name, values in pred.items():
        if name == "independent":
            continue
        score = metrics.generation([values[i] for i in good], [refs[i] for i in good],
                                   data.train_smiles, data.union, smoke=smoke)
        for field in ("bleu2","bleu4","levenshtein","morgan_fts","maccs_fts","rdk_fts","coverage",
                      "validity","chiral_morgan","chiral_sparse"):
            score[field] *= fraction
        score.update(count=len(idx), exact_match=score["exact_count"]/len(idx),
                     inchi_exact=score["inchi_exact_count"]/len(idx), string_and_fcd_refs=len(good))
        generation[name] = score
    paired = {a+"_vs_"+b:domain.paired(pred[a], pred[b], refs, prompts) for a,b in CONTRASTS}
    hits = sum(bool(r) and metrics.canonical(x)==r for x,r in zip(pred["independent"], refs, strict=True))
    return dict(count=len(idx), indices_sha256=digest_json(idx), forced_misses=len(idx)-len(good),
                independent_hits=hits, generation=generation, paired=paired)


def main(args):
    if args.smoke_test:
        from unified_smoke import run
        return run()
    root = Path(os.environ["WORK_ROOT"])
    torch.set_num_threads(2)
    with training.chebi.exclusive(root, training.run_name(args.benchmark)), get_context("forkserver").Pool(
            args.workers) as workers:
        study = Study(root, args.benchmark, workers)
        if args.validate:
            study.validate()
        else:
            study.heldout(args.locked)
