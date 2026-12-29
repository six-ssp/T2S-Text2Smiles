"""Train the Stage 4 hybrid with frozen MLP predictions, never posterior latents."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from select_stage1 import encoder
from stage3 import Stage3, emit, read_pt, vae, verified
from train_align import Alignment
from t2s.models import ChemicalLatentHybridDecoder

RUN = "stage4_hybrid"


class Hybrid:
    def __init__(self, data):
        self.data = data
        self.c = c = data.cfg["hybrid_decoder"]
        if any(c[k] != data.cfg["data"][k] for k in ("max_text_len", "max_mol_len")):
            raise ValueError("Molecular or text limits changed")
        self.mlp = data.model("mlp_baseline").eval().requires_grad_(False)
        self.align = Alignment(data)
        # The hybrid fine-tunes only the top eight layers with length-bucketed
        # microbatches. Trade spare T4 memory for one fewer SciBERT forward.
        if not data.smoke and data.cfg["alignment"]["gradient_checkpointing"]:
            self.align.text.backbone.gradient_checkpointing_disable()
        self.source = dict(data.provenance)
        if not data.smoke:
            lock = json.loads((data.root / "runs/stage3_eval/lock.json").read_text())["lock"]
            path = data.root / "checkpoints/stage3a_mlp/best.pt"
            if lock["provenance"] != data.provenance or vae.digest(path) != lock["sha256"]["mlp_baseline"]:
                raise ValueError("M3 lock mismatch")
            self.source["mlp_sha256"] = lock["sha256"]["mlp_baseline"]
            self.mlp.load_state_dict(read_pt(path)["model"])
            self.align.load_state_dict(read_pt(data.stage2)["model"])
        stage1 = encoder(data.tok, data.cfg, data.device, data.vae_path)
        self.net = ChemicalLatentHybridDecoder(stage1, self.align.text, data.cfg["alignment"]["text_in_dim"],
                                               data.mean, data.std, c["chem_drop_prob"]).to(data.device)
        self.save = data.root / "checkpoints" / RUN
        self.report = data.root / "runs" / RUN / "metrics.json"

    @torch.no_grad()
    def predict(self, text):
        with self.data.amp():
            z = self.mlp(text.float()).float()
        if not torch.isfinite(z).all():
            raise FloatingPointError("Nonfinite MLP prior")
        return z

    def prepare(self, name, split=None):
        data = self.data
        if split is None:
            split = data.split(name, sequence=False)
        if data.smoke:
            _, train, val, _ = vae.tiny_data()
            rows = train if name == "train_no_leak" else val
            rows = [dict(r, description="synthetic "+r["smiles"]) for r in rows]
        else:
            file = {"train_no_leak": vae.TRAIN, "val_len256": "val.jsonl", "test_len256": "test.jsonl"}[name]
            rows = verified(data.folder, file)
        before = len(rows)
        _, rows = vae.encode_rows(data.tok, [], rows, self.c["max_mol_len"])
        if not data.smoke and (split["cids"] != [r["cid"] for r in rows] or
                               split["smiles"] != [r["smiles"] for r in rows]):
            raise ValueError("Cache order mismatch")
        emit(split=name, before=before, kept=len(rows))
        return dict(tokens=self.align.tokenize(rows), targets=[r["ids"] for r in rows],
                    refs=[r["smiles"] for r in rows], text=split["e_text"],
                    prior=self.predict(split["e_text"]))

    def inputs(self, dataset, idx, drop=False):
        ids, mask = self.align.inputs(dataset["tokens"], idx)
        return ids, mask, None if drop else dataset["prior"][idx]

    def smiles(self, seq):
        sf = self.data.tok.decode(seq)
        return "" if "<unk>" in sf else vae.selfies_to_canonical_smiles(sf) or ""

    @torch.no_grad()
    def validate(self, model, val):
        tok = self.data.tok
        refs = val["refs"][:256]
        with self.data.amp():
            seq = model.decode_greedy(*self.inputs(val, list(range(len(refs)))), tok.bos_id, tok.eos_id)
        pred = [self.smiles(row) for row in seq.tolist()]
        scores = vae.evaluate_smiles_predictions(pred, refs, compute_fcd=False)
        return dict(val_exact_256=scores["exact_match"], val_morgan_256=scores["morgan_fts"]*scores["validity"],
                    val_maccs_256=scores["maccs_fts"]*scores["validity"], val_valid_256=scores["validity"])


def buckets(ds, batch, seed):
    rng = random.Random(seed)
    order = list(range(len(ds["tokens"])))
    rng.shuffle(order)
    order.sort(key=lambda i: (len(ds["tokens"][i])//24, len(ds["targets"][i])//16))
    batches = list(vae.batches(order, batch))
    rng.shuffle(batches)
    return batches


def train(data, resume=None, auto=False):
    start = time.monotonic()
    h = Hybrid(data)
    cfg, c, net = data.cfg, h.c, h.net
    latest, best = h.save / "latest.pt", h.save / "best.pt"
    if auto and latest.exists():
        resume = latest
    if not resume and (latest.exists() or best.exists()):
        raise FileExistsError("Use --auto-resume")
    train_set, val = h.prepare("train_no_leak"), h.prepare("val_len256")
    ema = deepcopy(net).eval().requires_grad_(False)
    text = [p for p in net.text.parameters() if p.requires_grad]
    decoder = [p for name, p in net.named_parameters() if p.requires_grad and not name.startswith("text.")]
    params = text + decoder
    shadow = [q for p, q in zip(net.parameters(), ema.parameters(), strict=True) if p.requires_grad]
    live = [p.detach() for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([dict(params=text, lr=c["lr_text"]), dict(params=decoder, lr=c["lr_dec"])],
                                  fused=data.enabled, weight_decay=c["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=data.enabled, init_scale=1024)
    steps = math.ceil(len(train_set["tokens"])/(c["batch_size"]*c["grad_accum"]))
    planned = c["epochs"]

    def schedule(lr):
        floor = c["min_lr"]/lr

        def factor(i):
            total = planned*steps
            warm = round(c["warmup_fraction"]*total)
            if i < warm:
                return (i+1)/warm
            t = min(1., (i-warm)/max(1, total-warm-1))
            return floor + (1-floor)*(1+math.cos(math.pi*t))/2
        return factor

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [schedule(c["lr_text"]), schedule(c["lr_dec"])])
    history, step, leader, best_epoch = [], 0, (-1., -1.), 0
    if resume:
        state = vae.load_checkpoint(resume, net, optimizer, scheduler, scaler, ema)
        extra = state["extra"]
        if state["config"] != cfg or extra["source"] != h.source:
            raise ValueError("Incompatible resume")
        history, step, planned = extra["history"], state["global_step"], extra["planned"]
        leader, best_epoch = extra["leader"], extra["best_epoch"]
        if best_epoch and not best.exists():
            raise FileNotFoundError(best)
        start -= extra["elapsed"]
    emit(run=RUN, resume_step=step, trainable=sum(p.numel() for p in params), steps_per_epoch=steps)
    budget = c["budget_seconds"]
    epoch = len(history)
    while epoch < planned:
        epoch += 1
        tick = time.monotonic()
        if data.enabled:
            torch.cuda.reset_peak_memory_stats()
        seed = cfg["project"]["seed"]+epoch
        vae.set_seed(seed)
        net.train()
        batches = buckets(train_set, c["batch_size"], seed)
        total = torch.zeros((), device=data.device)
        skips = updates = seen = 0
        for group in vae.batches(batches, c["grad_accum"]):
            optimizer.zero_grad(set_to_none=True)
            tokens = sum(len(train_set["targets"][j])-1 for idx in group for j in idx)
            for idx in group:
                tgt = pad_sequence([train_set["targets"][j] for j in idx], batch_first=True).to(data.device)
                weight = sum(len(train_set["targets"][j])-1 for j in idx)/tokens
                with data.amp():
                    loss = net.compute_loss(*h.inputs(train_set, idx), tgt, c["label_smoothing"])*weight
                scaler.scale(loss).backward()
                total += loss.detach()
                seen += len(idx)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, c["grad_clip"])
            old = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += 1
            if scaler.get_scale() < old:
                skips += 1
            else:
                step += 1
                scheduler.step()
                torch._foreach_lerp_(shadow, live, 1-c["ema_decay"])
            if updates % 100 == 0:
                print(f"epoch={epoch} batch={updates}/{steps} loss={total.item()/updates:.5f}", flush=True)
        if skips == updates:
            raise FloatingPointError("No successful steps")
        duration = time.monotonic()-tick
        elapsed = time.monotonic()-start
        # Estimate remaining full epochs including checkpoint I/O; leave time for a final check.
        if not data.smoke and epoch <= 3:
            avg = (duration+sum(r["seconds"] for r in history))/epoch
            # A soft budget: finish at least 25 complete epochs, never a partial one.
            planned = min(planned, max(25, epoch+int((budget-elapsed-65)/(avg+8))))
        row = dict(epoch=epoch, global_step=step, planned_epochs=planned, loss=total.item()/updates,
                   seconds=duration, samples=seen, samples_per_sec=seen/duration,
                   amp_skips=skips, lr=optimizer.param_groups[1]["lr"],
                   lr_text=optimizer.param_groups[0]["lr"],
                   peak_vram_mb=torch.cuda.max_memory_allocated()/2**20 if data.enabled else 0.)
        if epoch % c["eval_every"] == 0 or epoch == planned:
            row.update(h.validate(ema, val))
            score = row["val_exact_256"], row["val_morgan_256"]
            if score > leader:
                leader, best_epoch = score, epoch
                vae.save_checkpoint(best, ema, epoch=epoch, global_step=step, best_metric=leader[0],
                                    config=cfg, extra=dict(source=h.source, tie=leader[1]))
        history.append(row)
        emit(**row)
        vae.save_checkpoint(latest, net, optimizer, scheduler, scaler, ema, epoch, step, leader[0], cfg,
                            dict(history=history, source=h.source, leader=leader, best_epoch=best_epoch,
                                 planned=planned, elapsed=time.monotonic()-start))
        vae.write_json(h.report, dict(history=history, best_epoch=best_epoch, planned_epochs=planned,
                                      source=h.source, elapsed=time.monotonic()-start))
    result = dict(history=history, best_epoch=best_epoch, planned_epochs=planned, source=h.source,
                  best_sha256=vae.digest(best), config=cfg, elapsed=time.monotonic()-start)
    vae.write_json(h.report, result)
    emit(best_epoch=best_epoch, best_sha256=result["best_sha256"], elapsed=result["elapsed"])
    return step


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            dataset = Stage3(Path(tmp), True)
            assert train(dataset) == train(dataset, auto=True) == 2
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        train(Stage3(Path(os.environ["WORK_ROOT"]), False), args.resume, args.auto_resume)
