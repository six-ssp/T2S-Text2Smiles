"""M3 shared offline training, checkpointing and isolated validation."""
import argparse
import copy
import inspect
import json
import math
import os
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from stage2_data import read_pt, vae, verified
from select_stage1 import encoder
from t2s.models import ConditionalRectifiedFlow, DirectMLPProjector
from t2s.models.alignment import ResidualProjector

RUNS = {"mlp_baseline": "stage3a_mlp", "flow_prior": "stage3b_flow"}


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


class Stage3:
    compact = False

    def __init__(self, root, smoke):
        self.root, self.smoke = root, smoke
        self.cfg = vae.load_config(vae.ROOT / "configs" / ("smoke_cpu.yaml" if smoke else "default_t4.yaml"))
        self.device = torch.device("cpu" if smoke else "cuda")
        self.dtype, self.enabled = vae.resolve_amp_dtype(self.cfg["project"]["precision"], self.device)
        if not smoke and (not self.enabled or self.dtype != torch.float16):
            raise ValueError("Expected CUDA FP16")
        vae.set_seed(self.cfg["project"]["seed"])
        c = self.cfg["alignment"]
        self.proj = ResidualProjector(c["chem_in_dim"], c["proj_hidden_dim"], c["align_dim"])
        self.cache = root / "latent_cache"
        self.folder = root / "data/chebi20"
        if smoke:
            self.provenance = {"synthetic": True}
            self.tok, train, self.val_rows, _ = vae.tiny_data()
            self.mean, self.std, self.vae_path = 0., 1., None
        else:
            self.stage2 = root / "checkpoints/stage2_align/best.pt"
            self.vae_path = root / "checkpoints/stage1_vae_v2/best_a.pt"
            manifest = self.cache / "manifest.json"
            meta = json.loads(manifest.read_text())
            self.shards = meta["shards"]
            stats = self.cache / "latent_stats.pt"
            if vae.digest(stats) != meta["summary"]["stats_sha256"]:
                raise ValueError("Latent stats changed")
            stats = read_pt(stats)
            self.provenance = dict(manifest=vae.digest(manifest))
            for key, path in (("stage1_sha256", self.vae_path), ("stage2_sha256", self.stage2)):
                if not vae.digest(path) == stats[key] == meta[key]:
                    raise ValueError(f"Checkpoint mismatch: {key}")
                self.provenance[key] = stats[key]
            state = read_pt(self.stage2)
            prefix = "project.chem_proj."
            self.proj.load_state_dict({k[len(prefix):]: v for k, v in state["model"].items()
                                       if k.startswith(prefix)})
            del state
            self.mean, self.std = (stats[k].to(self.device) for k in ("z_mean", "z_std"))
            vocab = root / "data/stage1_unlabeled" / vae.VOCAB
            self.tok = vae.MoleculeTokenizer.load(vocab)
            train = verified(self.folder, vae.TRAIN)
            self.train_keys = {r["inchikey"] for r in train}
            rows = verified(self.folder, "val.jsonl")
            if self.train_keys.intersection(r["inchikey"] for r in rows):
                raise ValueError("Validation leakage")
            _, self.val_rows = vae.encode_rows(self.tok, [], rows, self.cfg["data"]["max_mol_len"])
        self.train_smiles = {r["smiles"] for r in train}
        self.proj.eval().requires_grad_(False).to(self.device)

    def amp(self):
        return torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=self.enabled)

    def model(self, kind):
        c = self.cfg["flow_prior"]
        if kind == "flow_prior":
            keys = inspect.signature(ConditionalRectifiedFlow).parameters
            net = ConditionalRectifiedFlow(**{k: c[k] for k in keys if k in c})
        else:
            b = self.cfg[kind]
            net = DirectMLPProjector(c["global_cond_dim"], c["num_latents"], c["latent_dim"],
                                     b["hidden_dim"], b["num_blocks"], b["dropout"])
        return net.to(self.device)

    def split(self, name, sequence=True, *, locked=False):
        if name not in ("train_no_leak", "val_len256") and not (locked and name == "test_len256"):
            raise ValueError("Reserved split")
        if self.smoke:
            n = 8 if name == "train_no_leak" else len(self.val_rows)
            return dict(z_norm=torch.randn(n, 4, 16), e_text=F.normalize(torch.randn(n, 64)),
                        text_seq=torch.randn(n, 16, 64), text_pad_mask=torch.zeros(n, 16, dtype=torch.bool),
                        smiles=[r["smiles"] for r in self.val_rows], e_mol=F.normalize(torch.randn(n, 64)))
        n = {"train_no_leak": 26015, "val_len256": 3274, "test_len256": 3273}[name]
        keys = ["e_text", "e_mol", "z_norm"]
        if sequence:
            keys.extend(["text_seq", "text_pad_mask"])
        out = dict(smiles=[], cids=[])
        offset = 0
        for path in self.shards[name]:
            if Path(path).parent != Path(name):
                raise ValueError("Unexpected cache path")
            shard = read_pt(self.cache / path)
            end = offset + len(shard["smiles"])
            for key in keys:
                x = shard[key]
                if not offset:
                    out[key] = torch.empty((n, *x.shape[1:]), dtype=x.dtype, device=self.device)
                out[key][offset:end].copy_(x)
            for key in ("smiles", "cids"):
                out[key].extend(shard[key])
            offset = end
        if offset != n or (name == "val_len256" and out["cids"] != [r["cid"] for r in self.val_rows]):
            raise ValueError("Cache count or order mismatch")
        return out

    @torch.inference_mode()
    def decode(self, z):
        # Validation only: no decoder is retained between optimization epochs.
        with torch.random.fork_rng(devices=[]):
            model = encoder(self.tok, self.cfg, self.device, self.vae_path)
        result = []
        with self.amp():
            for batch in z.split(256):
                raw = batch.float() * self.std + self.mean
                ids = model.decode_greedy(raw.to(self.dtype), self.tok.bos_id, self.tok.eos_id)
                for row in ids.tolist():
                    s = self.tok.decode(row)
                    result.append("" if "<unk>" in s else vae.selfies_to_canonical_smiles(s) or "")
        return result

    @torch.inference_mode()
    def score(self, pred, refs, z, text):
        metrics = vae.evaluate_smiles_predictions(pred, refs, compute_fcd=False)
        unique = set(pred) - {""}
        cos = F.cosine_similarity(self.proj(z.float().flatten(1)), text.float())
        metrics.update(count=len(refs), novelty=len(unique - self.train_smiles) / max(len(unique), 1),
                       mean_align_cos=cos.mean().item())
        return metrics


@torch.inference_mode()
def validate(data, model, val, flow, full=False):
    model.eval()
    size = 256 if flow else 512
    e = val["e_text"].float()
    with data.amp():
        if flow:
            e = e[:size]
            noise = torch.randn(val["z_norm"][:size].shape, device=e.device,
                                generator=torch.Generator(device=e.device).manual_seed(42))
            z = model.sample(e, val["text_seq"][:size], val["text_pad_mask"][:size],
                             2 if data.smoke else 32, 2., "heun", noise)
        else:
            z = model(e).float()
            mse = F.mse_loss(z, val["z_norm"].float()).item()
    if not full:
        z = z[:size]
    pred, refs = data.decode(z), val["smiles"][:len(z)]
    score = data.score(pred, refs, z, e[:len(z)])
    if full:
        if data.compact and not data.smoke:
            from sample_and_eval import fcd
            score.update(fcd(pred, refs))
        return dict(score, latent_mse=mse)
    fields = {"exact": "exact_match", "valid": "validity", "morgan": "morgan_fts",
              "maccs": "maccs_fts", "align_cos": "mean_align_cos"}
    row = {f"val_{k}_{size}": score[v] for k, v in fields.items()}
    row["val"] = score
    if not flow:
        row["val_mse"] = mse
    return row


def mlp_score(row):
    return row["val_morgan_512"] - row["val_mse"], row["val_morgan_512"]


def train(data, kind, resume=None, auto=False):
    cfg, run = data.cfg, RUNS[kind] + ("_v2" if data.compact else "")
    flow = kind == "flow_prior"
    if data.compact and flow:
        raise ValueError("The compact cache cannot condition Flow")
    c = cfg[kind]
    save = data.root / "checkpoints" / run
    latest, best = save / "latest.pt", save / "best.pt"
    report = data.root / "runs" / run / "metrics.json"
    if auto and latest.exists():
        resume = latest
    if not resume and (latest.exists() or best.exists()):
        raise FileExistsError("Use --auto-resume")
    net = data.model(kind)
    ema = copy.deepcopy(net).eval().requires_grad_(False) if flow else None
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c.get("weight_decay", .01),
                            fused=data.enabled)
    scaler = torch.amp.GradScaler("cuda", enabled=data.enabled)
    batches = data.split("train_no_leak", flow)
    val = data.split("val_len256", flow)
    batch = c["batch_size"]
    n = len(batches["e_text"])
    steps = n // batch if flow else math.ceil(n / batch)
    planned = c["epochs"]
    warm = c.get("warmup_steps", 0)
    floor = c.get("min_lr", 1e-5) / c["lr"]

    def rate(i):
        if i < warm:
            return (i+1) / warm
        progress = min(1., (i-warm) / max(1, planned*steps-warm-1))
        return floor + (1-floor) * .5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    history, step, best_epoch, leader, elapsed = [], 0, 0, (-1., -1.), 0.
    if resume:
        state = vae.load_checkpoint(resume, net, opt, scheduler, scaler, ema)
        extra = state["extra"]
        if state["config"] != cfg or extra["provenance"] != data.provenance:
            raise ValueError("Incompatible checkpoint")
        step, history, planned = state["global_step"], extra["history"], extra["planned_epochs"]
        leader, best_epoch, elapsed = extra["leader"], extra["best_epoch"], extra["elapsed"]
        torch.set_rng_state(extra["rng"])
        if data.enabled:
            torch.cuda.set_rng_state(extra["cuda_rng"])
    start = time.monotonic() - elapsed
    params = sum(p.numel() for p in net.parameters())
    emit(run=run, params=params, train=n, val=len(val["smiles"]), resume_step=step)
    summary = dict(config=cfg, provenance=data.provenance, params=params, history=history)
    epoch = len(history)
    while epoch < planned:
        epoch += 1
        tick = time.monotonic()
        net.train()
        totals = {}
        before = step
        indices = torch.randperm(n, device=data.device)[:steps*batch]
        for idx in indices.split(batch):
            e, z = (batches[k].index_select(0, idx).float() for k in ("e_text", "z_norm"))
            opt.zero_grad(set_to_none=True)
            with data.amp():
                if flow:
                    out = net.compute_loss(z, e, batches["text_seq"].index_select(0, idx),
                                           batches["text_pad_mask"].index_select(0, idx),
                                           c.get("logit_normal_t", True), data.proj,
                                           c.get("align_aux_weight", .05))
                else:
                    out = net.compute_loss(e, z)
            scaler.scale(out["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), c.get("grad_clip", 1.))
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < old:
                continue
            step += 1
            scheduler.step()
            if flow:
                torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in net.parameters()],
                                     1 - c["ema_decay"])
            for k, value in out.items():
                totals[k] = totals.get(k, 0.) + value.detach()
        if before == step:
            raise FloatingPointError("All optimizer steps skipped")
        row = {k: v.item()/(step-before) for k, v in totals.items()}
        duration = time.monotonic() - tick
        if flow and not data.smoke:
            # Leave room for validation and checkpoint I/O. Never extend a shortened run.
            avg = (time.monotonic() - start) / epoch
            remaining = c["budget_seconds"] - (time.monotonic() - start)
            if epoch >= 2 and (avg > 25 or planned * avg > c["budget_seconds"] - 100):
                planned = min(planned, epoch + max(0, int((remaining-100)/(avg+1))))
        row.update(epoch=epoch, planned_epochs=planned, global_step=step, seconds=duration,
                   lr=opt.param_groups[0]["lr"], skipped=steps-(step-before))
        candidate = epoch == planned or epoch % (25 if flow else 10) == 0 or (not flow and epoch == 1)
        if candidate and not data.compact:
            row.update(validate(data, ema if flow else net, val, flow))
            score = (row["val_morgan_256"], row["val_exact_256"]) if flow else mlp_score(row)
            if not best_epoch or score > leader:
                leader, best_epoch = score, epoch
                vae.save_checkpoint(best, ema if flow else net, epoch=epoch, global_step=step,
                                    best_metric=score[0], config=cfg, extra=dict(provenance=data.provenance))
        elif not flow:
            net.eval()
            with torch.inference_mode(), data.amp():
                row["val_mse"] = F.mse_loss(net(val["e_text"].float()).float(), val["z_norm"].float()).item()
            if data.compact:
                # Track provisional MSE only; no VAE is loaded before the last optimizer update.
                if not best_epoch or -row["val_mse"] > leader[0]:
                    leader, best_epoch = (-row["val_mse"], 0.), epoch
                if candidate:
                    path = save / f"candidate_{epoch}.pt"
                    vae.save_checkpoint(path, net, epoch=epoch, global_step=step, config=cfg,
                                        extra=dict(provenance=data.provenance))
                    row["candidate_sha256"] = vae.digest(path)
        history.append(row)
        emit(**row)
        summary.update(best_epoch=best_epoch, global_step=step, planned_epochs=planned)
        vae.write_json(report, summary)
        vae.save_checkpoint(latest, net, opt, scheduler, scaler, ema, epoch, step, leader[0], cfg,
                            dict(provenance=data.provenance, history=history, leader=leader,
                                 best_epoch=best_epoch, planned_epochs=planned,
                                 elapsed=time.monotonic()-start, rng=torch.get_rng_state(),
                                 cuda_rng=torch.cuda.get_rng_state() if data.enabled else None))
    if data.compact:
        del opt, scheduler, batches
        best_epoch = data.select(save, history, net, val)
        summary["selection"] = "max(val_morgan_512 - val_mse, tie=val_morgan_512), after optimization"
    if not flow:
        net.load_state_dict(read_pt(best)["model"])
        summary["val_len256"] = validate(data, net, val, False, full=True)
        emit(val_len256=summary["val_len256"])
    summary.update(best_epoch=best_epoch, global_step=step, planned_epochs=planned,
                   best_sha256=vae.digest(best), elapsed=time.monotonic()-start)
    vae.write_json(report, summary)
    return step


def main(kind, compact_cls=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--auto-resume", action="store_true")
    if compact_cls:
        parser.add_argument("--v2", action="store_true", help="Use the isolated Stage 2 v2 pooled cache")
    args = parser.parse_args()
    data_cls = compact_cls if compact_cls and args.v2 else Stage3
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = data_cls(Path(tmp), True)
            assert train(data, kind) == train(data, kind, auto=True) == 2
    else:
        train(data_cls(Path(os.environ["WORK_ROOT"]), False), kind, args.resume, args.auto_resume)


if __name__ == "__main__":
    main("flow_prior")
