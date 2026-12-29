"""Train symmetric SciBERT <-> frozen chemical alignment on cached EMA latents."""
import argparse
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from stage2_data import ChemicalData, read_pt, vae
from t2s.models import ChemTextAligner, SciBERTTextBackbone

RUN = "stage2_align"


class TinyText(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embedding = nn.Embedding(257, dim, padding_idx=0)

    def forward(self, ids, mask):
        seq = self.embedding(ids)
        return seq.sum(1) / mask.sum(1, keepdim=True), seq


class Alignment(nn.Module):
    def __init__(self, data):
        super().__init__()
        c = data.cfg["alignment"]
        self.limit = data.cfg["data"]["max_text_len"]
        self.tokenizer = None
        if data.smoke:
            self.text = TinyText(c["text_in_dim"])
        else:
            os.environ["HF_HOME"] = str(data.root / "hf_cache")
            os.environ["TORCH_HOME"] = str(data.root / "torch_cache")
            from transformers import AutoTokenizer
            self.text = SciBERTTextBackbone(c["text_model_name"], c["freeze_text_layers"],
                                             c["gradient_checkpointing"])
            self.tokenizer = AutoTokenizer.from_pretrained(c["text_model_name"])
            if self.tokenizer.pad_token_id != 0 or self.text.hidden_size != c["text_in_dim"]:
                raise ValueError("Unexpected SciBERT configuration")
        self.project = ChemTextAligner(**{k: c[k] for k in (
            "chem_in_dim", "text_in_dim", "align_dim", "proj_hidden_dim", "dropout", "init_temperature")})
        self.to(data.device)

    def tokenize(self, rows):
        texts = [r["description"] for r in rows]
        if self.tokenizer is None:
            return [[i+1 for i in s.encode()[:self.limit]] for s in texts]
        return self.tokenizer(texts, truncation=True, max_length=self.limit,
                              return_attention_mask=False, return_token_type_ids=False)["input_ids"]

    def inputs(self, tokens, idx):
        width = min(self.limit, 8 * math.ceil(max(len(tokens[i]) for i in idx) / 8))
        ids = torch.tensor([tokens[i] + [0]*(width-len(tokens[i])) for i in idx],
                           device=self.project.logit_scale.device)
        return ids, ids.ne(0).long()


@torch.inference_mode()
def features(model, data, tokens, z, cache=False):
    """Validate/export both towers, or pass just the projector and tokens=None for replay."""
    model.eval()
    chemistry_only = tokens is None
    if chemistry_only and cache:
        raise ValueError("Cannot export sequence features without tokens")
    if not chemistry_only and len(tokens) != len(z):
        raise ValueError("Text and chemical feature counts differ")
    project = model if chemistry_only else model.project
    # Keep the inference-mode generator and its yield boundaries: resuming it
    # can restore the caller's autocast state. The locked caches use this path.
    with data.amp():
        for idx in vae.batches(range(len(z)), data.cfg["alignment"]["batch_size"]):
            if not chemistry_only:
                ids, mask = model.inputs(tokens, idx)
                pooled, seq = model.text(ids, mask)
            mol = project.encode_chem(z[idx].float().to(data.device))
            if chemistry_only:
                yield dict(e_mol=mol.half().cpu())
                continue
            text = project.encode_text(pooled)
            result = dict(e_mol=mol.half().cpu(), e_text=text.half().cpu())
            if cache:
                length = data.cfg["data"]["max_cache_text_len"]
                pad = max(0, length-ids.size(1))
                result.update(text_seq=F.pad(seq[:, :length].half(), (0, 0, 0, pad)).cpu(),
                              text_pad_mask=F.pad(~mask[:, :length].bool(), (0, pad), value=True).cpu())
            yield result


def recall(sim):
    out = {}
    labels = torch.arange(len(sim))[:, None]
    for prefix, matrix in (("t2m", sim), ("m2t", sim.T)):
        order = matrix.argsort(descending=True, stable=True)
        for k in (1, 5, 10):
            out[f"{prefix}_r@{k}"] = int((order[:, :k] == labels).sum()) / len(sim)
    return out


def retrieval(text, mol, rows=None):
    sim = F.normalize(text.float()) @ F.normalize(mol.float()).T
    if not torch.isfinite(sim).all():
        raise FloatingPointError("Non-finite validation cosine")
    n = len(sim)
    diag = sim.diagonal()
    result = dict(count=n, **recall(sim), mean_pos_cos=diag.mean().item(),
                  mean_neg_cos=((sim.sum()-diag.sum()) / (n*(n-1))).item())
    if rows is None:
        return result
    # Fixed seed, disjoint full 64-way batches only; never include an easier short batch.
    size = min(64, n)
    indices = torch.randperm(n, generator=torch.Generator().manual_seed(42))[:n//size*size]
    scores = [recall(sim[idx][:, idx]) for idx in indices.split(size)]
    small = dict(ways=size, batches=len(scores), queries=len(indices), seed=42,
                 **{k: sum(s[k] for s in scores)/len(scores) for k in scores[0]})
    examples = []
    for i in random.Random(42).sample(range(n), min(n, 5)):
        ranking = sim[i].argsort(descending=True, stable=True)
        j = ranking[0].item()
        examples.append(dict(cid=rows[i]["cid"], prompt=rows[i]["description"],
                             ref=rows[i]["smiles"], pred=rows[j]["smiles"],
                             rank=int((ranking == i).nonzero().item())+1,
                             cosine=sim[i, j].item(), true_cosine=sim[i, i].item()))
    return dict(val_len256=result, retrieval_64=small, samples=examples)


def evaluate(model, data, tokens, z, final=False):
    chunks = list(features(model, data, tokens, z))
    return retrieval(*(torch.cat([b[k] for b in chunks]) for k in ["e_text", "e_mol"]),
                     data.val if final else None)


def epoch_batches(rows, tokens, size):
    # Shuffle within coarse length bands; prevent duplicate InChIKeys in a batch.
    order = list(range(len(rows)))
    random.shuffle(order)
    order.sort(key=lambda i: len(tokens[i]) // 32)
    batches = []
    for band in vae.batches(order, size*16):
        random.shuffle(band)
        batches.extend(idx for idx in vae.batches(band, size) if len(idx) == size)
    random.shuffle(batches)
    keys = [r["inchikey"] for r in rows]
    grouped = [set(keys[i] for i in b) for b in batches]
    for i, batch in enumerate(batches):
        seen = set()
        for j, item in enumerate(batch):
            if keys[item] in seen:
                for _ in range(100):
                    other = random.randrange(len(batches))
                    pos = random.randrange(size)
                    alt = batches[other][pos]
                    if keys[item] not in grouped[other] and keys[alt] not in grouped[i]:
                        batch[j], batches[other][pos] = alt, item
                        grouped[i].add(keys[alt])
                        grouped[other] = {keys[k] for k in batches[other]}
                        break
                else:
                    raise ValueError("Unable to construct unique chemical negatives")
            seen.add(keys[batch[j]])
    return batches


def train_epoch(model, data, bundle, tokens, optimizer, scheduler, scaler, epoch, step):
    model.train()
    cfg = data.cfg
    c = cfg["alignment"]
    start = time.monotonic()
    batches = epoch_batches(data.train, tokens, c["batch_size"])
    totals = {}
    skips = 0
    for i, idx in enumerate(batches, 1):
        counts = bundle["counts"][idx]
        aug = (counts > 0) & (torch.rand(len(idx)) < cfg["data"]["smiles_aug_prob"])
        view = (torch.rand(len(idx)) * counts).long()
        z = torch.where(aug[:, None, None], bundle["views"][idx, view], bundle["train"][idx])
        z = z.to(data.device, dtype=torch.float32)
        z = z + torch.randn_like(z) * c["noise_std"]
        optimizer.zero_grad(set_to_none=True)
        with data.amp():
            pooled, _ = model.text(*model.inputs(tokens, idx))
            out = model.project.compute_loss(z, pooled)
        if not torch.isfinite(out["loss"]):
            raise FloatingPointError("Nonfinite InfoNCE")
        for key in ("loss", "loss_t2m", "loss_m2t"):
            totals[key] = totals.get(key, 0.) + out[key].detach()
        scaler.scale(out["loss"]).backward()
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        if torch.isnan(norm):
            raise FloatingPointError("NaN gradient norm")
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            skips += 1
            if skips > 10:
                raise FloatingPointError("Repeated AMP overflow")
            continue
        with torch.no_grad():
            model.project.logit_scale.clamp_(max=math.log(100.))
        step += 1
        scheduler.step()
        if i == 1 or i % 50 == 0 or i == len(batches):
            print(f"epoch={epoch} batch={i}/{len(batches)} loss={totals['loss'].item()/i:.5f} "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
    return dict(epoch=epoch, planned_epochs=c["epochs"], global_step=step, amp_skips=skips,
                lr=scheduler.get_last_lr()[0], lr_proj=scheduler.get_last_lr()[1],
                logit_scale=model.project.logit_scale.exp().item(), seconds=time.monotonic()-start,
                **{k: v.item()/len(batches) for k, v in totals.items()})


def run(data, resume=None, auto_resume=False):
    cfg, root = data.cfg, data.root
    c, seed = cfg["alignment"], cfg["project"]["seed"]
    vae.set_seed(seed)
    save = root / "checkpoints" / RUN
    metrics = root / "runs" / RUN / "metrics.json"
    latest, best = save / "latest.pt", save / "best.pt"
    if auto_resume and latest.exists():
        resume = latest
    if not resume and (latest.exists() or best.exists()):
        raise FileExistsError("Use --auto-resume to continue")
    bundle = data.prepare()
    if data.enabled:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = Alignment(data)
    tokens, val_tokens = model.tokenize(data.train), model.tokenize(data.val)
    print("Token lengths:", [sum(len(t) >= length for t in tokens) for length in (160, 224)], flush=True)
    groups = [dict(params=[p for p in module.parameters() if p.requires_grad], lr=lr)
              for module, lr in [(model.text, c["lr_text"]), (model.project, c["lr_proj"])]]
    optimizer = torch.optim.AdamW(groups, weight_decay=c["weight_decay"], fused=data.enabled)
    total = len(tokens)//c["batch_size"] * c["epochs"]
    warm = round(total*c["warmup_fraction"])

    def schedule(lr):
        floor = c["min_lr"]/lr

        def factor(step):
            if step < warm:
                return (step+1)/warm
            t = min(1., (step-warm)/max(1, total-warm-1))
            return floor + (1-floor)*(1+math.cos(math.pi*t))/2
        return factor

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [schedule(g["lr"]) for g in groups])
    scaler = torch.amp.GradScaler("cuda", enabled=data.enabled, init_scale=1024)
    history, step, first = [], 0, 1
    leader = (-1., -1.)
    epoch_best = 0
    provenance = bundle["provenance"]
    if resume:
        state = vae.load_checkpoint(resume, model, optimizer, scheduler, scaler)
        ext = state["extra"]
        if state["config"] != cfg or ext["provenance"] != provenance:
            raise ValueError("Checkpoint data/config mismatch")
        history, epoch_best = ext["history"], ext["best_epoch"]
        first, step = state["epoch"]+1, state["global_step"]
        leader = (state["best_metric"], ext["tie"])
        if not best.exists() or vae.digest(best) != ext["best_sha256"]:
            raise ValueError("Best checkpoint missing or inconsistent")
        print("Resumed at epoch", first, flush=True)

    def report():
        return dict(history=history, config=cfg, data=bundle["summary"], frozen=data.lock,
                    best_metric=leader[0], best_epoch=epoch_best)

    for epoch in range(first, c["epochs"]+1):
        vae.set_seed(seed+epoch)
        row = train_epoch(model, data, bundle, tokens, optimizer, scheduler, scaler, epoch, step)
        step = row["global_step"]
        row.update(evaluate(model, data, val_tokens, bundle["val"]))
        row["peak_vram_mb"] = torch.cuda.max_memory_allocated()/2**20 if data.enabled else 0.
        score = ((row["t2m_r@10"] + row["m2t_r@10"])/2, row["t2m_r@1"])
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        if score > leader:
            leader, epoch_best = score, epoch
            vae.save_checkpoint(best, model, epoch=epoch, global_step=step, best_metric=leader[0],
                                config=cfg, extra=dict(provenance=provenance, tie=leader[1]))
        vae.save_checkpoint(latest, model, optimizer, scheduler, scaler, epoch=epoch, global_step=step,
                            best_metric=leader[0], config=cfg, extra=dict(history=history, tie=leader[1],
                            provenance=provenance, best_epoch=epoch_best, best_sha256=vae.digest(best)))
        vae.write_json(metrics, report())
    model.load_state_dict(read_pt(best)["model"])
    result = evaluate(model, data, val_tokens, bundle["val"], final=True)
    if any(history[epoch_best-1][k] != v for k, v in result["val_len256"].items()):
        raise ValueError("Best validation replay disagrees with training")
    vae.write_json(metrics, dict(report(), **result, best_sha256=vae.digest(best)))
    print(json.dumps(result, allow_nan=False), flush=True)
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--config", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--auto-resume", action="store_true")
    group.add_argument("--resume", type=Path)
    args = parser.parse_args()
    name = "smoke_cpu" if args.smoke_test else "default_t4"
    cfg = vae.load_config(args.config or vae.ROOT / f"configs/{name}.yaml")
    if args.smoke_test:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = ChemicalData(Path(tmp), cfg, True)
            assert run(data) == run(data, auto_resume=True) == 2
    else:
        run(ChemicalData(Path(os.environ["WORK_ROOT"]), cfg, False), args.resume, args.auto_resume)


if __name__ == "__main__":
    main()
