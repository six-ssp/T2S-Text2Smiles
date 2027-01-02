"""Domain alignment. Step zero is a comparator, never a candidate for selection."""
import argparse
import os
from pathlib import Path
import tempfile
import time

import torch

import prepare_m9_3_pcdes as pc
import train_align_v5 as v5
from m9_data import CORPUS, VOCAB, read_rows, sha, space, write_json
from select_stage1 import encoder
from stage2_data import encode, normalize, read_pt, vae
from train_hybrid_v2 import recover_best
from train_m9_2 import Inputs, rolling

RUN = "stage9_3_align_pcdes"


def setup(root, smoke=False, replay=True):
    vae.set_seed(42)
    if smoke:
        d = Inputs(root, True)
        d.cfg["alignment"].update(v5.configuration(root, True)["alignment"])
        model = v5.AlignmentV5(d)
        d.replay = d.rows["external"]
        d.rows["retention_m9"] = d.rows["retention"]
        for r in [*d.train, *d.replay, *d.val]:
            r["text"] = r["description"]
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        model = v5.load_aligner(root, "cuda")
        d = model.data
        d.train, d.val, d.replay, d.deny, info = pc.load(root, replay)
        d.limit = 384
        d.vae_path, stats, d.stage2, _ = (root/p for p in pc.PINS)
        d.stats = read_pt(stats)
        d.stats["z_std"] = d.stats["z_std"].clamp_min(1e-3)
        d.mean, d.std = (d.stats[k].to(d.device) for k in ("z_mean", "z_std"))
        d.tok = vae.MoleculeTokenizer.load(root/CORPUS/VOCAB)
        ret = list(read_rows(root, "retention_m9"))
        for r in ret:
            r.update(ids=d.tok.encode(r["selfies"], max_len=d.limit))
        d.rows = dict(retention_m9=ret, val_256=d.val[:256], val_512=d.val[:512])
        d.source = dict(parents=pc.PARENTS, enum_sha256=sha(root/pc.CACHE/"manifest.json"),
                        overlap=info["overlap"], amp=str(d.dtype), tf32=d.tf32)
        if model.text.backbone.config.max_position_embeddings < 384:
            raise ValueError("Insufficient native text positions")
    d.cfg["data"]["max_text_len"] = model.limit = 384
    d.source.update(setup_sha256=sha(Path(__file__)), max_text_len=model.limit)
    d.train_keys = {r["inchikey"] for r in d.train}
    return model


def latent(teacher, d, rows):
    ids = [torch.as_tensor(r["ids"], dtype=torch.long) for r in rows]
    z = normalize(encode(teacher, ids, d.device, d.amp), d.stats).half()
    if not torch.isfinite(z).all():
        raise FloatingPointError("Nonfinite PCDes mean")
    return z


def fit(root, smoke=False, auto=False, resume=None, stop=None):
    model = setup(root, smoke).requires_grad_(True)
    d = model.data
    c = d.cfg["alignment"]
    epochs = 2 if smoke else 15
    plan = dict(epochs=epochs, validate=[1, 2] if smoke else [1, 3, 6, 9, 12, 15],
                warmup_fraction=.05, lr_text=1.5e-5, min_lr_text=1.e-6, lr_proj=1.5e-4, min_lr_proj=5.e-6)
    c.update(phases=dict(hard=plan), epochs=epochs, batch_size=32 if smoke else 256,
             rank_weight=.25, margin=.1, smiles_aug_prob=.5, checkpoint_threshold_mib=68*1024)
    save, report = root/"checkpoints"/RUN, root/"runs"/RUN/"metrics.json"
    save.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    latest = rolling(root, save, smoke)
    if auto and report.exists():
        old = pc.read(report)
        if old["training_complete"]:
            if old["source"] != d.source or old["config"] != d.cfg or sha(save/"best.pt") != old["best_sha256"]:
                raise ValueError("Alignment seal drift")
            return old
    if auto and latest.exists():
        resume = latest
    if latest.exists() and not resume:
        raise FileExistsError("Use --auto-resume")
    teacher = encoder(d.tok, d.cfg, d.device, d.vae_path)
    n = len(d.train)
    quota = 1 if smoke else round(n*.15/.85)
    rows = d.train + d.replay[:quota*epochs]
    if len(rows) < n+quota:
        raise ValueError("Not enough rotating replay")
    z = latent(teacher, d, rows)
    val = latent(teacher, d, d.val)
    alt = latent(teacher, d, [dict(ids=r["aug"][0]) if r.get("aug") else r for r in rows])
    del teacher
    targets = v5.Targets(rows, n, z)
    cache = dict(all=z, train=z, views=alt.unsqueeze(1),
                 counts=torch.tensor([int(bool(r.get("aug"))) for r in rows]), targets=targets)
    tokens = model.tokenize(rows)

    def batches(epoch):
        start = (epoch-1)*quota
        chosen = list(range(n))+[n+i % (len(rows)-n) for i in range(start, start+quota)]
        parts = v5.epoch_batches([tokens[i] for i in chosen], n, c["batch_size"], "broad", 0, 42+epoch)
        return [[chosen[i] for i in part] for part in parts]

    optim = v5.optimizer_for(model, d, "hard", len(batches(1)))
    p = dict(source=d.source, history=[], global_step=0, epoch=0, best_metric=-1., elapsed=0.,
             checkpointed=False, planned_epochs=epochs, steps_per_epoch=len(batches(1)), replay=quota)
    if resume:
        state = read_pt(resume)
        p = state["extra"]
        if state["config"] != d.cfg or p["source"] != d.source or len(p["history"]) != state["epoch"]:
            raise ValueError("Changed PCDes alignment resume")
        targets.neighbors = p.pop("neighbors")
        recover_best(save, "deep", p["best_sha256"])
        model.load_state_dict(state["model"])
        for obj, key in zip(optim, ("optimizer", "scheduler", "scaler")):
            obj.load_state_dict(state[key])
        if p["checkpointed"]:
            v5._checkpointing(model)
        del state
    else:
        p["baseline"] = v5.evaluate(model, d.val, val)
        print("step0", p["baseline"], flush=True)
        targets.mine(model, rows)
    start = time.monotonic()-p["elapsed"]

    def publish(**live):
        p.update(elapsed=time.monotonic()-start)
        write_json(report, dict(p, config=d.cfg, live=live, training_complete=False))

    for epoch in range(p["epoch"]+1, epochs+1):
        vae.set_seed(42+epoch)
        row = v5.train_epoch(d, model, cache, batches(epoch), tokens, "hard", epoch, p["global_step"],
                             optim, p["checkpointed"], {}, lambda *_: None,
                             progress=lambda **x: publish(epoch=epoch, **x))
        row.update(epoch=epoch)
        p.update(epoch=epoch, global_step=row["global_step"], checkpointed=row["gradient_checkpointing"])
        p["history"].append(row)
        improved = False
        if epoch in plan["validate"]:
            row["val"] = v5.evaluate(model, d.val, val)
            score = row["mean_r1"] = v5.selection(row["val"])[0]
            improved = score > p["best_metric"]
            if improved:
                if not smoke:
                    space(root, 1.5)
                candidate = save/"best.pending.pt"
                vae.save_checkpoint(candidate, model, epoch=epoch, global_step=p["global_step"],
                                    config=d.cfg, best_metric=score, extra=dict(source=d.source))
                p.update(best_metric=score, best_epoch=epoch, best_sha256=sha(candidate))
        publish(epoch=epoch, **{"batch": len(batches(epoch))})
        if improved or epoch % 3 == 0 or epoch == epochs or epoch == stop:
            rolling(root, save, smoke, 4 << 30)
            vae.save_checkpoint(latest, model, *optim, epoch=epoch, global_step=p["global_step"],
                                config=d.cfg, best_metric=p["best_metric"], extra=dict(p, neighbors=targets.neighbors))
        if improved:
            candidate.replace(save/"best.pt")
        print(row, flush=True)
        if epoch == stop:
            return p
    result = dict(p, config=d.cfg, training_complete=True)
    write_json(report, result)
    return result


def smoke_test(root):
    assert fit(root, True, stop=1)["global_step"] == 1
    assert fit(root, True, auto=True)["global_step"] == 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke_test:
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            smoke_test(Path(tmp))
    else:
        root = Path(os.environ["WORK_ROOT"])
        with pc.exclusive(root, RUN):
            fit(root, auto=args.auto_resume, resume=args.resume)
