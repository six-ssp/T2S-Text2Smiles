"""Train the cached deterministic M3A baseline; --v2 uses the compact M5-1 cache."""
import json
import sys

import torch

from cache_latents_v2 import ALIGN_RUN, CACHE, checked_split, export
from stage2_data import ChemicalData
from stage3 import Stage3, emit, main, mlp_score, read_pt, vae, validate, verified
from t2s.models.alignment import ResidualProjector


class CompactStage3(Stage3):
    """Only paired ChEBI training/validation tensors. Neither tower runs during fitting."""
    compact = True

    def __init__(self, root, smoke):
        self.root, self.smoke = root, smoke
        self.cache = root / CACHE
        manifest = self.cache / "manifest.json"
        if smoke and not manifest.exists():
            export(root, True)
        meta = json.loads(manifest.read_text())
        self.shards = meta["splits"]
        stage2 = root / "checkpoints" / ALIGN_RUN / "best.pt"
        stats = root / "latent_cache/latent_stats.pt"
        if vae.digest(stage2) != meta["stage2_sha256"] or vae.digest(stats) != meta["stats_sha256"]:
            raise ValueError("Changed Stage 2 v2 weights or M2 statistics")
        # Map on CPU and copy just the small chemistry projection used to report cosine.
        state = torch.load(stage2, map_location="cpu", weights_only=True, mmap=True)
        self.cfg = state["config"]
        vae.set_seed(self.cfg["project"]["seed"])
        data = ChemicalData(root, self.cfg, smoke, export_only=True)
        self.device, self.dtype, self.enabled = data.device, data.dtype, data.enabled
        self.tok, self.vae_path = data.tok, data.path
        self.rows = {"train_no_leak": data.train, "val_len256": data.val}
        train = data.train if smoke else verified(data.folder, vae.TRAIN)
        self.train_smiles = {r["smiles"] for r in train}
        stats = read_pt(stats)
        if not data.lock["sha256"] == meta["stage1_sha256"] == stats["stage1_sha256"]:
            raise ValueError("Changed Stage 1 weights")
        self.mean, self.std = (stats[k].to(self.device) for k in ("z_mean", "z_std"))
        self.provenance = {k: meta[k] for k in ("stage1_sha256", "stage2_sha256", "stats_sha256")}
        self.provenance["manifest"] = vae.digest(manifest)
        c = self.cfg["alignment"]
        self.proj = ResidualProjector(c["chem_in_dim"], c["proj_hidden_dim"], c["align_dim"])
        prefix = "project.chem_proj."
        self.proj.load_state_dict({k[len(prefix):]: v for k, v in state["model"].items()
                                   if k.startswith(prefix)})
        self.proj.eval().requires_grad_(False)

    def split(self, name, sequence=False, *, locked=False):
        if sequence or name not in self.rows:
            raise ValueError("Only compact train/validation features are allowed")
        rows = self.rows[name]
        batch = checked_split(self.cache, name, rows, self.cfg, self.shards[name]["sha256"])
        return dict(e_text=batch["e_text"].to(self.device), z_norm=batch["z_norm"].to(self.device),
                    smiles=[r["smiles"] for r in rows])

    def select(self, save, history, net, val):
        """Replay only M3A's scheduled checkpoints after fitting. Never choose by test."""
        self.proj.to(self.device)
        leader = None
        for row in history:
            if "candidate_sha256" not in row:
                continue
            path = save / f"candidate_{row['epoch']}.pt"
            if vae.digest(path) != row["candidate_sha256"]:
                raise ValueError("Validation candidate changed")
            net.load_state_dict(read_pt(path)["model"])
            replay = validate(self, net, val, False)
            if abs(replay["val_mse"] - row["val_mse"]) > 1e-6:
                raise ValueError("Validation MSE replay mismatch")
            row.update(replay)
            score = mlp_score(row)
            emit(replay_epoch=row["epoch"], score=score, **replay)
            if leader is None or score > leader:
                leader, best_epoch = score, row["epoch"]
                vae.save_checkpoint(save / "best.pt", net, epoch=best_epoch,
                                    global_step=row["global_step"], best_metric=score[0],
                                    config=self.cfg, extra=dict(provenance=self.provenance))
        if leader is None:
            raise ValueError("No validation checkpoints")
        return best_epoch


if __name__ == "__main__":
    if "--v3" in sys.argv:
        from m6_priors import main as matched_main
        matched_main("mlp_baseline")
    else:
        main("mlp_baseline", CompactStage3)
