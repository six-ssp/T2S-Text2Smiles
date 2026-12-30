"""M7 direct prior: train on compact targets, decode candidates only after fitting."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch

from stage3 import Stage3, emit, vae
import m6_priors
from m7_common import M7Data, headroom
import train_align_v4 as align
from t2s.models.alignment import ResidualProjector

RUN = "stage7_mlp_v4"


class PriorData(M7Data):
    """Verify the selected towers without instantiating a live BERT or VAE."""

    decode = Stage3.decode
    score = Stage3.score

    def __init__(self, root, smoke=False):
        super().__init__(root, smoke)
        self.cache = root / align.CACHE
        path = self.cache / "manifest.json"
        report = json.loads((root / "runs" / align.RUN / "metrics.json").read_bytes())
        self.manifest = meta = json.loads(path.read_bytes())
        if (not report["complete"] or report["compact_sha256"] != vae.digest(path)
                or report["config"] != self.cfg or report["val_len256"] != meta["val_len256"]
                or report["provenance"] != meta["provenance"] or meta["provenance"]["inputs"] != self.source
                or meta["stage2_sha256"] != report["best_sha256"]
                or meta["stage2_sha256"] != vae.digest(self.stage2)
                or meta["online_bit_exact_rows"] != len(self.val)
                or set(meta["splits"]) != set(align.SPLITS)):
            raise ValueError("Incomplete or changed M7 pooled targets")
        self.provenance = dict(stage1_sha256=self.stats["stage1_sha256"],
                               stage2_sha256=meta["stage2_sha256"], manifest=report["compact_sha256"])
        state = torch.load(self.stage2, weights_only=True, map_location="cpu", mmap=True)
        if (state["config"] != self.cfg or state["extra"]["phase"] != "hard"
                or state["extra"]["provenance"] != meta["provenance"]):
            raise ValueError("Wrong selected M7 alignment")
        c = self.cfg["alignment"]
        self.proj = ResidualProjector(c["chem_in_dim"], c["proj_hidden_dim"], c["align_dim"], c["dropout"])
        prefix = "project.chem_proj."
        self.proj.load_state_dict({k[len(prefix):]: v for k, v in state["model"].items()
                                   if k.startswith(prefix)})
        self.proj.eval().requires_grad_(False).to(self.device)

    def pooled(self, name, locked=False):
        if locked:
            raise ValueError("No locked panels in M7-1")
        return align.pooled(self, self.manifest, name)

    def split(self, name, sequence=False, *, locked=False):
        if sequence or locked or name not in ("train_no_leak", "val_len256"):
            raise ValueError("M7 prior uses only canonical ChEBI train / validation")
        rows, text = self.pooled(name)
        path = self.cache / "chem/manifest.json"
        if vae.digest(path) != self.manifest["provenance"]["chem_sha256"]:
            raise ValueError("Changed chemical cache")
        z = align.chemical_shard(self, json.loads(path.read_bytes()), name)
        return dict(z_norm=z.to(self.device), e_text=text.to(self.device),
                    smiles=[r["smiles"] for r in rows])


def run(data, resume=None, auto=False):
    options = dict(run_name=RUN, train_split="train_no_leak", guard=None if data.smoke else headroom)
    if not data.smoke:
        headroom(data.root, 2, verbose=True)
        # Optimization and all feature tensors go out of scope before decoding.
        m6_priors.run(data, "mlp_baseline", resume, auto, fit_only=True, **options)
        headroom(data.root, 1, verbose=True)
        auto = True
    result = m6_priors.run(data, "mlp_baseline", resume, auto, **options)
    val = result["val_512"]
    emit(run=RUN, phase="selected", best_epoch=result["best_epoch"], val_morgan_512=val["morgan_fts"],
         val_mse=val["val_mse_full"], best_sha256=result["best_sha256"], elapsed=result["elapsed"])
    return result


def smoke(root):
    align.run(M7Data(root, True))
    data = PriorData(root, True)
    result = run(data)
    assert result["global_step"] == 2 and result == run(data, auto=True)
    return data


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
            smoke(Path(tmp))
    else:
        run(PriorData(Path(os.environ["WORK_ROOT"])), args.resume, args.auto_resume)
