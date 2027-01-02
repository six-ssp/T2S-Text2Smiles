"""Names and seals for the immutable production scripts. No model imports at CLI startup."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path("/root/autodl-tmp/t2s_work")
PROGRAMS = {
    "corpus": "prepare_m9_corpus",
    "vae": "train_vae_m9",
    "backbone": "m9_backbone",
    "align_chebi20": "train_align_v5",
    "assess": "eval_m9_1",
    "prepare_pcdes": "prepare_m9_3_pcdes",
    "align_pcdes": "train_m9_3_align",
    "enumerate_chebi20": "prepare_m9_2_enum",
    "generator_chebi20": "train_m9_2",
    "generator_pcdes": "train_m9_3",
    "verifier_chebi20": "m9_2_verifier",
    "verifier_pcdes": "m9_3_verifier",
    "evaluate_chebi20": "eval_m9_2",
    "evaluate_pcdes": "eval_m9_3",
}
ARMS = {
    "chebi20": {"rdkit": "neuro_symbolic_v3", "smiles": "smiles_only_v3"},
    "pcdes": {"rdkit": "neuro_symbolic_pcdes", "smiles": "smiles_only_pcdes"},
}
REPORTS = {"chebi20": "stage9_m9_2", "pcdes": "stage9_m9_3"}
CONFIGS = {"corpus_and_vae": "m9_1", "generator_chebi20": "m9_2", "verifier": "verifier_v2"}


def check_config(name, path):
    """Reject drift instead of rewriting the inputs hashed into checkpoints."""
    import yaml

    config = ROOT / "configs"
    expected = yaml.safe_load((config / (CONFIGS[name] + ".yaml")).read_bytes())
    public = yaml.safe_load(path.read_bytes())
    if name == "corpus_and_vae":
        expected["project"]["name"] = "T2S"
    elif name == "verifier":
        # The large verifier overrides its inherited base recipe in config().
        shared = yaml.safe_load((config / "m9_1.yaml").read_bytes())
        expected["verifier"].update(text_model_name=shared["alignment"]["text_model_name"],
                                    gradient_checkpointing=True)
    if public != expected:
        raise ValueError(f"{path.name} differs from the locked {name} recipe")


def check_backbone(root):
    info = json.loads((root / "runs/stage9_corpus/backbone.json").read_bytes())
    if info["fallback_reason"] or info["layers"] != 24 or info["model"]["text_in_dim"] != 1024:
        raise ValueError("The locked recipe requires BiomedBERT-large, not the fallback encoder")


def check_seal(root, benchmark, *, metrics=False):
    folder = root / "runs" / REPORTS[benchmark]
    name = "metrics" if metrics else "weights"
    digest = hashlib.sha256((folder / (name + ".json")).read_bytes()).hexdigest()
    seal = folder / ("metrics.sha256" if metrics else "weights.lock.sha256")
    if digest != seal.read_text(encoding="ascii").strip():
        raise ValueError(f"{benchmark}: {name} digest does not match its seal")
    return digest
