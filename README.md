# T2S-Text2Smiles

**Text-Guided Molecule (SMILES) Generation via Aligned Chemical Latent Space & Conditional Rectified Flow**

A clean, zero-leakage, single-GPU (**Colab T4 15GB**) reproducible framework for text-to-SMILES generation:
1. **Stage 1 — Compact Chemical Latent Space (`ChemVAE`)**: Perceiver-bottleneck Transformer VAE mapping molecules (SELFIES or SMILES) to a smooth, permutation-aware latent space $z_{\text{mol}} \in \mathbb{R}^{K \times d}$ (default $8 \times 32 = 256$ dims) with KL regularization + SMILES-enumeration invariance.
2. **Stage 2 — Explicit Chemical ↔ Text Alignment (`ChemTextAligner`)**: Symmetric InfoNCE (CLIP-style) alignment between the chemical latent space and a **pure scientific text encoder** (`allenai/scibert_scivocab_uncased`, zero downstream SMILES leakage).
3. **Stage 3A — Direct Mapping Baseline (`DirectMLPProjector`)**: Deterministic projection from SciBERT space into chemical latent space (used to measure Modality Gap & One-to-Many Collapse).
4. **Stage 3B — Conditional Rectified Flow Prior (`ConditionalRectifiedFlow`)**: Straight-path Flow Matching with AdaLN + Cross-Attention + Classifier-Free Guidance (CFG), sampling diverse chemical latents in **30–50 ODE steps**, followed by frozen decoding to canonical SMILES and optional **Stage-2 alignment reranking (Best-of-N)**.

---

## Why Not Simply Clone LDMol?

Before building `T2S-Text2Smiles`, we audited the official `LDMol` codebase and its GitHub Issues (`#1`, `#2`, `#4`, `#6`). See [docs/LDMOL_AUDIT.md](docs/LDMOL_AUDIT.md) for the full breakdown:
- **Zero-leakage text encoder**: Replaces LDMol's frozen `molt5-large-caption2smiles` (which is already fine-tuned on ChEBI-20 caption-to-SMILES, raised in LDMol Issue `#6`) with pure scientific-literature **SciBERT**.
- **Single-T4 convergence without 8×A100 batch=512**: Replaces LDMol's $127 \times 64$ (8,128-dim) sequence latent + 1000-step naive DDPM DiT (reproducibility gap raised in Issue `#2`) with a compact $8 \times 32$ (256-dim) Perceiver-VAE latent + **Rectified Flow (Flow Matching)**.
- **Transparent public datasets**: Uses strictly reproducible public datasets (**ChEBI-20**, optional **ZINC-250k** / **PubChemSTM**) with InChIKey deduplication and train/test leakage assertions (fixing Issue `#4`).
- **Clean Colab-native dependencies**: Minimal `requirements.txt` compatible with Colab's preinstalled PyTorch/CUDA (fixing Issue `#1`).

---

## Repository Structure

```text
T2S-Text2Smiles/
├── AGENTS.md                 # Engineering guardrails for Codex (WSL -> SSH -> Colab T4)
├── configs/
│   ├── default_t4.yaml       # Full T4-safe FP16 training configuration
│   └── smoke_cpu.yaml        # Zero-download local CPU smoke-test configuration
├── docs/
│   ├── DESIGN.md             # Mathematical & architectural specification
│   └── LDMOL_AUDIT.md        # Code + GitHub Issues audit of LDMol and our fixes
├── scripts/
│   ├── sync_to_colab.sh      # One-way rsync from WSL to Colab SSH
│   ├── colab_bootstrap.sh    # Add missing Colab packages and run smoke tests
│   └── run_remote_tmux.sh    # Run resumable training jobs inside Colab tmux
├── src/t2s/
│   ├── data/tokenizer.py     # SMILES regex & SELFIES tokenizers
│   ├── models/
│   │   ├── chem_vae.py       # Stage 1: Perceiver-Bottleneck Chemical VAE
│   │   ├── alignment.py      # Stage 2: Chemical <-> SciBERT contrastive alignment
│   │   └── flow_prior.py     # Stage 3A (MLP baseline) & Stage 3B (Conditional Rectified Flow)
│   └── utils/
│       ├── chemistry.py      # RDKit canonicalization, SELFIES bridge, FTS/validity helpers
│       ├── checkpoint.py     # Atomic checkpoint save/load for Colab disconnect recovery
│       └── config.py         # Config loading + T4 FP16/BF16 safety check
└── tests/
    └── test_smoke.py         # Zero-download forward/backward/ODE/checkpoint smoke tests
```

---

## Disk-Safety & Dev Workflow

- **Source of truth**: Keep only lightweight source code locally (e.g. `E:\project\T2S-Text2Smiles`, accessed in WSL as `/mnt/e/project/T2S-Text2Smiles`). **Never** download large datasets or checkpoints onto `C:\` or WSL `~/` (WSL2 `ext4.vhdx` consumes `C:\`).
- **Colab workspace**: `/content/t2s_work` on the ephemeral SSD by default. `scripts/colab_env.sh` sets cache paths and only falls back to Drive when MyDrive exists and the SSD workspace does not. An explicit `WORK_ROOT` takes precedence. Runtime termination loses SSD data; tmux protects against SSH disconnects only.

## M0: from a clean checkout

Run the zero-download tests before syncing. From the repo in Windows PowerShell:

```powershell
E:\anaconda3\python.exe -m pytest -q tests/test_smoke.py --basetemp="$pwd\.pytest_tmp"
```

In WSL (the SSH alias defaults to `colab`):

```bash
./scripts/sync_to_colab.sh
ssh colab 'cd /content/T2S-Text2Smiles && bash scripts/colab_bootstrap.sh'
./scripts/run_remote_tmux.sh m0 'python scripts/prepare_data.py'
ssh colab 'tail -20 /content/t2s_work/logs/m0.log'
# Wait for [tmux] exit=0, then back up metadata only to E:\t2s_artifacts\m0
./scripts/pull_artifacts.sh m0
```

For later runs, `./scripts/pull_artifacts.sh runs` pulls only metrics, manifests and best.pt.
The bootstrap uses the native Colab stack and installs only missing requirements. With
RDKit and SELFIES installed, `python scripts/prepare_data.py --smoke-test` runs a
synthetic overlap case without retaining files. No real data is needed for tests.

### ChEBI-20 contract

Under `$WORK_ROOT/data/chebi20`, each JSONL row has `cid`, canonical `smiles`,
`inchikey`, `selfies` and `description`. Inputs are SHA256-checked at a fixed
MolT5 commit. Use **train_no_leak.jsonl** for training and novelty. Only this split
fits vocabularies. The unpruned clean train.jsonl is for auditing. No held-out
rows are removed for overlap, sequence length or unknown tokens. Raw overlaps count
distinct full InChIKeys before SELFIES conversion; even a held-out key that fails
conversion is barred from training.
If SELFIES conversion fails on a held-out split, an additional `<split>_rdkit.jsonl`
preserves **all** RDKit-valid references in original order (null SELFIES on failure).
Use this file for full benchmark evaluation, not the smaller dual-representation subset.

`data_stats.json` includes source URLs, checksums, drop reasons, split hashes and
linear percentiles. Molecular lengths exclude BOS/EOS; overflow counts include both.
Vocabulary sizes include pad, BOS, EOS and unknown. Check overflow before choosing
a length cap: the tokenizer truncates overlong inputs, which can change identity.

### Evaluation on Colab

```bash
source scripts/colab_env.sh
data="$WORK_ROOT/data/chebi20"
python scripts/eval_metrics.py --pred-jsonl predictions.jsonl \
  --ref-jsonl "$data/test_rdkit.jsonl" --train-jsonl "$data/train_no_leak.jsonl" \
  --out-json "$WORK_ROOT/runs/example/metrics.json"
```

Supply one object with `smiles` or `pred_smiles` per reference in order; use an empty
string for failed predictions. CIDs, when present on both sides, must match.
Validity and canonical exact match use all rows. Uniqueness is over valid predictions;
novelty is over distinct valid canonical predictions (null without training input).
BLEU-2/4 use unsmoothed character corpus BLEU with effective order; mean Levenshtein
uses the same original strings. MACCS/RDK/Morgan (radius 2, 2048 bits) Tanimoto
means use valid pairs. Optional CPU FCD compares valid predictions with all references
(null without fcd_torch, fewer than two samples, or `--no-fcd`). Use
`python scripts/eval_metrics.py --smoke-test` for a synthetic check.
