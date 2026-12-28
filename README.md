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
│   ├── colab_bootstrap.sh    # Colab-side environment & Google Drive persistence setup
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
- **Heavy artifacts live on Colab Google Drive**: Datasets, HuggingFace cache (`HF_HOME`), offline cached latents, and checkpoints stay under `/content/drive/MyDrive/T2S-Text2Smiles`.
- **Execution loop**:
  1. Edit & run fast local smoke tests (`pytest tests/test_smoke.py`) in WSL/Windows.
  2. Push code to Colab via `./scripts/sync_to_colab.sh`.
  3. Launch resumable `fp16` training inside Colab `tmux` via `./scripts/run_remote_tmux.sh`.

## Quick Verification (Zero-Download Local Smoke Test)

```bash
pip install -e . --no-deps
pytest -q tests/test_smoke.py
```
