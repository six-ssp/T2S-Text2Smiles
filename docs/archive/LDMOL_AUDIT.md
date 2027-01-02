# LDMol Audit: Code & GitHub Issues Breakdown (and How `T2S-Text2Smiles` Fixes Each)

This note records verified findings from inspecting `jinhojsk515/LDMol` source code (`train_encoder.py`, `train_autoencoder.py`, `train_ldmol.py`, `models.py`, `inference_demo.py`) and its public GitHub Issues (`#1`, `#2`, `#4`, `#6`).

---

## 1. What LDMol Actually Implements (Code-Verified)

1. **Stage 1 (`train_encoder.py`)**: 12-layer BERT (`H=1024`, 16 heads, 300-token BPE SMILES vocab, `max_len=127`) trained with **intra-modal** MoCo contrastive learning (InfoNCE + momentum queue) using augmented non-canonical SMILES of the same molecule (`MolAugmenter`). **Not** text-molecule alignment.
2. **Stage 2 (`train_autoencoder.py`)**: Freezes Stage-1 encoder, adds linear bottleneck `1024 -> 64 -> 1024` (producing a **sequence latent** $z \in \mathbb{R}^{127 \times 64}$), and trains a 12-layer causal BERT decoder (`H=768`, ALBEF `xbert.py`) on PubChem 10M (`ngpu=8`).
3. **Stage 3 (`train_ldmol.py`)**: Freezes AE + **frozen `laituan245/molt5-large-caption2smiles` encoder** (`condition_dim=1024`), and trains a 12-layer 1D DiT (`H=768`, 16 heads, `patch_size=1`) with 1000-step DDPM + CFG (`cfg_scale=2.5`).

---

## 2. Open Issues & Community Criticisms (Mostly Unresolved)

| Issue | Core Problem Reported | Impact on Our Project | `T2S-Text2Smiles` Design Fix |
| :--- | :--- | :--- | :--- |
| **Issue `#6`** (`molt5-large-caption2smiles`, unanswered) | LDMol uses `laituan245/molt5-large-caption2smiles` as its frozen text encoder — a model **already supervised-finetuned on ChEBI-20 text-to-SMILES**. | Serious task-leakage / unfair comparison concern: the text encoder already knows how to translate ChEBI-20 captions into SMILES representations before diffusion even begins. | Use **`allenai/scibert_scivocab_uncased`** (pretrained purely on scientific papers, zero SMILES/ChEBI-20 supervision) + explicit Stage-2 contrastive alignment. |
| **Issue `#2`** (`Discrepancy in results when reproducing paper`, follow-ups unanswered) | Multiple users training 1400 epochs on 5–6 GPUs (`global_batch_size=96~100`) failed to reproduce paper metrics. Author replied that released checkpoint used **8×A100 with `64/GPU = 512` global batch size** and "naive DiT is notorious for slow convergence, trained for several days", then stopped replying. | Impossible to train or reproduce faithfully on a single Colab T4 (15GB); `127 × 64 = 8128`-dim latent + 1000-step DDPM is massively over-parameterized for small GPUs. | Compact **Perceiver-Bottleneck VAE** ($z \in \mathbb{R}^{8 \times 32} = 256$ dims — **32× smaller latent volume**) + **Rectified Flow (Flow Matching)** which converges fast at `batch_size=64~128` on 1×T4 and samples in 32–50 ODE steps. |
| **Issue `#4`** (`Dataset differences between paper and code`, unanswered) | Paper claims 10M PubChem molecules for Stage 1 & 2, while default repo configs reference `unpaired_200k.txt` and missing preprocessing pipelines. | Cannot reproduce Stage 1/2 from scratch using the released scripts. | Fully scripted, self-contained data prep for public **ChEBI-20** + optional **ZINC-250k** / **PubChemSTM**, with deterministic split manifests and strict RDKit **InChIKey leakage checks**. |
| **Issue `#1`** (`Conda environment to Docker`, unanswered) | Broken/conflicting `requirements.yaml` that fails `conda-pack` and fresh installs. | High setup friction, especially on ephemeral Colab runtimes. | Minimal `requirements.txt` built on top of Colab's native PyTorch/CUDA stack; zero fragile conda-pack dependencies. |

---

## 3. Summary Principle

Instead of inheriting LDMol's opaque checkpoint, leaky text encoder, or 8×A100 training bottleneck, `T2S-Text2Smiles` takes the **core valid ideas** from the literature:
- **SMILES-enumeration invariance** (from LDMol Stage 1)
- **Explicit SciBERT ↔ Chemical Space contrastive alignment** (from MoleculeSTM / 3M-Diffusion)
- **Compact sequence-agnostic latent manifold + fast Rectified Flow prior** (avoiding both Modality Gap and naive 1000-step DDPM convergence pain)
- **SELFIES internal bridge → RDKit Canonical SMILES** (guaranteeing near-100% chemical validity on modest compute, with raw SMILES mode supported as an ablation).
