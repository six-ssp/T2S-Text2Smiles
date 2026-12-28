# AGENTS.md — Operational Guardrails for `T2S-Text2Smiles`

This repository is developed via **Windows → Codex (deep reasoning, non-fast) → WSL → SSH → Google Colab T4 (15GB VRAM)**. Every coding agent operating on this repo MUST follow these rules.

---

## 1. Hard Disk-Space & File-Location Safety (CRITICAL)

- **Local repository path**: `E:\project\T2S-Text2Smiles` (WSL: `/mnt/e/project/T2S-Text2Smiles`).
- **NEVER write large files to `C:\` or WSL `/` (`~`, `/tmp`, `~/.cache`)** — WSL2's `ext4.vhdx` is hosted on `C:\` which has very limited free space.
- **NEVER download datasets, HuggingFace model weights, or checkpoints onto local Windows/WSL disks** unless explicitly instructed to use `E:\` or `D:\`. All heavy files (`data/`, `checkpoints/`, `latent_cache/`, `hf_cache/`) belong strictly on **Colab Google Drive**:
  - `DRIVE_ROOT=/content/drive/MyDrive/T2S-Text2Smiles`
  - `HF_HOME=$DRIVE_ROOT/hf_cache`
  - `TORCH_HOME=$DRIVE_ROOT/torch_cache`
- **NEVER commit** `.pt`, `.pth`, `.ckpt`, `.safetensors`, `.bin`, `.zip`, `.tar.gz`, `.csv`, `.tsv`, `.pkl`, `data/`, or `outputs/` to Git.

---

## 2. NVIDIA T4 GPU Hard Constraints (Colab)

- **Architecture**: NVIDIA Tesla T4 (Turing, Compute Capability 7.5, ~15GB usable VRAM).
- **NO `bf16` and NO `TF32`**:
  - NEVER hardcode `torch.bfloat16` or `bf16-mixed`. T4 lacks native BF16 tensor cores and will crash or fall back to slow emulation.
  - ALWAYS use **`fp16` AMP** (`torch.amp.autocast('cuda', dtype=torch.float16)` + `torch.amp.GradScaler('cuda')`) and guard precision with `t2s.utils.config.resolve_amp_dtype()`.
  - Keep `GradScaler` + gradient clipping (`max_norm=1.0`) enabled to prevent FP16 NaNs in attention / InfoNCE / Flow Matching.
- **Offline Latent Caching (Mandatory for Stage 3)**:
  - Before training Stage 3A (MLP) or Stage 3B (Rectified Flow), precompute and save `z_mol` (from frozen Stage-1 `ChemVAE`) and `c_scibert` / `c_aligned` (from Stage-2 `ChemTextAligner`) as FP16 `.pt` shards on Google Drive.
  - During Stage 3 training, DO NOT load SciBERT or `ChemVAE` onto GPU; reserve the entire 15GB VRAM for the Flow Prior so batch size can reach 64–128 cleanly.
- **Colab Disconnect Resilience (Mandatory for ALL training scripts)**:
  - Every `train_*.py` script MUST support `--resume <path_to_latest.pt>` (or `--auto-resume` checking `$SAVE_DIR/latest.pt`).
  - Save atomic checkpoints (`latest.pt.tmp` → `os.replace` → `latest.pt`) containing `model`, `ema` (if applicable), `optimizer`, `scaler`, `scheduler`, `epoch`, `global_step`, `best_metric`, and `config`.
  - Always launch long remote runs inside **`tmux`** via `scripts/run_remote_tmux.sh`, redirecting stdout/stderr to `$DRIVE_ROOT/logs/<run_name>.log`.

---

## 3. Scientific Integrity & Anti-Leakage Rules (Lessons from LDMol Audit)

1. **Text Encoder**: Use `allenai/scibert_scivocab_uncased` (pure scientific pretraining). Do NOT substitute `molt5-large-caption2smiles` or any model supervised-finetuned on ChEBI-20 text→SMILES.
2. **Dataset Hygiene**:
   - Canonicalize all molecules with RDKit and verify **zero InChIKey overlap** between `train` (including any extra ZINC-250k pretraining molecules!) and `ChEBI-20 val/test` splits.
   - Log exact sample counts before/after filtering and save split manifests to JSON.
3. **Honest Evaluation**:
   - Always report: RDKit `Validity`, `Uniqueness`, `Novelty`, `Exact Match`, `MACCS FTS`, `RDK FTS`, `Morgan FTS`, `FCD` (if installed), and cross-modal retrieval `Recall@1/5/10`.
   - Always run the **Stage 3A Direct MLP Baseline** against **Stage 3B Conditional Rectified Flow** under the exact same Stage-1 VAE and Stage-2 SciBERT encoder to demonstrate the effect of bridging the modality gap.

---

## 4. Coding & Remote Execution Discipline (Optimized for Non-Fast Codex)

Because deep-reasoning Codex turns are thorough but higher latency, minimize back-and-forth SSH trial-and-error:

1. **Single Source of Truth**: Edit code ONLY in the local WSL-accessible repo (`/mnt/e/project/T2S-Text2Smiles`). Push changes one-way to Colab with `scripts/sync_to_colab.sh`. Never hand-edit code directly inside Colab `/content`.
2. **Local Smoke Test BEFORE Every Remote Run**:
   - Every new module or training script MUST support `--smoke-test` (tiny synthetic data, tiny model config `configs/smoke_cpu.yaml`, 2 steps on CPU, zero network download).
   - Run `pytest -q tests/test_smoke.py` locally until 100% green BEFORE syncing to Colab T4.
3. **Structured Machine-Readable Outputs**:
   - Write final evaluation metrics and periodic training summaries to JSON (`$DRIVE_ROOT/runs/<run>/metrics.json`) so remote inspection requires a single SSH command.
4. **Clean Stage-by-Stage Delivery**:
   - M0: Data pipeline (ChEBI-20 + optional ZINC-250k) + InChIKey leakage check + `eval_metrics.py`.
   - M1: Stage 1 `train_chem_vae.py` (target: >90% exact reconstruction on ChEBI-20 val, ~100% validity in SELFIES mode).
   - M2: Stage 2 `train_align.py` + `cache_latents.py` (target: verify Text↔Mol Recall@1/5/10 + export FP16 cache).
   - M3: Stage 3A `train_mlp_baseline.py` vs Stage 3B `train_flow_prior.py` + `sample.py` (with optional Stage-2 Best-of-N reranking).
