# T2S-Text2Smiles

**Text-to-SMILES with aligned chemical latents, rectified flow and dual-memory decoding**

Single-GPU (**Colab T4 15GB**) text-to-SMILES generation with InChIKey-disjoint training and evaluation:
1. **Stage 1 — Compact Chemical Latent Space (`ChemVAE`)**: Perceiver-bottleneck Transformer VAE mapping molecules (SELFIES or SMILES) to a compact latent space $z_{\text{mol}} \in \mathbb{R}^{K \times d}$ (default $32 \times 24 = 768$ dims) with KL regularization + SMILES-enumeration invariance.
2. **Stage 2 — Explicit Chemical ↔ Text Alignment (`ChemTextAligner`)**: Symmetric InfoNCE (CLIP-style) alignment between the chemical latent space and a **pure scientific text encoder** (`allenai/scibert_scivocab_uncased`, no caption-to-SMILES fine-tuned initialization).
3. **Stage 3A — Direct Mapping Baseline (`DirectMLPProjector`)**: Deterministic projection from SciBERT space into chemical latent space (used to measure Modality Gap & One-to-Many Collapse).
4. **Stage 3B — Conditional Rectified Flow Prior (`ConditionalRectifiedFlow`)**: Straight-path Flow Matching with AdaLN + Cross-Attention + Classifier-Free Guidance (CFG), sampling diverse chemical latents in **30–50 ODE steps**, followed by frozen decoding to canonical SMILES and optional **Stage-2 alignment reranking (Best-of-N)**.
5. **M4 — Decoded candidate consensus and hybrid generation**: rank eight Flow samples using re-encoded chemistry and Morgan consensus, or let the pretrained decoder attend jointly to a predicted MLP prior and live SciBERT tokens.

See [the end-to-end results](docs/RESULTS.md) for both test denominators, the chemical-prior ablation, validation locks and eight hand-written probes. M4 reuses the **previously viewed M3 test set**; it is not an independent holdout.

---

## Results at a glance

**504/3,273 eligible test prompts (15.40%)** and **504/3,300 full prompts
(15.27%)** matched exactly with the hybrid decoder and weighted Beam=8.
The same eight beams scored by language likelihood alone yielded 479
matches. For a different trade-off, weighted Flow produced fewer matches
but higher novelty (91.45% vs 61.16%). Novelty here is relative to ChEBI
training strings. Do not compare reconstruction, retrieval and generation
percentages as though they were the same task.

| Stage | Task and scope | Outcome | Second measure | Note |
|:---|---:|---:|---:|---:|
| M0 | Filtered training | 26,252 rows | 0 shared keys | 26,015 length eligible |
| M1-v1 | Reconstruction · val 3,274 | 42.36% exact | .7173 Morgan | Original VAE |
| M1-v2 B | Reconstruction · val 3,274 | 87.02% exact | .9414 Morgan | Phase B epoch 5 |
| M1-v2 A | Reconstruction · val 3,274 | 88.64% exact | .9492 Morgan | Locked Phase A EMA |
| M2 | Retrieval · test 3,273 | 63.49% T→M R@1 | 63.21% M→T R@1 | Paired-row retrieval |
| M3A MLP | Generation · test 3,273 | 45 (1.37%) | 0.3069 Morgan | 2.8177 FCD |
| M3B Flow ×1 | Generation · test 3,273 | 113 (3.45%) | 0.3236 Morgan | 3.8455 FCD |
| M3B Flow ×8 raw | Generation · test 3,273 | 100 (3.06%) | 0.3185 Morgan | 3.8610 FCD |
| M4-A Flow ×8 weighted | Generation · test 3,273 | 166 (5.07%) | 0.3808 Morgan | 2.8450 FCD |
| M4-A Flow ×8 weighted | Generation · val 512 | 20 (3.91%) | 0.3910 Morgan | 4.5730 FCD |
| M4-A Flow ×16 weighted | Generation · val 512 | 20 (3.91%) | 0.3994 Morgan | 4.2671 FCD |
| M4-B greedy | Generation · test 3,273 | 430 (13.14%) | 0.5378 Morgan | 0.8750 FCD |
| M4-B beam 8 raw | Generation · test 3,273 | 479 (14.63%) | 0.5851 Morgan | 0.6035 FCD |
| M4-B beam 8 weighted | Generation · test 3,273 | 504 (15.40%) | 0.5953 Morgan | 0.5737 FCD |

The val-512 search selected **0.25 × length-normalized log probability +
1 × re-encoded cosine + 0.5 × Morgan consensus** for Beam=8. Dropping the
chemical prior reduced greedy validation matches from 78 to 63. Flow's
validation oracle improved from 51 to 65 hits when doubling the candidate
bank, yet both selectors returned 20 hits. N=16 was a validation-only probe.

## Why Not Simply Clone LDMol?

The [repository audit](docs/LDMOL_AUDIT.md) found a task-fine-tuned
caption-to-SMILES tower in LDMol. We start with scientific pretraining
instead, then learn alignment only on the filtered training split.
This controls a source of prior supervision; it does not prove that
SciBERT never saw a molecule in a paper or that LDMol saw test labels.

A high similarity score in continuous space need not preserve the next
SELFIES token. M3's raw best-of-eight increased cosine but lost 13 exact
matches. M4-A therefore scores actual decoded structures, and M4-B lets
each decoder step read the description alongside the chemical prior.
See the [validation perturbation experiment](docs/RESULTS.md) for what
we measured on our VAE, distinct from the LDMol audit. Adding standardized
noise of RMS 0.20 → 0.66 cut reconstruction from 233 to 101 of 256.
Predicted MLP and Flow latents had RMSE 0.678 and 0.834 respectively;
these are structured errors, not equivalent to Gaussian noise.

---

## Repository Structure

```text
T2S-Text2Smiles/
├── AGENTS.md                 # Engineering guardrails for Codex (WSL -> SSH -> Colab T4)
├── configs/
│   ├── default_t4.yaml       # Full T4-safe FP16 training configuration
│   └── smoke_cpu.yaml        # Zero-download local CPU smoke-test configuration
├── docs/
│   ├── RESULTS.md            # M0–M4 results, validation locks, ablations and probes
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
│   │   ├── flow_prior.py     # Stage 3A (MLP baseline) & Stage 3B (Conditional Rectified Flow)
│   │   └── hybrid_decoder.py # Stage 4: predicted chemical slots + live SciBERT tokens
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

## M1-v2: canonical SELFIES reconstruction

See [the M1-v1 vs M1-v2 comparison](docs/M1_V2_RESULTS.md) for full validation,
length buckets, the latent scale miss and the measured T4 runtime.

After M0, run `python scripts/train_chem_vae.py --smoke-test` and the local
pytest suite. In WSL, wait for each tmux job to log `[tmux] exit=0` before
starting the next one:

```bash
bash scripts/sync_to_colab.sh
bash scripts/run_remote_tmux.sh stage1_views 'pytest -v && python scripts/prepare_views.py'
ssh colab 'tail /content/t2s_work/logs/stage1_views.log'
# For comparison when the original v1 checkpoint and report are available:
bash scripts/run_remote_tmux.sh stage1_diag 'python scripts/diagnose_stage1.py'
bash scripts/run_remote_tmux.sh unlabeled_v2 'python scripts/prepare_unlabeled_smiles.py'
bash scripts/pull_artifacts.sh runs m1_v2 metadata
bash scripts/run_remote_tmux.sh stage1_vae_v2 'pytest -v && python scripts/train_chem_vae.py --auto-resume'
ssh colab 'tail /content/t2s_work/logs/stage1_vae_v2.log'
# Transfer metadata, v1 comparison, full metrics and best EMA to E:\t2s_artifacts\m1_v2:
bash scripts/pull_artifacts.sh runs m1_v2
```

`--auto-resume` continues from the last complete epoch in
`$WORK_ROOT/checkpoints/stage1_vae_v2/latest.pt` (or use `--resume PATH` with
that training state). Preserve `best_a.pt` and `best.pt` alongside it: these
are **EMA inference** checkpoints, not optimizer state. Each phase ranks
checkpoints by greedy canonical exact match and then Morgan on a fixed 512
eligible validation rows. Re-running after Phase B repeats final evaluation.

Phase A uses 60k PubChemSTM + 50k ZINC (120k if only one source is available)
and twice the eligible ChEBI training set. InChIKeys are disjoint from all
three ChEBI splits. Within source, prioritize lengths 60–254, sampling the
rest uniformly. Fit `data/stage1_unlabeled/vocab_selfies_v2.json` on the
training union only. Use this vocabulary with the v2 checkpoint downstream.
Phase A evaluates every three epochs for 15 epochs; if epoch one exceeds
240 seconds it switches to 80k unlabeled rows and 12 total epochs. Phase B
starts from the best A EMA, resets AdamW and warmup/cosine decay, and evaluates
every five epochs over 25 ChEBI-only epochs.

The view generator directly encodes randomized SMILES, requiring a distinct,
in-vocabulary SELFIES string that round-trips to the original canonical SMILES.
Molecules without a usable view still contribute canonical CE and KL, not
paired cosine distance. Pair eligible ChEBI rows on 25% of batches in A
and every batch in B once the loss is active. The probe samples 500 distinct validation molecules with a usable
pair and reports flattened posterior cosine and unnormalized L2 distance.
`active_dims` counts posterior-mean coordinates with population variance >0.01;
`kl_raw` is in nats per coordinate, before free bits.

`runs/stage1_vae_v2/metrics.json` includes per-epoch loss history, best EMA hash,
full evaluation and up to five length-eligible errors (SELFIES lengths without
BOS/EOS). `val_all` treats overlength rows as invalid, inexact predictions, not
truncated inputs; `val_len256` excludes them. Unknown validation symbols are not
filtered. FTS uses valid pairs only. Novelty excludes all training-union
molecules; `novelty_vs_chebi` uses only ChEBI for comparison with v1.
Cross-modal recall needs Stage 2.

## M2: SciBERT alignment and frozen feature export

On Windows, start **one** dashboard/poller from the repo:

```powershell
python scripts/dashboard_server.py --port 8765 --poll-interval 45 --write-snapshot
```

The poller publishes `E:\t2s_artifacts\live_colab.json` atomically and skips
SSH while the WSL job wrapper holds the lock. If SSH is already occupied,
use `--no-remote` **instead of** `--write-snapshot` and run
`python scripts/monitor_colab.py --kernel` separately (requires the WSL
Colab CLI). This fallback reads telemetry without opening another SSH session.
Never run two snapshot writers. Both modes wait locally.

After local `pytest -q tests/test_smoke.py`, from WSL, run these jobs
**one at a time**. Each launch syncs local sources and returns immediately.
Check the dashboard for exit status before starting the next job.

```bash
bash scripts/colab_job.sh m2_tests 'OMP_NUM_THREADS=2 pytest -v'
bash scripts/colab_job.sh select_stage1 'python scripts/select_stage1.py'
# If Phase A wins:
bash scripts/colab_job.sh pull m1_v2_a
bash scripts/colab_job.sh stage2_align 'export OMP_NUM_THREADS=2 HF_HUB_DISABLE_XET=1; python scripts/train_align.py --auto-resume && python scripts/cache_latents.py'
# After export and verification:
bash scripts/colab_job.sh pull m2
```

The selector checks both M1-v2 hashes, evaluates the Phase A EMA against
the Phase B full evaluation, and records `runs/stage1_vae_v2/frozen.json`.
It does not overwrite either candidate. The aligner requires the matching
v2 vocabulary, M0 splits and augmented views. Only canonical eligible training
rows contribute to `latent_stats.pt`; the FP16 multi-view cache is tied to
the locked checkpoint and data hashes. Keep `latest.pt` and `best.pt`
together for epoch-boundary resume. Never use the test split for selection.

The full protocol ranks the paired **row** by cosine (stable index tie-break)
after FP16 embedding storage and FP32 renormalization. The 64-way diagnostic
uses a seed-42 permutation and 51 full disjoint batches, excluding 10 rows
from that diagnostic only. Selection maximizes mean bidirectional R@10,
then text-to-molecule R@1. Results and five fixed-seed examples are in
`runs/stage2_align/metrics.json`.

M3 must consume only the shards listed in the completed
`latent_cache/manifest.json`. Use `z_norm` for training and reranking;
restore `z_norm.float() * z_std + z_mean` before decoding. Mask out
`True` positions in `text_pad_mask`. Token states are cut/padded to 160
**after** the 224-token encoder pass so `e_text` matches retrieval.
Test shards are export-only until final M3 evaluation. No shards leave Colab.

## M3: cached priors and one locked evaluation

Use the original verified M2 workspace and vocabulary. On Windows with the
existing project-local SELFIES package, set `$env:PYTHONPATH="$pwd\.venv\m0;$pwd\src"`.
Run `python -m pytest -q tests/test_smoke.py --basetemp="$pwd\.pytest_tmp"`
and `python -m pytest -v --basetemp="$pwd\.pytest_tmp"`. No Hugging Face
downloads are needed for the synthetic CPU tests. Production evaluation
requires diffusers on Colab. The MLP fallback uses the same parameter names
as timm. Leave Colab's native PyTorch and transformers unchanged.

From WSL, wait for each tmux job to finish:

```bash
bash scripts/colab_job.sh m3_tests 'OMP_NUM_THREADS=2 pytest -v'
bash scripts/colab_job.sh stage3a_mlp 'python scripts/train_mlp_baseline.py --auto-resume'
bash scripts/colab_job.sh stage3b_flow 'python scripts/train_flow_prior.py --auto-resume'
bash scripts/colab_job.sh stage3_val 'python scripts/sample_and_eval.py'
# Only once, after reviewing runs/stage3_eval/lock.json:
bash scripts/colab_job.sh stage3_eval 'python scripts/sample_and_eval.py --final'
bash scripts/colab_job.sh pull m3
```

The full resume state is in `checkpoints/<run>/latest.pt`; the inference-only
`best.pt` contains the selected MLP or EMA flow. A lock binds both to the
M1/M2 hashes and cache manifest. Both test denominators share one candidate
bank. Predictions stay on Colab. The allowlisted pull verifies SHA-256 and
writes model-specific dashboard views in `m3a` and `m3b`. See
[the M3 report](docs/M3_RESULTS.md) for metric definitions and limitations.

## M4: re-encoded consensus and dual-memory decoding

Use one dashboard writer and the local M3 test commands above. After a
runtime reset, follow the M0 sync/bootstrap instructions first (use the
dashboard SSH lock for foreground transfers). Run these commands in WSL,
waiting for each tmux log to end with `[tmux] exit=0`. On an intact M3
workspace skip the first three commands.

```bash
bash scripts/colab_job.sh m4_data 'python scripts/prepare_data.py'
bash scripts/colab_job.sh restore m4
bash scripts/colab_job.sh m4_cache 'export HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=2; python scripts/cache_latents.py --restore'
bash scripts/colab_job.sh m4_tests 'CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 pytest -v --basetemp="$WORK_ROOT/.pytest_tmp"'
bash scripts/colab_job.sh stage4_mbr 'python scripts/eval_onmanifold_rerank.py'
bash scripts/colab_job.sh stage4_hybrid 'python scripts/train_hybrid_decoder.py --auto-resume'
bash scripts/colab_job.sh stage4_eval 'python scripts/eval_hybrid.py'
bash scripts/colab_job.sh pull m4
```

Restore verifies the M0 manifest, six inference files and three reports
from `E:\t2s_artifacts`. It uses the locked coordinate statistics rather than
refitting them or regenerating training augmentations. The exporter checks
the M3 manifest digest, validation retrieval and FP16 decode round trip.
No M1–M3 optimizer is run. A fresh runtime has no hybrid resume state;
`--auto-resume` continues only if the remote `latest.pt` survives.

M4-A replays Heun (40 steps, CFG 3). Choose α on seeds 42000–42007,
then evaluate the same rule on prefixes of 1, 8 and 16 including eight
additional seeds. Only eight candidates are generated per test prompt
(73000–73007). If the old held-out trace is missing, regenerate the
three M3 columns together and verify their aggregate scores before
reuse. This is not proof of byte-identical lost predictions.

M4-B uses 32 MLP slots, up to 224 SciBERT tokens and canonical SELFIES
targets. The ranking tower and MLP stay frozen. The hybrid fine-tunes
its own upper eight text layers and the decoder. Use FP16, 64 × 2,
25–30 complete epochs (65-minute soft target), EMA selection on 256
validation prompts every five epochs by exact then Morgan. Greedy and
beam share incremental KV decoding. Compare five and eight beams;
score the **same** eight with and without reranking. Lock α and the
three weights separately on 512 validation rows in
`$WORK_ROOT/runs/stage4_eval/{alpha,weights}.json` before each test.

Use `--smoke-test` on each Python entry point for offline CPU checks.
Completed evaluations refuse to overwrite results. The pull checks the
EMA digest and nested M4-A report and writes only `hybrid_best.pt`,
`metrics.json` and `m4a_rerank_metrics.json` to `E:\t2s_artifacts\m4`.
The dashboard summarizes weighted Beam=8 on eligible test prompts;
the epoch curve shows quick greedy validation, not test performance.
