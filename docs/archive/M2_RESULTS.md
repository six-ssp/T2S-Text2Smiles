# M2 · ChEBI-20 validation retrieval

**Epoch 23** of 25 had the highest mean of the two full-validation R@10
values (93.65%). It was selected before opening the test split for cache
export. These are paired-row retrieval results, **not** generation accuracy.
No test retrieval or Stage 3 training was performed.

## Frozen encoder decision

Both checkpoints used the same Stage 1 v2 vocabulary and evaluation routine.
Phase B scores were taken from the existing full evaluation after verifying
the checkpoint hash. Phase A was evaluated in full, not on the quick subset.

| EMA | Split | Exact | Validity | Unique | Novel | MACCS | RDK | Morgan |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A, epoch 12 | 3,274 eligible | **88.64%** | 100% | 99.69% | 98.47% | .9843 | .9706 | .9492 |
| B, epoch 5 | 3,274 eligible | 87.02% | 100% | 99.66% | 98.25% | .9804 | .9643 | .9414 |
| A, epoch 12 | 3,301 all | 87.91% | 99.18% | 99.69% | 98.47% | .9843 | .9706 | .9492 |
| B, epoch 5 | 3,301 all | 86.31% | 99.18% | 99.66% | 98.25% | .9804 | .9643 | .9414 |

FCD was null. Overflows count as failures, not as valid pairs for fingerprint
similarities. Phase A won on eligible exact match by 1.62 percentage points.
Its 500-pair invariance cosine was .9372 vs .9457 for B. Its raw validation
posterior mean/std were .9523 / 4.7572. None of these validation statistics
were used to standardize training inputs.

## Best SciBERT checkpoint

| Candidates | Query | R@1 | R@5 | R@10 |
|---|---|---:|---:|---:|
| 3,274 | Text | **64.26%** | 89.68% | **93.46%** |
| 3,274 | Molecule | 63.23% | 89.52% | 93.83% |
| 64 | Text | **95.53%** | 99.33% | 99.79% |
| 64 | Molecule | 95.28% | 99.42% | 99.75% |

Mean positive cosine .865318; off-diagonal mean .000148. The 64-way
comparison is an average over 51 fixed random batches (3,264 queries,
seed 42). It is not directly interchangeable with full retrieval.
The five fixed validation probes in `metrics.json → samples` include prompts,
reference and retrieved SMILES, top-1 cosine and reference cosine. Four ranked
first; CID 91828242 ranked third (top-1 .9317 vs paired .9025).

### Training curve

| Epoch | InfoNCE | Text R@1 | Text R@10 | Molecule R@1 | Molecule R@10 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.1782 | 6.78% | 36.59% | 9.13% | 40.53% |
| 3 | 1.0976 | 27.58% | 75.44% | 28.01% | 75.87% |
| 5 | .6120 | 37.23% | 84.36% | 37.63% | 84.91% |
| 10 | .2674 | 49.73% | 91.26% | 48.38% | 90.75% |
| 15 | .1634 | 55.83% | 91.88% | 55.22% | 92.09% |
| 20 | .1114 | 62.37% | 93.31% | 61.09% | 93.92% |
| **23** | .1014 | **64.26%** | **93.46%** | **63.23%** | **93.83%** |
| 25 | .0969 | 64.57% | 93.40% | 63.01% | 93.83% |

Tesla T4, 128 examples per step, 203 steps per epoch, 5,075 optimizer
updates, zero AMP skips. Peak PyTorch allocated memory was 3,401 MiB;
GPU snapshots during training showed 6,153 MiB in use. The full per-epoch
record is in `metrics.json → history`. Local and Colab pytest: 24 passed each.

## Offline cache audit

| Split | Input | Eligible | Shards | Token sequences clipped at 160 |
|---|---:|---:|---:|---:|
| train_no_leak | 26,252 | 26,015 | 204 | 805 |
| val_len256 | 3,301 | 3,274 | 26 | 128 |
| test_len256 (export only) | 3,299 | 3,273 | 26 | 104 |

Input counts are SELFIES-convertible rows before the 256-position limit.
103,074 augmented chemical views were pre-encoded for alignment only.
All 256 exported shards passed shape, dtype, finiteness, padding and metadata
checks. Per row: FP16 `z_norm[32,24]`, `e_mol[256]`, `e_text[256]`,
`text_seq[160,768]`, boolean `text_pad_mask[160]` (true means padding).
Canonical train FP16 mean/std: -7.63e-8 / 1.00000012. Across 768 coordinates,
maximum absolute mean and deviation of std from 1 were 3.98e-5 and 4.45e-5
or less. Recomputed validation retrieval matched at both candidate sizes.
All 32 decoded validation outputs matched direct Stage 1 decoding;
30/32 matched ground truth in both paths.

Use the [M2 run instructions](../README.md#m2-scibert-alignment-and-frozen-feature-export)
with the original M1-v2 data and vocabulary. For code rollback without changing
the worktree use `git worktree add --detach ../t2s-pre-m2 d0b56a4`. Original
M1 checkpoints were not overwritten. The alignment training state and M3
shards are on ephemeral Colab storage only.

### Verified backups on E:

| Relative to `E:\t2s_artifacts` | SHA-256 |
|---|---|
| `m1_v2/best_a.pt` | `aac3254279c3180ac43f95a2c2c49630e37ac4d04026ea32e15c49ffb8aa69fe` |
| `m2/best.pt` | `d628d764b23170fd07cfd281462645705e049359cff0f84b06204739941e2671` |
| `m2/latent_stats.pt` | `7a89e4d436ac3a9c4ff5f7d1ca5fe9154a89c3ab099660ea43d5a69f8de63930` |

The local checkpoint loads as epoch 23 and all its tensors are finite.
The FP32 stats file contains both checkpoint hashes. The original dashboard
process still polled SSH during this run; HTTP 429 responses were observed.
The independent kernel-mode monitor wrote atomic snapshots without opening
a second SSH connection. Use a single poller as documented for future runs.
