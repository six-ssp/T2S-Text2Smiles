# ChEBI-20 · From aligned latents to hybrid generation

**Which change helped?** Holding the eight Flow draws fixed and scoring
decoded structures recovered 166 rather than 100 exact matches on 3,273
eligible test prompts. Doubling the validation bank from 8 to 16 increased
coverage, but recovered no additional exact matches in aggregate.
On those test prompts the hybrid recovered 430 with greedy decoding,
479 with raw beam search and **504 (15.40%)** with three-signal reranking.
The largest increase was from changing the decoder, not increasing N.
Relative to raw Beam=8, reranking added 25 matches and improved Morgan
by .0102. Relative to M4-A, however, novelty fell from 91.45% to 61.16%.
Use M4-A as a higher-novelty comparison, not as the leading exact-match model.

M4 reuses the previously reported M3 test set. This is a paired comparison,
**not a new unseen holdout**. Model selection used validation only. Results
are from one run; no claim of statistical significance is made.

## What each stage measures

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

M0 removed 147 rows from 26,399 convertible training examples.
The 79 validation and 68 test InChIKey overlaps fell to zero. The
[unlabeled training union](M1_V2_RESULTS.md) was checked separately.
Vocabulary fitting excluded held-out splits. [M2](M2_RESULTS.md) froze
the stronger full-validation Phase A EMA, not Phase B. For R@1/5/10 on
3,274 validation rows, text→molecule was 64.26/89.68/93.46% and
molecule→text 63.23/89.52/93.83%. On 3,273 test rows these were
63.49/89.43/93.55% and 63.21/90.31/94.07% respectively. Retrieval
has a finite list containing the answer; generation does not.

## Paired generation results

Exact is count (rate). MACCS, RDK and Morgan are Tanimoto similarities.
Edit and FCD are lower-is-better. Cos is the **post-decode** re-encoded
alignment for every row of this table, not [M3's latent cosine](M3_RESULTS.md).

### test_len256 · 3,273 prompts

| Method | Exact | Valid | Unique | Novel | BLEU-2 | BLEU-4 | Edit | MACCS | RDK | Morgan | FCD | Cos |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M3A MLP | 45 (1.37%) | 100.00% | 95.29% | 89.48% | 0.7135 | 0.6051 | 32.2243 | 0.6356 | 0.4375 | 0.3069 | 2.8177 | 0.7680 |
| M3B Flow ×1 | 113 (3.45%) | 99.91% | 99.30% | 92.55% | 0.6610 | 0.5631 | 32.8656 | 0.6447 | 0.4354 | 0.3236 | 3.8455 | 0.7428 |
| M3B Flow ×8 raw | 100 (3.06%) | 99.94% | 99.11% | 93.12% | 0.6566 | 0.5586 | 33.2206 | 0.6441 | 0.4307 | 0.3185 | 3.8610 | 0.7593 |
| M4-A Flow ×8 weighted | 166 (5.07%) | 100.00% | 99.02% | 91.45% | 0.7599 | 0.6593 | 28.8136 | 0.7076 | 0.5083 | 0.3808 | 2.8450 | 0.8721 |
| M4-B greedy | 430 (13.14%) | 99.91% | 96.30% | 66.81% | 0.8233 | 0.7535 | 22.4125 | 0.7915 | 0.6504 | 0.5378 | 0.8750 | 0.8385 |
| M4-B beam 8 raw | 479 (14.63%) | 99.91% | 93.67% | 57.13% | 0.8484 | 0.7877 | 20.0089 | 0.8191 | 0.6901 | 0.5851 | 0.6035 | 0.8532 |
| M4-B beam 8 weighted | 504 (15.40%) | 100.00% | 94.56% | 61.16% | 0.8646 | 0.8027 | 19.8668 | 0.8276 | 0.7003 | 0.5953 | 0.5737 | 0.8805 |

### test_rdkit · 3,300 prompts

| Method | Exact | Valid | Unique | Novel | BLEU-2 | BLEU-4 | Edit | MACCS | RDK | Morgan | FCD | Cos |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M3A MLP | 45 (1.36%) | 99.18% | 95.29% | 89.48% | 0.6602 | 0.5599 | 36.8185 | 0.6304 | 0.4340 | 0.3044 | 2.8271 | 0.7617 |
| M3B Flow ×1 | 113 (3.42%) | 99.09% | 99.30% | 92.55% | 0.6077 | 0.5177 | 37.4545 | 0.6394 | 0.4319 | 0.3209 | 3.8412 | 0.7367 |
| M3B Flow ×8 raw | 100 (3.03%) | 99.12% | 99.11% | 93.12% | 0.6036 | 0.5135 | 37.8067 | 0.6389 | 0.4272 | 0.3159 | 3.8587 | 0.7531 |
| M4-A Flow ×8 weighted | 166 (5.03%) | 99.18% | 99.02% | 91.45% | 0.7050 | 0.6117 | 33.4358 | 0.7019 | 0.5042 | 0.3777 | 2.8410 | 0.8649 |
| M4-B greedy | 430 (13.03%) | 99.09% | 96.30% | 66.81% | 0.7645 | 0.6997 | 27.0870 | 0.7851 | 0.6450 | 0.5334 | 0.8960 | 0.8316 |
| M4-B beam 8 raw | 479 (14.52%) | 99.09% | 93.67% | 57.13% | 0.7884 | 0.7320 | 24.7030 | 0.8124 | 0.6844 | 0.5804 | 0.6279 | 0.8462 |
| M4-B beam 8 weighted | 504 (15.27%) | 99.18% | 94.56% | 61.16% | 0.8047 | 0.7472 | 24.5621 | 0.8209 | 0.6946 | 0.5904 | 0.5924 | 0.8733 |

Both scopes share identical eligible outputs. The full benchmark adds
one failed SELFIES conversion and 26 overlength targets as empty predictions.
Errors contribute zero to exact and fingerprint scores. Character corpus
BLEU uses no smoothing; Levenshtein includes the empty predictions.
Uniqueness is distinct valid outputs / valid outputs. Novelty is the
fraction of distinct valid outputs outside canonical ChEBI train_no_leak,
not outside the entire unlabeled pretraining corpus. FCD uses valid
predictions and all references within each scope. Missing or unencodable
outputs contribute zero cosine. M1 instead reports valid-only similarities.

## M4-A · More candidates versus better selection

M3 Heun, 40 steps, CFG 3.0. The original 1+7 validation draws
(seeds 42000–42007) are unchanged; append 42008–42015 for the larger
bank. The raw M3 validation oracle reproduced 51 available exact matches
and .4640 mean best Morgan. Use the first 512 eligible validation rows
for every comparison. N=16 is **validation only**.

| N | Oracle exact | Oracle Morgan | Oracle MACCS | Selected exact | Morgan | MACCS | FCD |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13 (2.54%) | 0.3219 | 0.6380 | 13 (2.54%) | 0.3219 | 0.6380 | 5.6516 |
| 8 | 51 (9.96%) | 0.4640 | 0.7814 | 20 (3.91%) | 0.3910 | 0.7050 | 4.5730 |
| 16 | 65 (12.70%) | 0.4957 | 0.8075 | 20 (3.91%) | 0.3994 | 0.7156 | 4.2671 |

Oracle columns are independent maxima over each prompt's candidates.
They may refer to different molecules. There is no single oracle corpus
for FCD. Oracle scores never enter the deployable ranker. From N=8 to
16 the ranker recovers 20/51 versus 20/65 available matches. Morgan rises
by .0084 and MACCS by .0106. More candidates improve average similarity
but leave a larger selection gap.

Re-encode canonical SELFIES through the frozen M1 encoder, standardize
the mean, project with M2 and take cosine to the frozen text embedding.
MBR averages Morgan Tanimoto to the other draws, retaining duplicate
mass and counting invalid comparisons as zero. Use α × cosine +
(1−α) × MBR. Exclude candidates that cannot be encoded without truncation
or unknown tokens when a scorable candidate exists (720/26,184 unscorable
test draws). The N=8 sweep maximized strict Morgan + exact, then exact.

| α | Exact | Morgan | MACCS |
|:---|---:|---:|---:|
| 0.0 | 14 (2.73%) | 0.3729 | 0.6791 |
| 0.25 | 15 (2.93%) | 0.3810 | 0.7014 |
| 0.5 | 19 (3.71%) | 0.3875 | 0.7052 |
| 0.75 | 20 (3.91%) | 0.3910 | 0.7050 |
| 1.0 | 15 (2.93%) | 0.3754 | 0.6974 |

Lock **α = .75**, test seeds 73000–73007. The lost M3 trace was
rebuilt on Colab from the same draws. Checks included exact counts
45/113/100, validity, BLEU-4 and three fingerprint means for all M3
columns. These agree with the archived report; they cannot certify
byte identity to a lost trace.

## M4-B · Chemical memory, beam width and reranking

Canonical SELFIES decoder initialized from Phase A. The model concatenates
32 chemical slots derived from the frozen MLP prediction with up to 224
projected text tokens. The hybrid fine-tunes its own SciBERT layers 4–11;
M2 stays frozen for prediction and ranking. No target posterior is fed
to the hybrid. During training, 15% prior dropout replaces the slots with
a learned null memory. The inference ablation uses that same null memory.

First 512 eligible validation prompts, identical EMA and prompt order.
The Flow-prior row changes only the predicted prior at inference.

| Validation setting | Exact | Morgan | MACCS | FCD | Valid | Cos |
|:---|---:|---:|---:|---:|---:|---:|
| Greedy + MLP | 78 (15.23%) | 0.5519 | 0.7895 | 2.3962 | 100.00% | 0.8324 |
| Greedy, prior dropped | 63 (12.30%) | 0.5298 | 0.7840 | 2.6211 | 100.00% | 0.8120 |
| Greedy + Flow | 44 (8.59%) | 0.4447 | 0.7373 | 3.0960 | 99.61% | 0.8062 |
| Beam 5 raw | 81 (15.82%) | 0.5864 | 0.8157 | 2.1061 | 100.00% | 0.8536 |
| Beam 8 raw | 81 (15.82%) | 0.5894 | 0.8160 | 2.0918 | 100.00% | 0.8535 |
| Beam 8 weighted | 86 (16.80%) | 0.6080 | 0.8336 | 2.0076 | 100.00% | 0.8799 |
| Beam 8 oracle | 186 (36.33%) | 0.7117 | 0.8924 | — | — | — |

With MLP minus dropped: **+15 exact matches**,
+0.0221 Morgan and +0.0055 MACCS.
This measures reliance on predicted chemistry at inference, not a
separate text-only training run or proof that 32 is the optimal slot count.

Incremental self/cross-attention KV cache, length penalty 0.6. EOS counts
toward length; BOS and padding do not. Reorder self keys and values by
beam parent; cross memory is shared in content within each prompt.
Score the same eight canonical outputs with

`0.25 × logp / length^0.6 + 1 × cosine + 0.5 × MBR`.

These are **raw**, not z-scored, log probabilities. Fix the cosine weight
at 1 and sweep LM weights .025/.1/.25/.5/1/2 against MBR weights
.1/.25/.5/1/2. The validation objective and fallback are the same as M4-A.
Raw beam takes the first output even if invalid. Of 4,096 validation
beams, 29 lacked a usable re-encoding. Raw and weighted
selection picked 81 and 86 of 186 reachable
matches. The three-signal arm is a prespecified contrast, not a promise
of improvement over the unweighted control.

### Training curve and selection

Tesla T4, FP16 AMP, loss scaling, gradient norm clip 1, length buckets,
64 × 2 accumulation, 204 updates per complete epoch before skips.
SciBERT activation recomputation was disabled for the hybrid. Epoch 1 took
142.1 s for 26,015 examples (183.1/s)
versus the previous 161 s observation; this was not a controlled hardware
benchmark. Mean training epoch 140.3 s.
Total 61.1 min including validation and saves, excluding
bank replay and final evaluation. Peak allocated memory
9,793 MiB, 0 AMP skips, 5,100 successful updates. Best EMA:
**epoch 25** by quick greedy exact, breaking ties with Morgan.

| Epoch | Loss | Exact /256 | Morgan | MACCS | Valid | Decoder LR | Peak MiB | Skips |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.7637 | 6 | 0.3910 | 0.6982 | 100.00% | 0.000283 | 9723 | 0 |
| 10 | 0.6744 | 14 | 0.4352 | 0.7291 | 100.00% | 0.000213 | 9442 | 0 |
| 15 | 0.6162 | 17 | 0.4683 | 0.7555 | 100.00% | 0.000119 | 9750 | 0 |
| 20 | 0.5834 | 31 | 0.5245 | 0.7812 | 100.00% | 4.05e-05 | 9583 | 0 |
| 25 | 0.5704 | 35 | 0.5439 | 0.7870 | 100.00% | 1e-05 | 9454 | 0 |

## The continuous latent precision cliff

The [LDMol audit](LDMOL_AUDIT.md) describes diffusion over 127 × 64
continuous coordinates and a task-fine-tuned caption-to-SMILES text
tower. That prior supervision is a confound, not evidence that any
particular test label leaked. Our 32 × 24 VAE uses a separate SciBERT tower without that task-specific
initialization. We enforce split disjointness by InChIKey.
This does not exclude all scientific pretraining exposure.

To isolate decoder sensitivity, take the first 256 eligible validation
posterior means in standardized coordinates and add a common unit-RMS
Gaussian noise tensor (seed 1234), scaled as below. This tests **our frozen
VAE**, not the LDMol checkpoint.

| Noise RMS | Exact /256 | Rate |
|:---|---:|---:|
| 0.0 | 237 | 92.58% |
| 0.005 | 237 | 92.58% |
| 0.05 | 237 | 92.58% |
| 0.2 | 233 | 91.02% |
| 0.4 | 196 | 76.56% |
| 0.66 | 101 | 39.45% |

Against the same posterior means, predicted latent RMSE was
0.6775 (MLP) and 0.8344 (one Flow draw). These errors
are structured, not necessarily equivalent to Gaussian noise. A projector
can preserve semantic cosine while discarding token-level distinctions.
A small change in a logit margin can flip a branch, ring closure or
stereochemical token; subsequent tokens condition on the changed prefix.
This explains how near-perfect validity can coexist with low exact match.
It is a plausible failure mode for continuous-latent pipelines, not a
measured causal diagnosis of LDMol. Re-encoding asks what graph survived
decoding. Direct text attention also allows later steps to recover
details not carried by the prior.

## Eight hand-written probes

[M3 prompts and reference checks](M3_RESULTS.md#eight-hand-written-probes)
were reused verbatim and checked against the archived JSON. M3 is raw
Flow N=8, not M4-A. M4-B re-tokenized these prompts with live SciBERT,
predicted the frozen MLP prior and applied the locked weighted Beam=8.
These are examples, not verified unseen structures.

| Prompt target | M3 Flow | M4-B hybrid | Hybrid cosine |
|:---|---:|---:|---:|
| Fluorobenzene | `FCc1ccccc1F` | `Cc1ccccc1F` | 0.8598 |
| 3-Fluoropyridine | `FC=CC1=CCN=CN1` | `Fc1cccnc1` | 0.9138 |
| Aspirin | `CC(=O)OC=CC=CCC(=O)O` | `CC(=O)Oc1ccccc1C(=O)O` | 0.9072 |
| L-serine | `C[CH]N[C@H](CO)CC(=O)O` | `N[C@@H](C(=O)O)[C@@H](O)CO` | 0.8527 |
| β-Lactam | `O=C1NCCON1` | `NC(=O)C1CNCCN1` | 0.8787 |
| Methyl β-D-glucoside | `CO[CH]O[C@H](CO)[C@@H]1O[C@H](CO)[C@H](O)[C@H]1O` | `CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O` | 0.9266 |
| Caffeine | `CC(CN)C(=O)C1(C)CNC(=O)N1` | `CC(C)c1cn(C)c(=O)c(N)nc1=O` | 0.8823 |
| Palmitic acid | `CCCCCCCCCCCCCCCCCCCC=O` | `CCCCCCCCCCCCCCCCC(=O)O` | 0.8873 |

All 16 SMILES parse. By structural inspection, M3 satisfies none of the
eight full descriptions. The hybrid recovers 3-fluoropyridine, aspirin
and methyl β-D-glucoside. The latter's RDKit InChIKey
`HOVAGTYPODGVJG-XUUWZHRGSA-N` agrees with
[PubChem CID 445238](https://pubchem.ncbi.nlm.nih.gov/compound/Methyl-beta-D-glucopyranoside).
Its remaining errors include an extra methyl on fluorobenzene, an extra
carbon on serine, an exocyclic amide instead of a four-membered lactam,
no fused xanthine core, and a C17 rather than C16 acid. The last example
is a concrete failure of high cosine to count atoms.

## Recovery and verification

[Recovery commands](../README.md#m4-re-encoded-consensus-and-dual-memory-decoding).
Native torch 2.14.1+cu130, transformers 5.24.1, NumPy 2.4.6,
RDKit 2026.9.3, SELFIES 2.2.0, diffusers 0.43.0, timm 1.0.32,
fcd_torch 1.0.7. M1–M3 were restored, not retrained. M0 report SHA-256
`6d71351b684a6fd6539a00a8b5bd9dc7e57b0fa78d3702d95e22acb6c7efc896`.
All 256 regenerated shards passed the exporter checks; cache manifest
`6331fac3c0d666770837067c4ed8618961414a5e7cba01c2d6f2d698f55686e0`
matched the M3 lock. As in M2 the manifest summarizes the shards;
it is not a hash of every tensor byte.

Windows and Colab each passed 36 tests, including cached decoding versus
teacher-forced scores, reranking, resume and metadata recovery. The
evaluation log contained CUDA allocation retry warnings, but the process
exited 0 and populated all three paired test rows and all eight probes.
The dashboard rendered all seven stage cards against the live API. M4
shows the eligible weighted test score and a separate 25-epoch history.

Compact local backup only, under `E:\t2s_artifacts\m4`. The best checkpoint
has the EMA weights in `model`, not optimizer/resume state.

| File | SHA-256 |
|:---|---:|
| hybrid_best.pt | `9dbd324d0e06e3040af6dca97eafc9365636edd41d86c0e4ddbe4b06d4117cfb` |
| metrics.json | `615550b3fb4330588fc6e546e8a142edd0db2ce3e9de343e90f18954ec827718` |
| m4a_rerank_metrics.json | `191914792b2a600db6e104c6127ddcc5ac1fb65630568782e11c6545db87144f` |
