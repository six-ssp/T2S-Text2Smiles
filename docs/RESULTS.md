# Text-guided molecule generation · ChEBI-20 and PCDes

The prespecified M5-2 rule recovered **809/3,273 (24.72%)** ChEBI-20
references, up from 526/3,273 with M4-B and the same v2 scorer. Greedy
decoding alone recovered 725. Reranking the first eight of ten beams
recovered **811**, two more than using all ten. The wider rule had the
lower FCD (0.4836 vs 0.4860); the test results did not change which rule
we transferred to PCDes.

On **583 external PCDes prompts**, exact recovery rose from 3 (M4-B)
to 10 (M5-2). The same counts held on the 570 structures also absent
from the Stage-1 unlabeled corpus. These low absolute rates contrast
with the ChEBI result. The eight hand-written prompts also show a
regression: three exact matches fell to two.

M4, M5-1 and M5-2 reuse the M3 ChEBI test set for paired comparisons.
It is **not an unseen holdout**. Selection used validation only.
[Training and selection](#m5-2--hybrid-v2) · [External benchmark](#pcdes--external-zero-shot-transfer)
· [Probe comparison](#m5-2-probe-comparison). Results are from one run;
no claim of statistical significance is made.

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
| M5-1 aligner v2 | Retrieval · test 3,273 | 63.95% T→M R@1 | 64.93% M→T R@1 | Paired-row retrieval |
| M5-1 MLP v2 | Generation · val 3,274 | 64 (1.95%) | 0.3134 Morgan | 2.6349 FCD |
| M5-1 M4-B beam 8 · v2 reranker | Generation · test 3,273 | 526 (16.07%) | 0.5994 Morgan | 0.5712 FCD |
| M5-2 Hybrid v2 · greedy | Generation · test 3,273 | 725 (22.15%) | 0.6039 Morgan | 0.7229 FCD |
| M5-2 Hybrid v2 · top-8 weighted | Generation · test 3,273 | 811 (24.78%) | 0.6592 Morgan | 0.4860 FCD |
| M5-2 Hybrid v2 · Beam=10 weighted | Generation · test 3,273 | 809 (24.72%) | 0.6591 Morgan | 0.4836 FCD |
| M4-B · Beam=8 weighted | PCDes · 583 | 3 (0.51%) | 0.2392 Morgan | 5.3033 FCD |
| M5-2 Hybrid v2 · Beam=10 weighted | PCDes · 583 | 10 (1.72%) | 0.2709 Morgan | 5.1697 FCD |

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
Cos uses the frozen v2 aligner for the M4-B v2 and M5-2 rows only; cosine
magnitudes across different aligners are not directly comparable. The
M5-2 Beam=8 rows use a prefix of the Beam=10 bank. The earlier M4-B
rows use a standalone width-eight search.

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
| M4-B · Beam=8 + v2 | 526 (16.07%) | 100.00% | 95.05% | 61.72% | 0.8665 | 0.8043 | 19.6969 | 0.8318 | 0.7051 | 0.5994 | 0.5712 | 0.8160 |
| M5-2 · Greedy | 725 (22.15%) | 99.91% | 97.65% | 73.35% | 0.8489 | 0.7895 | 19.2780 | 0.8302 | 0.7046 | 0.6039 | 0.7229 | 0.7905 |
| M5-2 · Beam=8 raw | 765 (23.37%) | 100.00% | 96.61% | 67.52% | 0.8712 | 0.8195 | 17.0422 | 0.8543 | 0.7394 | 0.6453 | 0.5242 | 0.8011 |
| M5-2 · Beam=8 weighted | 811 (24.78%) | 100.00% | 96.98% | 69.53% | 0.8879 | 0.8366 | 16.2521 | 0.8667 | 0.7524 | 0.6592 | 0.4860 | 0.8284 |
| M5-2 · Beam=10 raw | 765 (23.37%) | 100.00% | 96.61% | 67.52% | 0.8712 | 0.8195 | 17.0422 | 0.8543 | 0.7394 | 0.6453 | 0.5242 | 0.8011 |
| M5-2 · Beam=10 weighted | 809 (24.72%) | 100.00% | 97.01% | 69.39% | 0.8893 | 0.8378 | 16.2655 | 0.8664 | 0.7530 | 0.6591 | 0.4836 | 0.8292 |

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
| M4-B · Beam=8 + v2 | 526 (15.94%) | 99.18% | 95.05% | 61.72% | 0.8067 | 0.7487 | 24.3936 | 0.8250 | 0.6994 | 0.5945 | 0.5893 | 0.8093 |
| M5-2 · Greedy | 725 (21.97%) | 99.09% | 97.65% | 73.35% | 0.7887 | 0.7335 | 23.9782 | 0.8234 | 0.6988 | 0.5989 | 0.7345 | 0.7840 |
| M5-2 · Beam=8 raw | 765 (23.18%) | 99.18% | 96.61% | 67.52% | 0.8100 | 0.7619 | 21.7606 | 0.8473 | 0.7334 | 0.6400 | 0.5444 | 0.7945 |
| M5-2 · Beam=8 weighted | 811 (24.58%) | 99.18% | 96.98% | 69.53% | 0.8266 | 0.7789 | 20.9770 | 0.8597 | 0.7463 | 0.6538 | 0.5011 | 0.8217 |
| M5-2 · Beam=10 raw | 765 (23.18%) | 99.18% | 96.61% | 67.52% | 0.8100 | 0.7619 | 21.7606 | 0.8473 | 0.7334 | 0.6400 | 0.5444 | 0.7945 |
| M5-2 · Beam=10 weighted | 809 (24.52%) | 99.18% | 97.01% | 69.39% | 0.8280 | 0.7801 | 20.9903 | 0.8593 | 0.7468 | 0.6537 | 0.4983 | 0.8224 |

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

## M5-1 · Hard-negative alignment and paired reranking

**Data audit.** Joining 250,950 pinned PubChemSTM CIDs to 431 pages of
PubChem Record Descriptions yielded 194,576 usable text–structure pairs.
This reconstructs the corpus from the retrieved description snapshot, not
the original text release. We excluded 12,908 ChEBI InChIKey matches
(10,316 train, 1,277 validation, 1,315 test), another 20,921 CID matches,
38,609 duplicate keys, 1,471 overlength rows, 394 out-of-vocabulary rows
and 27 invalid, failed-conversion or missing-key rows. Of 120,246 eligible
pairs, the length-stratified selection retained **120,000**.

The saved manifest reports **0 / 0 / 0** shared InChIKeys and **0 / 0 / 0**
shared CIDs against `train_no_leak.jsonl`, `val.jsonl` and `test_rdkit.jsonl`,
including held-out rows outside the length limit. The 25,558 distinct
edited negatives also share zero keys with these splits. These checks
do not rule out exposure during unlabeled or language-model pretraining.

**Training and selection.** Five broad epochs mixed the additional pairs
with twice-sampled eligible ChEBI training rows. Starting from epoch 5,
20 ChEBI-only epochs added two negatives per prompt: a different-key
training neighbor and a single-edit variant. Epoch 25 won on the mean of
the two full validation R@1 scores plus the mean of validation Beam=8
exact and Morgan at the original weights. Several training choices
changed together, so the comparison does not isolate the loss alone.

### Stage 2 retrieval

Each cell gives R@1 / 5 / 10 (%). Full retrieval ranks paired rows in
the entire eligible split. The 64-way protocol uses 51 disjoint groups
(3,264 queries per split, seed 42), discarding the short final group.

| Pool | Aligner | Text → molecule | Molecule → text |
|:---|:---|---:|---:|
| Val · 3,274 | M2 v1 | 64.26 / 89.68 / 93.46 | 63.23 / 89.52 / 93.83 |
| Val · 3,274 | M5-1 v2 | 64.69 / 91.48 / 94.72 | 65.27 / 90.90 / 94.69 |
| Test · 3,273 | M2 v1 | 63.49 / 89.43 / 93.55 | 63.21 / 90.31 / 94.07 |
| Test · 3,273 | M5-1 v2 | 63.95 / 90.99 / 95.36 | 64.93 / 91.38 / 95.20 |
| Val · 64-way | M2 v1 | 95.53 / 99.33 / 99.79 | 95.28 / 99.42 / 99.75 |
| Val · 64-way | M5-1 v2 | 96.51 / 99.33 / 99.69 | 95.96 / 99.26 / 99.66 |
| Test · 64-way | M2 v1 | 95.31 / 99.33 / 99.82 | 95.68 / 99.45 / 99.85 |
| Test · 64-way | M5-1 v2 | 96.26 / 99.45 / 99.72 | 96.02 / 99.57 / 99.82 |

All six full-pool recalls improved on each split. The smaller pools were
near saturation; R@10 fell slightly in both directions on both splits.

### M4-B Beam=8 · direct swap versus validation retuning

The decoder, MLP **v1** prior, eight candidates, log probabilities and MBR
scores stayed fixed. Only the alignment cosine changed. The 30-point grid
on the first 512 validation prompts selected the original **(0.25, 1, 0.5)**
for length-normalized log probability, cosine and MBR. The two v2 rows per
split therefore represent the same rule, not independent replicates.

| Split | Scorer | Exact | Morgan | MACCS | RDK | FCD ↓ | Valid | Unique | Novel |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Val 512 | v1 · fixed | 86 (16.80%) | 0.6080 | 0.8336 | 0.7021 | 2.0076 | 100% | 99.02% | 59.57% |
| Val 512 | v2 · fixed | 89 (17.38%) | 0.6113 | 0.8359 | 0.7083 | 1.9814 | 100% | 99.02% | 60.55% |
| Val 512 | v2 · retuned | 89 (17.38%) | 0.6113 | 0.8359 | 0.7083 | 1.9814 | 100% | 99.02% | 60.55% |
| Test 3,273 | v1 · fixed | 504 (15.40%) | 0.5953 | 0.8276 | 0.7003 | 0.5737 | 100% | 94.56% | 61.16% |
| Test 3,273 | v2 · fixed | 526 (16.07%) | 0.5994 | 0.8318 | 0.7051 | 0.5712 | 100% | 95.05% | 61.72% |
| Test 3,273 | v2 · retuned | 526 (16.07%) | 0.5994 | 0.8318 | 0.7051 | 0.5712 | 100% | 95.05% | 61.72% |

The net gain was 3 validation and **22 test matches (+0.67 percentage
points)**. Among 1,117 test prompts with the reference and a scorable
different-key alternative, the reference beat all such alternatives by
cosine alone 26.32% → 28.11% of the time. The corresponding validation
rates were 23.66% → 30.11% (186 prompts). These are diagnostics, not
selection inputs. M5-1 did not evaluate `test_rdkit` for v2. M5-2
replayed that sealed bank, verified the 3,273 scores against the archive
and added the 3,300 denominator without modifying the M5-1 report.

### Stage 3A · pooled MLP validation

Both versions used the same frozen ChemVAE, standardized targets, MLP
configuration and 60-epoch schedule. Selection maximized Morgan on 512
validation prompts minus full validation MSE, breaking ties by Morgan.
MLP v2 deferred candidate decoding until optimization ended. The table
uses **all 3,274** `val_len256` rows, not the selection subset.

| MLP | Epoch | MSE ↓ | Exact | Morgan | MACCS | RDK | FCD ↓ | Valid | Unique | Novel |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | 60 | 0.4392 | 36 (1.10%) | 0.3091 | 0.6395 | 0.4367 | 2.6310 | 100% | 95.72% | 89.85% |
| v2 | 50 | 0.4196 | 64 (1.95%) | 0.3134 | 0.6456 | 0.4426 | 2.6349 | 99.97% | 95.29% | 91.38% |

MLP v2 recovered 28 more references, but FCD rose slightly. This is
validation only; neither the hybrid nor Rectified Flow was retrained on v2.

**Replay integrity.** The chemistry-only replay now uses the same
`train_align.features()` generator as export, with cached text vectors.
On the measured T4 runtime the first projection batch used FP16 autocast;
after the first yield it ran in FP32. Keeping autocast on for every batch
had changed validation text→molecule R@1 from 2,118 to 2,117 hits. With the
shared path, all archived recall and count checks pass exactly. Only mean
cosines allow 1e−6 absolute reduction noise.

Windows and Colab each passed **55 tests**. The mixed-precision regression
also compared exported and replayed vectors on the T4. The final evaluation
reused the completed training runs and stored beams. The following are the
only files in `E:\t2s_artifacts\m5_align`; both checkpoint hashes match the
report, and the report hash matches the Colab evaluation log.

| Compact artifact | SHA-256 |
|:---|:---|
| `best.pt` | `d0ff70e9f7ec740453ad27cfbbde3481b028fcee5a0ef7bd09a3d45adcd7fe32` |
| `mlp_v2_best.pt` | `06c9d3f851766e25979131daf17634440992842e3ac58c73e533502e7495c66d` |
| `metrics.json` | `f164aa9b4293f0d1fa8d63c92d347cb81de377f5f4d79d9beeb8ede9ab20277e` |

## M5-2 · Hybrid v2

### Training and selection

The [training overlay](../configs/m5_hybrid.yaml) uses the M1 Phase A
decoder, the v2 SciBERT initialization and a frozen MLP v2. All 12 layers
of the decoder's SciBERT copy were trainable, not its pooler. The frozen
v2 text embeddings fed the MLP; its 32 × 24 predictions stayed in FP16
on the CPU between batches. No reference posterior was an input to the
hybrid. Training used canonical SELFIES, length buckets, 15% chemical
memory dropout, 0.03 label smoothing, AdamW (weight decay 0.01), 64 × 2
accumulation, FP16 AMP with loss scaling, gradient clipping at 1 and
an EMA decay of 0.999.

| Phase | Epochs | Pairs/epoch | Best epoch | Best exact / 256 | Best Morgan | Elapsed (min) | Peak MiB | AMP skips |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| broad | 3 | 146,015 | 3 | 19 | 0.4576 | 32.4 | 10916 | 0 |
| deep | 41 | 26,015 | 35 | 57 | 0.6132 | 109.6 | 10857 | 0 |

Broad training combined 120,000 PubChemSTM pairs and one copy of 26,015
eligible ChEBI training rows per epoch. Epoch 1 took 608.8 s, below the
1,500 s threshold for cutting a broad epoch. The deep phase took the best
broad EMA and reset the optimizer, scaler, EMA and schedule. Both schedules
used 5% warmup and cosine decay. Text / decoder learning rates were
3.5e−5 → 1e−5 / 3e−4 → 5e−5 in broad training and
2.5e−5 → 1e−6 / 2e−4 → 5e−6 in deep training.

The 6,600 s deep-phase budget reduced the 45-epoch target to **41**
(floor 35). Validation used the first 256 eligible rows, maximizing
greedy exact, then Morgan. Epoch 35 beat epochs 40 and 41 despite
higher training loss. The T4 completed 11,787 updates in **8,554.2 s**
(142.6 min) including setup, validation and saves. Phase clocks run through
the last validation, excluding the final resume write. Peak allocated
training memory stayed below 12,288 MiB, so SciBERT gradient checkpointing
remained off. The following times are training seconds only.

| Phase | Epoch | Train loss | Exact / 256 | Morgan | MACCS | Valid | Time (s) | Peak MiB |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| broad | 1 | 0.9936 | 6 | 0.3845 | 0.7017 | 100.00% | 608.8 | 10850 |
| broad | 2 | 0.8544 | 16 | 0.4449 | 0.7437 | 100.00% | 643.9 | 10873 |
| broad | 3 | 0.7912 | 19 | 0.4576 | 0.7590 | 100.00% | 646.8 | 10916 |
| deep | 1 | 0.5883 | 21 | 0.4616 | 0.7606 | 100.00% | 151.5 | 10644 |
| deep | 5 | 0.5220 | 24 | 0.4733 | 0.7667 | 100.00% | 153.1 | 10851 |
| deep | 10 | 0.4553 | 34 | 0.5178 | 0.7834 | 100.00% | 153.2 | 10343 |
| deep | 15 | 0.4145 | 38 | 0.5501 | 0.8029 | 100.00% | 152.7 | 10848 |
| deep | 20 | 0.3879 | 46 | 0.5897 | 0.8136 | 100.00% | 153.6 | 10650 |
| deep | 25 | 0.3691 | 50 | 0.6029 | 0.8276 | 100.00% | 153.2 | 10343 |
| deep | 30 | 0.3578 | 55 | 0.6085 | 0.8250 | 100.00% | 154.1 | 10649 |
| deep | 35 | 0.3516 | 57 | 0.6132 | 0.8264 | 100.00% | 153.8 | 10650 |
| deep | 40 | 0.3493 | 55 | 0.6131 | 0.8253 | 100.00% | 154.6 | 10851 |
| deep | 41 | 0.3484 | 55 | 0.6082 | 0.8215 | 100.00% | 154.6 | 10857 |

### Validation · prior ablation, oracle and weight lock

We held the epoch-35 EMA and the first 512 eligible validation prompts
fixed. Dropping the prior substitutes the learned null memory rather than
retraining a text-only model. Keeping the MLP prior added **5 exact
matches**, 0.0132 Morgan and 0.0114 MACCS.

| Validation rule | Exact / 512 | Morgan | MACCS | FCD ↓ |
|:--|--:|--:|--:|--:|
| Greedy + MLP v2 | 122 (23.83%) | 0.6248 | 0.8349 | 2.0562 |
| Greedy · prior dropped | 117 (22.85%) | 0.6116 | 0.8235 | 2.2069 |
| Beam=8 raw | 126 (24.61%) | 0.6549 | 0.8537 | 1.8414 |
| Beam=8 weighted | 134 (26.17%) | 0.6719 | 0.8660 | 1.6382 |
| Beam=10 raw | 126 (24.61%) | 0.6549 | 0.8537 | 1.8414 |
| Beam=10 weighted | 135 (26.37%) | 0.6722 | 0.8655 | 1.6499 |
| Oracle@8 | 245 (47.85%) | 0.7615 | 0.9157 | — |
| Oracle@10 | 246 (48.05%) | 0.7651 | 0.9192 | — |

One incremental KV-cache search per prompt returned ten candidates
sorted by log probability divided by generated length to the power 0.6.
The eight-candidate comparison takes its first eight, not a second
width-eight search. It has the same raw top prediction but recomputes
Morgan consensus within the prefix. The oracle columns are independent
per-prompt maxima, not selections available to a model.

Each candidate rule searched the same M4-B 30-point grid on validation
only, maximizing exact rate plus Morgan, then exact. The aligner was
the unchanged hard-negative Stage-2 v2 model. Both optima agreed.

| Rule | LM | Cosine | MBR | Unscorable |
|:--|--:|--:|--:|--:|
| beam8 | 0.25 | 1 | 0.1 | 44 / 4096 |
| beam10 | 0.25 | 1 | 0.1 | 62 / 5120 |

The evaluator recorded `weights.json` SHA-256
`755fc576ba4522a84669abda14a869e61b3a9731765241d054e941399f6a9e33`
before opening the ChEBI test prompts. The two [paired test tables](#paired-generation-results)
include both widths. On 3,273 rows, the ten-candidate reranker improved
on raw decoding by 44 exact matches (765 → 809). Compared with the
M4-B v2 rerank, it added 283 matches (+8.65 percentage points) and
0.0596 Morgan. The decoder, prior, training exposure and candidate
pool all changed; this difference cannot be attributed to width alone.
CUDA reported allocation retries during evaluation. The complete job
exited 0 and returned finite FCD values for all generation arms.

### M5-2 probe comparison

The [eight original descriptions](M3_RESULTS.md#eight-hand-written-probes)
were checked against the M4 archive, in order. M3 Flow ×8 matched 0/8,
M4-B weighted Beam=8 matched 3/8 and M5-2 weighted Beam=10 matched **2/8**.
The last four columns refer to M5-2. Exact means identical canonical
isomeric SMILES. Stereo requires the full correct structure for a chiral
target; “No” need not mean a pure inversion. Cosine uses the frozen
v2 scorer, not the adapted hybrid text tower.

| Target | M3 · Flow ×8 | M4-B · v1 | M5-2 · v2 | Exact | Stereo | Morgan | Cosine |
|:--|:--|:--|:--|--:|--:|--:|--:|
| Fluorobenzene | `FCc1ccccc1F` | `Cc1ccccc1F` | `Fc1ccccc1F` | No | — | 0.5000 | 0.8214 |
| 3-Fluoropyridine | `FC=CC1=CCN=CN1` | `Fc1cccnc1` | `Fc1cccnc1` | Yes | — | 1.0000 | 0.8522 |
| Aspirin | `CC(=O)OC=CC=CCC(=O)O` | `CC(=O)Oc1ccccc1C(=O)O` | `CC(=O)Oc1ccccc1C(=O)O` | Yes | — | 1.0000 | 0.8254 |
| L-serine | `C[CH]N[C@H](CO)CC(=O)O` | `N[C@@H](C(=O)O)[C@@H](O)CO` | `C[C@@H](CO)NCC(=O)O` | No | No | 0.2963 | 0.8135 |
| β-Lactam | `O=C1NCCON1` | `NC(=O)C1CNCCN1` | `N[C@@H]1CCCN1C=O` | No | — | 0.0690 | 0.8134 |
| Methyl β-D-glucoside | `CO[CH]O[C@H](CO)[C@@H]1O[C@H](CO)[C@H](O)[C@H]1O` | `CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O` | `COC[C@H]1O[C@@H](O)[C@H](O)[C@@H](OC)[C@@H]1O` | No | No | 0.3714 | 0.8510 |
| Caffeine | `CC(CN)C(=O)C1(C)CNC(=O)N1` | `CC(C)c1cn(C)c(=O)c(N)nc1=O` | `Cn1c(=O)c2c([nH]c(=O)n2C)n(C)c1=O` | No | — | 0.3714 | 0.7728 |
| Palmitic acid | `CCCCCCCCCCCCCCCCCCCC=O` | `CCCCCCCCCCCCCCCCC(=O)O` | `CCCCCCCCCCCCCCCCCC(=O)O` | No | — | 1.0000 | 0.7942 |

The glucoside was correct in M4-B but not M5-2. Neither chiral target
had the correct connectivity in M5-2. The palmitic acid output contains
18 carbons rather than 16 despite Morgan similarity of 1.0000. A
fingerprint match is not an exact structure check.

## PCDes · External zero-shot transfer

The [KV-PLM split script](https://raw.githubusercontent.com/thunlp/KV-PLM/83f6292f559fef4a17e179c9611c8e84a9d31905/Ret/sci_preprocess.py)
defines test indices **[12000, 15000)**, zero-based. We paired the two
files line by line and used the whole released description, not a sampled
sentence, subject to the same 224-token SciBERT limit as ChEBI. The following are SHA-256 digests of the raw bytes on Colab.

| Pinned GitHub source | SHA-256 |
|:--|:--|
| [align_smiles.txt](https://raw.githubusercontent.com/thunlp/KV-PLM/83f6292f559fef4a17e179c9611c8e84a9d31905/Ret/align_smiles.txt) | `d3005854be3543e6f5ffa6c746edb8c3d70ee9c5b808f20eafd663430fb92c96` |
| [align_des_filt3.txt](https://raw.githubusercontent.com/thunlp/KV-PLM/83f6292f559fef4a17e179c9611c8e84a9d31905/Ret/align_des_filt3.txt) | `657ec6a31c06222e426c8d601160a97d27636189f72fa4c10d78b15ee6bdbdca` |

Of 3,000 source rows, 2,364 matched an excluded InChIKey: 1,442 ChEBI
train, 176 validation, 168 test and 578 PubChemSTM. We also dropped
1 invalid structure, 2 missing keys, 19 length overflows, 29 OOV rows
and 2 duplicate keys. All **583** eligible prompts were retained in
source order without sampling. There were 17 repeated description strings
beyond their first occurrences. Paired-row retrieval treats only the
corresponding row as correct, even for repeated text.

| Selected rows | ChEBI train | ChEBI val | ChEBI test | PubChemSTM | Stage-1 unlabeled |
|:--|--:|--:|--:|--:|--:|
| Paired-disjoint · 583 | 0 | 0 | 0 | 0 | 13 |
| All-disjoint · 570 | 0 | 0 | 0 | 0 | 0 |

The original M1 unlabeled JSONL was absent on the restored SSD.
An isolated replay regenerated the 110,000 rows and matched the archived
SHA-256 `296d46b05add8909b9d6a2cbe57dfba45e8ec8f36284201cbda365af7bf120b7`.
The selected-index manifest SHA-256 is
`904054758b63e5bdc791c6759fb1a4e28049fec40c35168b29cb9b44cb3183be`.
These exclusions cover the specified structure sets. They do not certify
absence from SciBERT pretraining or the synthetic M5-1 edited hard negatives.

### PCDes retrieval

Full-pool paired R@1 / 5 / 10 (%), using the corresponding frozen text
and molecule projections. Both towers rank exactly the same rows within
a pool. The 570-way comparison re-ranks the subset rather than filtering
ranks computed on 583 candidates.

| PCDes subset | Pool | Aligner | Text → molecule | Molecule → text |
|:--|--:|--:|--:|--:|
| Paired-disjoint | 583 | v1 | 16.81 / 37.22 / 49.06 | 19.38 / 39.79 / 51.63 |
| Paired-disjoint | 583 | v2 | 26.42 / 49.91 / 60.72 | 29.85 / 51.63 / 61.58 |
| All-disjoint | 570 | v1 | 16.84 / 37.37 / 49.65 | 19.47 / 40.35 / 51.75 |
| All-disjoint | 570 | v2 | 26.84 / 50.00 / 60.88 | 30.00 / 51.75 / 61.75 |

### PCDes generation

No PCDes examples were used for training, model selection or weight
tuning. M4-B used the archived (0.25, 1, 0.5) Beam=8 v1 rule; M5-2
used the ChEBI-locked (0.25, 1, 0.1) Beam=10 v2 rule. The strict
subset reuses the same predictions. Novelty in both tables is relative
to ChEBI training SMILES, not the broader training union.

**Paired-disjoint · 583 prompts**

| Method | Exact | Valid | Unique | Novel | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Morgan | FCD ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| M4-B · Beam=8 + v1 | 3 (0.51%) | 100.00% | 92.62% | 79.07% | 0.6197 | 0.4865 | 44.8130 | 0.5462 | 0.3911 | 0.2392 | 5.3033 |
| M5-2 · greedy | 9 (1.54%) | 100.00% | 94.34% | 89.82% | 0.5074 | 0.3804 | 41.9554 | 0.5435 | 0.3638 | 0.2338 | 5.7905 |
| M5-2 · Beam=10 raw | 9 (1.54%) | 100.00% | 92.80% | 82.81% | 0.5366 | 0.4176 | 39.5386 | 0.5750 | 0.3984 | 0.2651 | 5.1394 |
| M5-2 · Beam=10 + v2 | 10 (1.72%) | 100.00% | 93.48% | 84.95% | 0.5675 | 0.4394 | 40.0617 | 0.5864 | 0.4106 | 0.2709 | 5.1697 |

**All-disjoint · 570 prompts**

| Method | Exact | Valid | Unique | Novel | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Morgan | FCD ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| M4-B · Beam=8 + v1 | 3 (0.53%) | 100.00% | 92.46% | 78.94% | 0.6214 | 0.4894 | 44.2561 | 0.5443 | 0.3894 | 0.2394 | 5.3599 |
| M5-2 · greedy | 9 (1.58%) | 100.00% | 94.21% | 89.57% | 0.5105 | 0.3821 | 41.5667 | 0.5438 | 0.3641 | 0.2350 | 5.8264 |
| M5-2 · Beam=10 raw | 9 (1.58%) | 100.00% | 92.63% | 82.58% | 0.5370 | 0.4182 | 39.0544 | 0.5736 | 0.3966 | 0.2657 | 5.1818 |
| M5-2 · Beam=10 + v2 | 10 (1.75%) | 100.00% | 93.33% | 84.77% | 0.5681 | 0.4402 | 39.5825 | 0.5855 | 0.4089 | 0.2714 | 5.2194 |

On the 583 prompts, M5-2 weighted decoding improved exact recovery by
seven molecules and Morgan by 0.0317 vs M4-B. Both BLEU scores fell.
Relative to M5-2 raw beams, reranking added one exact match but slightly
worsened FCD and edit distance. The nested subsets are not independent
replicates. These are results for a filtered paragraph-to-structure task,
not for the entire unfiltered PCDes retrieval benchmark.

### M5-2 verification

Windows and Colab each passed **74 tests**. The verified pull under
`E:\t2s_artifacts\m5_hybrid` contains only the EMA inference checkpoint
and these two reports. It excludes datasets, candidate banks, optimizer
states and caches.

| File | SHA-256 |
|:--|:--|
| `hybrid_v2_best.pt` | `dceec5cef9a2d363c2936bf3180bb716265b6358762ddf7ec004204b6c3557ae` |
| `metrics.json` | `1a8a8872a36da876026e9abcf050697ef7ea2e0346f3a72de82453a88991c63b` |
| `pcdes_zeroshot.json` | `1f4ec39059564771f14283bc1eeb4dda1b2c51c2f73ff1c9567add68cf202ee4` |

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

For M4, Windows and Colab each passed 36 tests, including cached decoding versus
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
