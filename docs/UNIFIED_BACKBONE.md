# A single frozen text backbone for alignment, generation and verification

[Overview](../README.md) · [Independent architecture](ARCHITECTURE.md) · [Benchmark definitions](BENCHMARKS.md) · [Recipe](../configs/mainline/unified_backbone.yaml)

## Question and estimands

Can one text encoder serve three different functions without changing the proposal distribution? We compare the independent system with **U-Grid**, which replaces two encoders by low-rank residuals while retaining the selection grid. **U-Gate** changes only the final fusion policy. Both operate on the same ordered set of 16 candidates per prompt. This is parameter sharing, not a reduction to one encoder *pass*. Verification still attends jointly to the text and each candidate.

The independent and unified systems differ in training as well as parameterization. In particular, the new projection heads start from scratch and the adapted text tower is frozen. A paired change in accuracy measures the effect of the system replacement, not the isolated effect of rank. A confidence interval crossing zero does not establish equivalence or non-inferiority; no clinical or scientific tolerance margin was specified.

## Parameter accounting

Each benchmark has its **own** generator and adapter bundle. The text anchor is the native 24-layer BiomedBERT-large module of the selected generator, including its pooler. The implementation does not merge or overwrite any dense matrix. For a linear map with input width p and output width q the trainable update is (α/r) B A Dropout(x), costing r(p+q) scalars. B starts at zero. A call with no adapter skips the residual arithmetic entirely. The anchor stays in evaluation mode.

| Component per benchmark | Trainable in its own fit | Specification |
|:--|--:|:--|
| Frozen text anchor | 0 | 335,141,888 stored parameters; hidden width 1,024 |
| Alignment residuals | 3,145,728 | All 24 layers; query, key, value and attention output; rank 16, α 32, dropout 0.05 |
| Alignment projections and scale | 6,304,769 | Two residual heads, hidden width 1,024, output width 512 |
| Verification residuals per arm | 11,796,480 | Layers 4–23, zero-based; four attention maps plus both feed-forward maps; rank 32, α 64, dropout 0.10 |
| Chemical embedding and readout per arm | 1,298,433 | 1,267 × 1,024 table and a scalar affine map |
| Prompt gate | 32,932 | 1,024 → 32 → 4 with GELU |

| Text subsystem including task heads | Parameters | Saved vs independent |
|:--|--:|--:|
| Independent backbones | 1,011,979,266 | — |
| Shared, fixed grid | 357,687,298 | 64.655% |
| Shared, learned gate | 357,720,230 | 64.651% |

The nominal three-tower count is 1,005,425,664 before heads. For actual storage we subtract the independent verifier's absent pooler (1,049,600) and include all necessary task heads. The SMILES-only control substitutes for the descriptor arm; it is not a second deployed verifier. Storing both controls with the gate costs 370,815,143 parameters. The gated system saves 654,259,036 scalars, or 2.437 GiB of FP32 weights. These are weight bytes, not peak inference memory or a speedup estimate. The common molecular autoencoder and non-text generator weights are excluded from this table and counted separately in the evaluation report.

## Training and separation

The two generator file digests are listed in [the reproduction guide](REPRODUCIBILITY.md). Each compact export records the SHA-256 of the ordered anchor state (tensor names and contiguous values). No cross-benchmark adapter, head, or gate is loaded. Alignment uses the screened ChEBI-20 paired subset or the 9,108 PCDes training pairs, with approximately 15% rotating natural-language replay. The molecular input is the standardized canonical posterior mean of a frozen 64 × 32 latent autoencoder. The pooled text vector adds the pooler output to the masked mean. Both heads return unit vectors.

The first epoch learns projections with symmetric multi-positive contrastive loss. Starting at epoch 2, training-only retrieval mines prompt and structure rivals from replay. Negatives are refreshed at epochs divisible by five. Full-key positives, connectivity exclusions and ambiguous-caption masks are retained. The hard-phase loss averages the symmetric and locally extended objectives, then adds 0.25 times a margin-0.10 hinge. Selection maximizes the mean of the two global R@1 values on the first 512 validation prompts, breaking ties by earlier epoch. Batch size is 128; ChEBI-20 and PCDes run 20 and 15 epochs respectively.

Verification uses the original sealed two-fold lists (16,384 ChEBI-20 or 12,288 PCDes). The holdout applies to supervised refinement, not all upstream pretraining. Both arms use seed 42, the same group and candidate permutations, and three epochs with the final epoch retained. Each step accumulates two batches of eight lists. The loss is eight-way cross-entropy plus 0.20 times mean hinge loss against seven alternatives, margin 0.50. Chemical initialization uses the branch's frozen word embeddings. The matched control omits the descriptor tokens but observes the same 512-position eligibility test. The prompt budget is 224 or 384 positions including delimiters. The [descriptor schema](ARCHITECTURE.md) covers composition, topology, charge and stereochemistry.

AdamW uses 5% warmup, cosine decay to one tenth of peak, weight decay 0.01 and gradient clipping at 1.0. Peak learning rates are 0.0002 for residuals, 0.0005 for projection heads and 0.0003 for verifier additions. Adapter updates use scaled FP16 with nonfinite checks. The original inference precision and batching are retained for proposal audits.

## Ranking and evaluation

U-Grid repeats the [fixed ranking grid](ARCHITECTURE.md), separately for alignment, SMILES-only and descriptor verification. The gate consumes only the L2-normalized **unadapted** pooled prompt. It produces positive coefficients in the order length-normalized log probability, latent cosine, consensus and standardized verifier score. Softplus outputs are divided by the cosine coefficient. A separate availability mask sets the final coefficient to zero on abstention; no candidate or reference enters the network.

Calibration takes the first 1,024 eligible ChEBI-20 validation rows after the first 512, excluding selection and test InChIKeys. The literal consecutive slice is unsuitable: it intersects selection by one identity and test by two. PCDes uses the remaining 971 validation rows. These rows are excluded from new adapter training. The archived PCDes broad corpus nevertheless included 664 of the 971 calibration identities counted by row in its paired subset and 682 in its unlabeled subset. This is **not** a claim of previously unseen validation chemistry. The PCDes test firewall is distinct.

Only lists with a scorable reference enter calibration. We minimize negative log probability of the set of matching beam slots, accounting for duplicate spellings. AdamW runs 120 full-batch updates at 0.003. We penalize squared relative deviations from (0.25, 1, 0.10, 0.15). Temperatures {0.05, 0.15, 0.35} and penalties {0.01, 0.10, 1} compete on the first 512 validation rows by strict hits, then bit Morgan, then fixed enumeration order. Neither this panel nor any test row supplies gate gradients.

Validation diagnostics shuffle prompts, remove the prompt, mask stereochemistry or mask composition. Interpretability groups are lexical proxies: a digit, bracket, parenthesis, equals sign or specified stereochemical cue marks a structured prompt. The complement is not a chemically annotated functional class. Reported means include abstention zeros.

The lock binds model and evaluation lineage, selected rules, calibration weights and the validation report. The historical bank is accepted only after checking its prompt order, source identity, cursor and shard hashes. We compare all contextual states with a separate unmodified encoder and re-decode one original 64-prompt batch per panel, not the full bank. Exact-match contrasts use 10,000 paired resamples of normalized-description clusters with seed 42 and percentile intervals. Two-sided exact McNemar tests condition on discordant rows; p-values are unadjusted and do not correct for cluster dependence. Test benchmarks have been used previously.

## Locked comparison

| Official panel | Independent neuro | U-Grid | U-Gate |
| :-- | --: | --: | --: |
| ChEBI-20 3300 | 1791 (54.27%) | 1770 (53.64%) | 1750 (53.03%) |
| PCDes 3000 | 934 (31.13%) | 956 (31.87%) | 972 (32.40%) |

Grid minus independent (95% paired cluster interval, percentage points): ChEBI-20 −0.636 [−1.424, +0.152], PCDes +0.733 [−0.033, +1.503]. Neither establishes non-inferiority. Gate minus grid: −0.606 [−1.030, −0.182] on ChEBI-20 and +0.533 [−0.067, +1.136] on PCDes. The learned policy did not consistently improve ranking.

The molecular autoencoder and non-text generator account for another 175,837,644 parameters in each system. Counting their full modules (including the autoencoder decoder), the independent deployment contains **1,187,816,910** parameters, U-Grid **533,524,942**, and U-Gate **533,557,874** (−55.08% for the gate). Their FP32 storage is 4,751,267,640, 2,134,099,768 and 2,134,231,496 bytes respectively.

### Strict canonical Exact (%)

I = independent; U = unified. Both verifier arms include alignment. Raw refers to the same canonical beam, not the separately selected pure-generator alternative.

| Panel | Raw 16 | I Align | U Align | I SMILES | U SMILES | I neuro | U-Grid | U-Gate |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| ChEBI-20 3273 | 49.56 | 51.05 | 51.08 | 51.94 | 51.57 | 54.72 | 54.08 | 53.47 |
| ChEBI-20 3300 | 49.15 | 50.64 | 50.67 | 51.52 | 51.15 | 54.27 | 53.64 | 53.03 |
| PCDes 2980 | 30.87 | 31.34 | 31.54 | 31.68 | 31.51 | 31.34 | 32.08 | 32.62 |
| PCDes 2998 | 30.69 | 31.15 | 31.35 | 31.49 | 31.32 | 31.15 | 31.89 | 32.42 |
| PCDes 3000 | 30.67 | 31.13 | 31.33 | 31.47 | 31.30 | 31.13 | 31.87 | 32.40 |
| PCDes 570 | 14.91 | 14.56 | 14.56 | 14.91 | 14.91 | 14.56 | 15.09 | 15.09 |

### Generation quality on official panels

Validity, uniqueness among valid predictions, novelty among unique predictions relative to supervised training, and InChI agreement are percentages. Fingerprint scores are means. PCDes missing references count as misses on the official denominator; FCD uses defined references and valid predictions. FCD is a distribution measure, not paired accuracy.

| Panel | System | Valid | Unique | Novel | InChI | MACCS | RDK | Morgan | FCD ↓ |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| ChEBI-20 3300 | independent | 100.00 | 98.79 | 86.87 | 54.79 | 0.9453 | 0.8954 | 0.8376 | 0.1814 |
| ChEBI-20 3300 | align | 100.00 | 98.42 | 84.70 | 51.12 | 0.9423 | 0.8881 | 0.8280 | 0.1977 |
| ChEBI-20 3300 | smiles | 100.00 | 98.42 | 85.07 | 51.70 | 0.9434 | 0.8904 | 0.8322 | 0.1868 |
| ChEBI-20 3300 | grid | 100.00 | 98.79 | 88.01 | 54.09 | 0.9450 | 0.8934 | 0.8352 | 0.1798 |
| ChEBI-20 3300 | gate | 100.00 | 98.76 | 88.43 | 53.55 | 0.9436 | 0.8909 | 0.8309 | 0.1832 |
| PCDes 3000 | independent | 99.90 | 96.73 | 85.58 | 31.73 | 0.8266 | 0.7228 | 0.6373 | 0.4773 |
| PCDes 3000 | align | 99.90 | 95.80 | 83.28 | 31.87 | 0.8237 | 0.7217 | 0.6384 | 0.5151 |
| PCDes 3000 | smiles | 99.90 | 96.30 | 83.75 | 31.90 | 0.8276 | 0.7266 | 0.6419 | 0.4924 |
| PCDes 3000 | grid | 99.90 | 96.16 | 83.31 | 32.40 | 0.8269 | 0.7247 | 0.6421 | 0.4871 |
| PCDes 3000 | gate | 99.90 | 96.46 | 85.37 | 32.97 | 0.8253 | 0.7228 | 0.6388 | 0.4740 |

### Retrieval, R@1 / 5 / 10 (%)

Each test gallery was rescored with the corresponding independent and unified projection heads, with identical embedding eligibility and ranking logic. Unavailable embeddings are misses. These common-mask figures need not equal archival figures obtained with a different eligibility policy.

| Gallery | Model | Encodable | Text → molecule | Molecule → text |
| :-- | --: | --: | --: | --: |
| ChEBI-20 val 512 | independent | 512 | 87.70 / 97.85 / 98.05 | 88.67 / 98.05 / 98.44 |
| ChEBI-20 val 512 | unified | 512 | 92.19 / 98.44 / 99.02 | 92.58 / 98.44 / 99.22 |
| ChEBI-20 3273 | independent | 3267 | 78.92 / 95.45 / 97.28 | 77.82 / 95.51 / 97.46 |
| ChEBI-20 3273 | unified | 3267 | 82.68 / 95.75 / 97.22 | 82.49 / 95.60 / 97.01 |
| ChEBI-20 3300 | independent | 3284 | 78.70 / 95.18 / 97.00 | 77.58 / 95.18 / 97.18 |
| ChEBI-20 3300 | unified | 3284 | 82.36 / 95.42 / 96.94 | 82.18 / 95.33 / 96.73 |
| PCDes val 512 | independent | 512 | 85.55 / 94.14 / 95.31 | 85.16 / 95.70 / 97.27 |
| PCDes val 512 | unified | 512 | 82.81 / 92.58 / 94.92 | 81.84 / 91.99 / 94.34 |
| PCDes 2980 | independent | 2980 | 64.36 / 82.95 / 86.81 | 61.14 / 83.39 / 87.25 |
| PCDes 2980 | unified | 2980 | 61.21 / 79.73 / 83.89 | 61.41 / 79.66 / 83.89 |
| PCDes 2998 | independent | 2980 | 63.98 / 82.45 / 86.29 | 60.77 / 82.72 / 86.62 |
| PCDes 2998 | unified | 2980 | 60.84 / 79.25 / 83.39 | 61.01 / 79.05 / 83.29 |
| PCDes 3000 | independent | 2980 | 63.93 / 82.40 / 86.23 | 60.73 / 82.67 / 86.57 |
| PCDes 3000 | unified | 2980 | 60.80 / 79.20 / 83.33 | 60.97 / 79.00 / 83.23 |
| PCDes 570 | independent | 570 | 55.61 / 78.60 / 83.33 | 54.91 / 77.89 / 85.26 |
| PCDes 570 | unified | 570 | 54.56 / 74.39 / 80.88 | 52.98 / 75.26 / 80.18 |

### Paired changes in strict Exact

Wins/losses are discordant rows for the first method against the second. Each reported interval uses 10,000 prompt-cluster draws. Grid versus SMILES is the closest matched descriptor contrast. Gate versus SMILES also changes fusion and cannot isolate the descriptor effect. Overlapping test panels are not independent replications.

| Panel | Contrast | Wins/losses | Δ (pp) | 95% CI (pp) | Exact p |
| :-- | --: | --: | --: | --: | --: |
| ChEBI-20 3273 | Grid − independent | 76/97 | -0.642 | [-1.436, +0.153] | 0.12813 |
| ChEBI-20 3273 | Gate − Grid | 16/36 | -0.611 | [-1.039, -0.183] | 0.00779 |
| ChEBI-20 3273 | Grid − SMILES | 174/92 | +2.505 | [+1.528, +3.483] | 5.599e-7 |
| ChEBI-20 3273 | Grid − Align | 184/86 | +2.994 | [+2.016, +3.972] | 2.402e-9 |
| ChEBI-20 3273 | Gate − SMILES | 180/118 | +1.894 | [+0.855, +2.933] | 0.00039 |
| ChEBI-20 3273 | Gate − Align | 193/115 | +2.383 | [+1.344, +3.452] | 1.035e-5 |
| ChEBI-20 3300 | Grid − independent | 76/97 | -0.636 | [-1.424, +0.152] | 0.12813 |
| ChEBI-20 3300 | Gate − Grid | 16/36 | -0.606 | [-1.030, -0.182] | 0.00779 |
| ChEBI-20 3300 | Grid − SMILES | 174/92 | +2.485 | [+1.545, +3.455] | 5.599e-7 |
| ChEBI-20 3300 | Grid − Align | 184/86 | +2.970 | [+2.030, +3.939] | 2.402e-9 |
| ChEBI-20 3300 | Gate − SMILES | 180/118 | +1.879 | [+0.879, +2.909] | 0.00039 |
| ChEBI-20 3300 | Gate − Align | 193/115 | +2.364 | [+1.333, +3.424] | 1.035e-5 |
| PCDes 2980 | Grid − independent | 81/59 | +0.738 | [-0.034, +1.514] | 0.07555 |
| PCDes 2980 | Gate − Grid | 50/34 | +0.537 | [-0.067, +1.135] | 0.10114 |
| PCDes 2980 | Grid − SMILES | 48/31 | +0.570 | [0.000, +1.142] | 0.07116 |
| PCDes 2980 | Grid − Align | 32/16 | +0.537 | [+0.100, +1.005] | 0.02930 |
| PCDes 2980 | Gate − SMILES | 75/42 | +1.107 | [+0.403, +1.816] | 0.00293 |
| PCDes 2980 | Gate − Align | 79/47 | +1.074 | [+0.336, +1.815] | 0.00554 |
| PCDes 2998 | Grid − independent | 81/59 | +0.734 | [-0.033, +1.502] | 0.07555 |
| PCDes 2998 | Gate − Grid | 50/34 | +0.534 | [-0.066, +1.138] | 0.10114 |
| PCDes 2998 | Grid − SMILES | 48/31 | +0.567 | [0.000, +1.139] | 0.07116 |
| PCDes 2998 | Grid − Align | 32/16 | +0.534 | [+0.100, +0.973] | 0.02930 |
| PCDes 2998 | Gate − SMILES | 75/42 | +1.101 | [+0.402, +1.808] | 0.00293 |
| PCDes 2998 | Gate − Align | 79/47 | +1.067 | [+0.365, +1.805] | 0.00554 |
| PCDes 3000 | Grid − independent | 81/59 | +0.733 | [-0.033, +1.503] | 0.07555 |
| PCDes 3000 | Gate − Grid | 50/34 | +0.533 | [-0.067, +1.136] | 0.10114 |
| PCDes 3000 | Grid − SMILES | 48/31 | +0.567 | [0.000, +1.139] | 0.07116 |
| PCDes 3000 | Grid − Align | 32/16 | +0.533 | [+0.067, +0.994] | 0.02930 |
| PCDes 3000 | Gate − SMILES | 75/42 | +1.100 | [+0.399, +1.815] | 0.00293 |
| PCDes 3000 | Gate − Align | 79/47 | +1.067 | [+0.335, +1.804] | 0.00554 |
| PCDes 570 | Grid − independent | 5/2 | +0.526 | [-0.351, +1.431] | 0.45313 |
| PCDes 570 | Gate − Grid | 5/5 | 0.000 | [-1.062, +1.058] | 1.00000 |
| PCDes 570 | Grid − SMILES | 4/3 | +0.175 | [-0.705, +1.064] | 1.00000 |
| PCDes 570 | Grid − Align | 3/0 | +0.526 | [0.000, +1.228] | 0.25000 |
| PCDes 570 | Gate − SMILES | 7/6 | +0.175 | [-1.058, +1.401] | 1.00000 |
| PCDes 570 | Gate − Align | 6/3 | +0.526 | [-0.524, +1.579] | 0.50781 |

### Selection, diagnostics and training behavior

The three triplets are (LM, consensus, verifier), with cosine fixed to one. The epoch column refers to alignment; calibration counts show usable gold-containing lists over all calibration prompts.

| Data | Epoch | Calibration | Align | SMILES | Neuro grid | Temperature | Penalty |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| ChEBI-20 | 17 | 733/1024 | 0.5, 0.1, 0 | 1, 0.1, 0.1 | 0.5, 0.1, 0.15 | 0.35 | 0.1 |
| PCDes | 10 | 529/971 | 1, 0, 0 | 1, 0.25, 0.1 | 1, 0, 0.05 | 0.35 | 0.01 |

Validation hits out of 512. The final four columns change the verifier input under the fixed selected grid; none selected a policy.

| Data | Raw | Align | SMILES | Grid | Gate | Shuffled | No prompt | No stereo | No composition |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| ChEBI-20 | 249 | 255 | 260 | 282 | 282 | 237 | 237 | 264 | 266 |
| PCDes | 183 | 190 | 199 | 195 | 193 | 193 | 192 | 191 | 195 |

Mean effective weights by prompt type. The verifier column includes zeros for abstentions.

| Panel | Group | Rows | Abstain | LM | Cosine | Consensus | Verifier |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| ChEBI-20 val 512 | structured | 456 | 10 | 0.769 | 1.000 | 0.111 | 0.277 |
| ChEBI-20 val 512 | functional proxy | 56 | 0 | 0.640 | 1.000 | 0.109 | 0.253 |
| ChEBI-20 test | structured | 2928 | 141 | 0.766 | 1.000 | 0.111 | 0.270 |
| ChEBI-20 test | functional proxy | 372 | 12 | 0.662 | 1.000 | 0.109 | 0.251 |
| PCDes val 512 | structured | 431 | 21 | 1.231 | 1.000 | 0.151 | 0.205 |
| PCDes val 512 | functional proxy | 81 | 2 | 1.015 | 1.000 | 0.143 | 0.194 |
| PCDes test | structured | 2495 | 121 | 1.204 | 1.000 | 0.149 | 0.203 |
| PCDes test | functional proxy | 505 | 16 | 1.034 | 1.000 | 0.144 | 0.193 |

Verifier optimization on identical sealed groups and permutations. Accuracy is the final training fraction with the positive ranked first (ties favor the positive). The archived independent reports contain mean rank but not rank-one training accuracy. Training accuracy is not a generalization estimate.

| Data | Input | Unified loss by epoch | Top-1 % | Final rank | Independent loss | Independent rank |
| :-- | --: | --: | --: | --: | --: | --: |
| ChEBI-20 | smiles | 1.958 → 1.605 → 1.275 | 44.82 | 2.098 | 1.949 | 3.425 |
| ChEBI-20 | neuro | 1.919 → 1.483 → 1.110 | 52.96 | 1.883 | 1.745 | 2.926 |
| PCDes | smiles | 1.943 → 1.499 → 0.875 | 65.13 | 1.568 | 1.822 | 2.982 |
| PCDes | neuro | 1.991 → 1.445 → 0.631 | 75.57 | 1.350 | 2.187 | 4.510 |

### Audit trail

Both branch-specific validation policies were sealed before held-out scoring. The 1,024 ChEBI-20 calibration rows represent 1,023 distinct keys; PCDes has 971 distinct keys. Each calibration panel has zero full-key intersection with its selection panel and test set. The supervised and replay corpora were checked separately. ChEBI-20 alignment used 20,457 screened pairs plus 3,610 rotating replay rows per epoch; PCDes used 9,108 plus 1,607.

| Branch | Validation policy SHA-256 |
| :-- | --: |
| ChEBI-20 | `a5804545235400c8c6f6cdb64cdfffe613415fb01402819e34ad3939030bdfdd` |
| PCDes | `babb32711d70206c4b751d92bcd22cd239c27e2c9d43bd22e218bca4aa8228ae` |

On both 512-row selection panels and both full test panels, the maximum contextual-state difference was zero. Each live 64-row batch matched all 1,024 archived candidate strings and normalized beam scores exactly, with zero first-step logit difference. The remaining candidate strings came from the authenticated historical shards, not a full new decode.

The first locked ChEBI-20 invocation stopped before producing predictions because a reference lacked SELFIES. The nullable input reader was audited separately without changing the sealed evaluator or policy. On resumption, that row retained its SMILES for generation and was ineligible for embedding. No validation rule was refit and only one held-out prediction trace per branch was scored. The official PCDes denominator includes two wildcard rows and one other unscorable reference.

The descriptor contrast is largest on ChEBI-20. PCDes has a smaller grid advantage over SMILES alone, with a confidence interval touching zero. The opposing gate effects argue against replacing the fixed policy across both tasks.

## Reproduction

Use the pinned inputs, generator exports, sealed training groups and independent evaluation archives. For each benchmark, train the three compact branches, validate **both** benchmarks, then evaluate each with its own printed digest. The two public commands also support a network-free `--smoke-test`.

```bash
for dataset in chebi20 pcdes; do
  python pipelines/train_unified.py --benchmark "$dataset" --auto-resume
  python pipelines/evaluate_unified.py --benchmark "$dataset" --validate
done
python pipelines/evaluate_unified.py --benchmark chebi20 --locked "$CHEBI_DIGEST"
python pipelines/evaluate_unified.py --benchmark pcdes --locked "$PCDES_DIGEST"
```

Epoch-boundary restarts preserve the optimizer, scheduler, scaler, best compact weights and mined indices. The seed is reset per epoch. A completed held-out trace is reused rather than reselected. A changed lock or incompatible adapter is an error.
