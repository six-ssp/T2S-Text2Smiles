# M9-3 · Supervised PCDes results

**The SMILES-only verifier had the highest observed strict Exact: 944/2,998
(31.49%).** Align-PCDes, the strongest validation track, and RDKit both
matched 934 (31.15%). Align-PCDes had lower FCD than SMILES-only
(0.4765 vs 0.5073). The paired results below do not establish that adding
RDKit features improved Exact. All tracks were fixed on validation;
the test ordering is descriptive, not a new selection rule.

See the [protocol and provenance](M9_3_RUN.md). All test panels are views
of one locked set of 3,000 generated lists, not separate runs. The
[ChEBI-20 result of 54.72%](M9_2_METRICS.md) is from a different branch.

## Denominators

| Panel | Definition |
|---|---|
| 2,980 | Sanitized, SELFIES encodable within 384 positions, no unknown tokens |
| 2,998 | All non-wildcard rows, the primary comparison denominator |
| 3,000 | Every official line, including wildcards at indices 13119 and 13717 |
| 570 | Identical ordered indices and prompts to the historical strict zero-shot comparison |

There are **2,997 sanitized references**, not 2,998. Line 12072 was
blocked by identity but could not be sanitized. Thirteen additional
references exceed the native length and four have unknown tokens.
All 17 are retained in generation comparisons on defined graphs.
One missing reference counts as a miss on 2,998; three count as misses on
3,000. The primary denominator is not a claim that other publications used
the same standardization or eligibility rules.

## Table 2A · Retrieval

R@1 / R@5 / R@10 in percent, with stable row-wise ranks on each panel.
Both aligners use 384 text positions and the same frozen XL VAE.
All prompts enter the gallery. Unavailable native chemical embeddings
are masked, with those query pairs counted as misses in both directions;
there are 18 such pairs on 2,998 and 20 on 3,000. No truncated
molecular embedding is substituted.

| Panel | Model | Text → molecule | Molecule → text |
|---|---|---|---|
| 2,980 eligible | Align v5 | 60.60 / 78.12 / 82.18 | 59.30 / 78.32 / 82.68 |
| 2,980 eligible | Align-PCDes | 64.36 / 82.95 / 86.81 | 61.14 / 83.39 / 87.25 |
| 2,998 non-wildcard | Align v5 | 60.24 / 77.65 / 81.69 | 58.87 / 77.85 / 82.02 |
| 2,998 non-wildcard | Align-PCDes | 63.98 / 82.45 / 86.29 | 60.77 / 82.72 / 86.62 |
| 3,000 raw | Align v5 | 60.20 / 77.60 / 81.63 | 58.83 / 77.80 / 81.97 |
| 3,000 raw | Align-PCDes | 63.93 / 82.40 / 86.23 | 60.73 / 82.67 / 86.57 |
| 570 matched | Align v5 | 45.96 / 68.77 / 75.26 | 46.32 / 70.18 / 76.49 |
| 570 matched | Align-PCDes | 55.61 / 78.60 / 83.33 | 54.91 / 77.89 / 85.26 |

## Table 2B · Generation

Strict Exact compares canonical isomeric SMILES, not InChI. The pure
decoder sums equal-prior canon and aug B10 sequence probabilities by
canonical molecule. The other three production rules rerank a shared
canon B16 bank, also used for the raw baseline and oracle. The oracle
is a candidate-coverage upper bound for B16 only. Each verifier abstained
on 137 test lists (136 overflow, one without a scorable candidate);
abstention zeros the verifier term rather than dropping a row.

### 2,980 eligible · Oracle@16 1436/2980 (48.19%)

| Track | Strict hits (%) | InChI hits (%) | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Bit Morgan | Count Morgan | FCD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw B16 | 920 (30.87%) | 934 (31.34%) | 0.8069 | 0.7305 | 17.8997 | 0.8198 | 0.7152 | 0.6314 | 0.6437 | 0.5532 |
| Two-root | 931 (31.24%) | 946 (31.74%) | 0.7950 | 0.7210 | 17.1658 | 0.8186 | 0.7139 | 0.6324 | 0.6444 | 0.5718 |
| Align-PCDes | 934 (31.34%) | 952 (31.95%) | 0.8214 | 0.7467 | 17.6403 | 0.8286 | 0.7249 | 0.6403 | 0.6533 | 0.4714 |
| SMILES-only | 944 (31.68%) | 961 (32.25%) | 0.8207 | 0.7459 | 17.5648 | 0.8289 | 0.7278 | 0.6436 | 0.6559 | 0.4979 |
| RDKit | 934 (31.34%) | 952 (31.95%) | 0.8213 | 0.7465 | 17.6570 | 0.8286 | 0.7249 | 0.6401 | 0.6532 | 0.4723 |

### 2,998 non-wildcard · Oracle@16 1436/2998 (47.90%)

| Track | Strict hits (%) | InChI hits (%) | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Bit Morgan | Count Morgan | FCD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw B16 | 920 (30.69%) | 934 (31.15%) | 0.7701 | 0.6971 | 20.3359 | 0.8183 | 0.7137 | 0.6291 | 0.6409 | 0.5627 |
| Two-root | 931 (31.05%) | 946 (31.55%) | 0.7543 | 0.6841 | 19.7382 | 0.8168 | 0.7122 | 0.6299 | 0.6412 | 0.5831 |
| Align-PCDes | 934 (31.15%) | 952 (31.75%) | 0.7905 | 0.7174 | 19.8362 | 0.8272 | 0.7233 | 0.6379 | 0.6507 | 0.4765 |
| SMILES-only | 944 (31.49%) | 961 (32.05%) | 0.7847 | 0.7128 | 19.9430 | 0.8274 | 0.7262 | 0.6413 | 0.6530 | 0.5073 |
| RDKit | 934 (31.15%) | 952 (31.75%) | 0.7904 | 0.7172 | 19.8529 | 0.8272 | 0.7233 | 0.6377 | 0.6506 | 0.4773 |

### 3,000 raw · Oracle@16 1436/3000 (47.87%)

| Track | Strict hits (%) | InChI hits (%) | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Bit Morgan | Count Morgan | FCD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw B16 | 920 (30.67%) | 934 (31.13%) | 0.7696 | 0.6967 | 20.3223 | 0.8178 | 0.7132 | 0.6287 | 0.6404 | 0.5627 |
| Two-root | 931 (31.03%) | 946 (31.53%) | 0.7538 | 0.6836 | 19.7250 | 0.8163 | 0.7118 | 0.6294 | 0.6408 | 0.5831 |
| Align-PCDes | 934 (31.13%) | 952 (31.73%) | 0.7900 | 0.7169 | 19.8230 | 0.8267 | 0.7228 | 0.6375 | 0.6502 | 0.4765 |
| SMILES-only | 944 (31.47%) | 961 (32.03%) | 0.7842 | 0.7123 | 19.9297 | 0.8268 | 0.7257 | 0.6409 | 0.6526 | 0.5073 |
| RDKit | 934 (31.13%) | 952 (31.73%) | 0.7899 | 0.7167 | 19.8397 | 0.8266 | 0.7228 | 0.6373 | 0.6501 | 0.4773 |

### 570 matched · Oracle@16 141/570 (24.74%)

| Track | Strict hits (%) | InChI hits (%) | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Bit Morgan | Count Morgan | FCD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw B16 | 85 (14.91%) | 86 (15.09%) | 0.7233 | 0.6279 | 31.0123 | 0.7567 | 0.6676 | 0.5434 | 0.5473 | 3.2470 |
| Two-root | 84 (14.74%) | 85 (14.91%) | 0.7052 | 0.6132 | 30.6614 | 0.7513 | 0.6630 | 0.5396 | 0.5432 | 3.2370 |
| Align-PCDes | 83 (14.56%) | 84 (14.74%) | 0.7229 | 0.6277 | 31.2298 | 0.7563 | 0.6683 | 0.5375 | 0.5436 | 3.0048 |
| SMILES-only | 85 (14.91%) | 86 (15.09%) | 0.7244 | 0.6289 | 31.1035 | 0.7579 | 0.6723 | 0.5468 | 0.5518 | 3.2272 |
| RDKit | 83 (14.56%) | 84 (14.74%) | 0.7229 | 0.6276 | 31.2298 | 0.7563 | 0.6683 | 0.5375 | 0.5435 | 3.0038 |

Morgan uses radius 2: 2,048-bit or sparse counts. Similarities use
Tanimoto. Character BLEU uses clipped corpus counts without smoothing;
edit is mean unit-cost Levenshtein distance. The full-denominator
string columns multiply the defined-pair statistic by reference coverage
to give missing rows zero weight in the numerator. This is not standard
corpus BLEU on 3,000 valid reference strings. Unadjusted values are stored
under `*_defined` in the report. FCD uses valid distributions only and
is identical on 2,998 and 3,000. Lower edit and FCD are better.

### Validity, uniqueness and novelty

All tracks have the same validity here. Each remaining cell reports
uniqueness among valid predictions / novelty of unique predictions
against supervised PCDes train / novelty against its union with M9 paired
structures, in percent. Missing references are charged against validity
on the official panels.

| Panel | Validity | Raw B16 | Two-root | Align-PCDes | SMILES-only | RDKit |
|---|---:|---|---|---|---|---|
| 2,980 eligible | 100.00% | 95.74 / 83.39 / 77.32 | 95.67 / 83.62 / 77.41 | 96.74 / 85.61 / 80.02 | 96.58 / 83.88 / 78.49 | 96.74 / 85.61 / 80.09 |
| 2,998 non-wildcard | 99.97% | 95.73 / 83.37 / 77.27 | 95.66 / 83.57 / 77.33 | 96.73 / 85.58 / 80.03 | 96.56 / 83.86 / 78.51 | 96.73 / 85.58 / 80.10 |
| 3,000 raw | 99.90% | 95.73 / 83.37 / 77.27 | 95.66 / 83.57 / 77.33 | 96.73 / 85.58 / 80.03 | 96.56 / 83.86 / 78.51 | 96.73 / 85.58 / 80.10 |
| 570 matched | 100.00% | 93.86 / 71.21 / 65.79 | 93.51 / 71.67 / 66.23 | 94.74 / 76.48 / 71.11 | 94.91 / 73.57 / 68.58 | 94.74 / 76.48 / 71.11 |

## Paired strict Exact

For each ordered difference, wins and losses are the first method's
rescues and regressions. Intervals are percentile 95% CIs in percentage
points from 10,000 paired bootstrap draws over normalized-caption
clusters (seed 42). The exact two-sided McNemar test is row-based,
conditional on discordant pairs. The tests are unadjusted for multiplicity.

| Panel · contrast | Wins / losses | Δ pp | 95% CI | p |
|---|---:|---:|---:|---:|
| 2,980 eligible · RDKit − SMILES-only | 49 / 59 | -0.34 | -1.01 to +0.34 | 0.38657 |
| 2,980 eligible · RDKit − Align-PCDes | 1 / 1 | 0.00 | -0.10 to +0.10 | 1.00000 |
| 2,980 eligible · RDKit − Raw B16 | 80 / 66 | +0.47 | -0.30 to +1.27 | 0.28194 |
| 2,998 non-wildcard · RDKit − SMILES-only | 49 / 59 | -0.33 | -1.00 to +0.33 | 0.38657 |
| 2,998 non-wildcard · RDKit − Align-PCDes | 1 / 1 | 0.00 | -0.10 to +0.10 | 1.00000 |
| 2,998 non-wildcard · RDKit − Raw B16 | 80 / 66 | +0.47 | -0.33 to +1.26 | 0.28194 |
| 3,000 raw · RDKit − SMILES-only | 49 / 59 | -0.33 | -1.00 to +0.33 | 0.38657 |
| 3,000 raw · RDKit − Align-PCDes | 1 / 1 | 0.00 | -0.10 to +0.10 | 1.00000 |
| 3,000 raw · RDKit − Raw B16 | 80 / 66 | +0.47 | -0.30 to +1.23 | 0.28194 |
| 570 matched · RDKit − SMILES-only | 1 / 3 | -0.35 | -1.06 to +0.35 | 0.62500 |
| 570 matched · RDKit − Align-PCDes | 0 / 0 | 0.00 | 0.00 to 0.00 | 1.00000 |
| 570 matched · RDKit − Raw B16 | 1 / 3 | -0.35 | -1.06 to +0.35 | 0.62500 |

### Matched 570 vs M9-2

The archived Align-v5 zero-shot trace had 72/570 hits (12.63%). The
supervised Align-PCDes comparison reached 83/570 (14.56%). The largest
observed count was 85/570 (14.91%), shared by raw B16 and SMILES-only.
Their nominal p-values are below .05 but the contrasts are multiple and
correlated. The comparison changes domain supervision, text length and
initialization branch together; it does not isolate the effect of any one.

| Contrast | Wins / losses | Δ pp | 95% CI | p |
|---|---:|---:|---:|---:|
| Raw B16 − zero-shot | 25 / 12 | +2.28 | +0.18 to +4.41 | 0.04703 |
| Two-root − zero-shot | 24 / 12 | +2.11 | 0.00 to +4.22 | 0.06525 |
| Align-PCDes − zero-shot | 22 / 11 | +1.93 | 0.00 to +3.93 | 0.08014 |
| SMILES-only − zero-shot | 25 / 12 | +2.28 | +0.18 to +4.41 | 0.04703 |
| RDKit − zero-shot | 22 / 11 | +1.93 | 0.00 to +3.93 | 0.08014 |

## Validation and diagnostics

The official validation partition has 1,500 lines. Of the 1,483 natively
encodable, nonempty, test-disjoint validation rows, **1,027** share a
full key with M9-1 paired training and **1,055** with VAE training. On the
first 512 these counts are **363** and **373**. They measure identity,
not necessarily identical captions. Validation therefore supports rule
selection, **not** an unbiased estimate of performance on unseen molecules.
Upstream paired and VAE exposure in the supervised training split was
7,207 and 7,402 rows respectively. OOF means out of the supervised updates
only. The held-out test firewall was in force for all three initializers.

### Retrieval · 1,483-way

Percent R@1 / R@5 / R@10. Ties use stable source order. The best mean
R@1 rose by 3.67 percentage points over the 384-token step-zero baseline.

| Epoch | Text → molecule | Molecule → text | Mean R@1 |
|---|---|---|---:|
| 0 | 75.79 / 87.12 / 90.02 | 74.98 / 88.00 / 91.44 | 75.39% |
| 1 | 75.25 / 90.09 / 92.18 | 73.70 / 91.30 / 94.27 | 74.48% |
| 3 | 77.95 / 91.03 / 93.80 | 77.34 / 92.31 / 95.68 | 77.65% |
| **6** | 79.30 / 91.64 / 94.47 | 78.83 / 92.99 / 95.48 | 79.06% |
| 9 | 78.42 / 91.71 / 94.34 | 78.49 / 93.32 / 95.55 | 78.46% |
| 12 | 78.89 / 91.84 / 94.40 | 78.62 / 93.46 / 95.55 | 78.76% |
| 15 | 79.10 / 91.77 / 94.47 | 78.76 / 93.53 / 95.55 | 78.93% |

### Generator · first 256

| Epoch | Greedy Exact | Bit Morgan | NLL | Retention NLL |
|---|---:|---:|---:|---:|
| 1 | 30.08% | 0.5927 | 0.2806 | — |
| 5 | 30.08% | 0.5855 | 0.2719 | — |
| 10 | 31.64% | 0.5973 | 0.2653 | — |
| 15 | 31.64% | 0.5938 | 0.2672 | 0.3242 |
| 20 | 32.42% | 0.6026 | 0.2766 | — |
| 25 | 33.98% | 0.6123 | 0.2907 | — |
| 30 | 35.16% | 0.6118 | 0.3062 | 0.3437 |
| 35 | 34.38% | 0.6122 | 0.3184 | — |
| 40 | 33.20% | 0.6022 | 0.3243 | — |
| 45 | 32.81% | 0.5991 | 0.3324 | 0.3354 |

The preregistered final EMA passed the NLL guard, but did not maximize
greedy Exact. Epoch 30 was higher by 6/256. No early checkpoint replaced it.

### Policy lock · first 512

| Decoder or intervention | Strict hits | Exact | Bit Morgan | FCD |
|---|---:|---:|---:|---:|
| Canon greedy | 182 | 35.55% | 0.6323 | 2.1476 |
| Bridge dropped · greedy | 183 | 35.74% | 0.6352 | 2.1273 |
| Canon B10 | 183 | 35.74% | 0.6541 | 2.0872 |
| Canon B16 | 183 | 35.74% | 0.6537 | 2.1331 |
| Bridge dropped · B16 | 188 | 36.72% | 0.6621 | 2.1846 |
| Aug B16 | 162 | 31.64% | 0.6214 | 2.2107 |
| Two-root B10 + B10 | 185 | 36.13% | 0.6570 | 2.0859 |
| Align-PCDes | 198 | 38.67% | 0.6902 | 1.7831 |
| SMILES-only | 195 | 38.09% | 0.6793 | 1.8827 |
| RDKit V2 | 197 | 38.48% | 0.6905 | 1.7857 |
| Shuffle prompts | 198 | 38.67% | 0.6902 | 1.7831 |
| Candidate only | 198 | 38.67% | 0.6902 | 1.7831 |
| Mask stereo | 197 | 38.48% | 0.6859 | 1.8022 |
| Mask composition | 193 | 37.70% | 0.6883 | 1.7961 |
| Oracle@16 | 272 | 53.13% | 0.7804 | — |

The pure rule was two-root marginalization. Canon B16 reranking uses
length-normalized LM, alignment cosine, consensus and standardized verifier
score. The locked weights in that order were (0.125, 1, 0, 0) for Align,
(0.5, 1, 0.1, 0.05) for SMILES-only and (0.125, 1, 0, 0.15) for RDKit.
The final four rows before the oracle intervene only on the verifier;
the LM and cosine still use the correct prompt. The arms abstained on
23 validation lists under the joint descriptor/length check.

The RDKit stack lost one exact hit relative to alignment alone. Shuffling
the verifier prompts or removing them recovered that hit in aggregate.
Standalone SMILES-only and RDKit ranking obtained 51 and 27 hits, respectively.
These diagnostics do not establish a causal advantage from the descriptors.
Nor did removing the chemical bridge reduce validation Exact.
