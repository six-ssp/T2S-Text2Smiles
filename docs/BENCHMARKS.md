# Benchmarks and identity audit

[Overview](../README.md) · [Architecture](ARCHITECTURE.md) · [Reproduction](REPRODUCIBILITY.md)

[Identity audit](#identity-audit) · [ChEBI-20](#chebi-20) · [PCDes](#pcdes) · [Validation](#validation) · [Paired comparisons](#paired-comparisons) · [Representations](#representations)

**Reading the results.** On ChEBI-20, the RDKit verifier selected 1,791 correct structures out of 3,300, compared with 1,700 for the matched SMILES-only model. On PCDes the ordering reversed: 934 versus 944 out of 2,998. These are single-training-run results. No rule was changed after observing its test score.

## Shared-encoder comparison

The [single-backbone protocol](UNIFIED_BACKBONE.md) uses the same proposal banks and evaluation panels. The independent system deploys 1,011,979,266 text and task parameters; the fixed-grid and learned-gate variants deploy 357,687,298 and 357,720,230 respectively. The independent results below are not measurements of the shared model.

| Panel | Independent neuro | U-Grid | U-Gate |
| :-- | --: | --: | --: |
| ChEBI-20 3273 | 1791 (54.72%) | 1770 (54.08%) | 1750 (53.47%) |
| ChEBI-20 3300 | 1791 (54.27%) | 1770 (53.64%) | 1750 (53.03%) |
| PCDes 2980 | 934 (31.34%) | 956 (32.08%) | 972 (32.62%) |
| PCDes 2998 | 934 (31.15%) | 956 (31.89%) | 972 (32.42%) |
| PCDes 3000 | 934 (31.13%) | 956 (31.87%) | 972 (32.40%) |
| PCDes 570 | 83 (14.56%) | 86 (15.09%) | 86 (15.09%) |

Strict Exact, paired by row. Intervals use 10,000 normalized-description cluster draws; p-values are two-sided exact McNemar tests without multiplicity adjustment. The first system in each comparison is the numerator of the difference.

| Official panel | Comparison | Wins/losses | Δ (pp) | 95% CI (pp) | Exact p |
| :-- | --: | --: | --: | --: | --: |
| ChEBI-20 3300 | Grid − independent | 76/97 | -0.636 | [-1.424, +0.152] | 0.12813 |
| ChEBI-20 3300 | Gate − Grid | 16/36 | -0.606 | [-1.030, -0.182] | 0.00779 |
| PCDes 3000 | Grid − independent | 81/59 | +0.733 | [-0.033, +1.503] | 0.07555 |
| PCDes 3000 | Gate − Grid | 50/34 | +0.533 | [-0.067, +1.136] | 0.10114 |

These single-run results do not establish non-inferiority. The learned gate lost 20 hits on ChEBI-20 and gained 16 on PCDes. See the [full controls, retrieval, diagnostics and caveats](UNIFIED_BACKBONE.md#locked-comparison). Both policies were fixed before test scoring. A nullable reference reader preserved all ChEBI-20 prompts after an input failure, with no new policy selection.

## Identity audit

We canonicalize with RDKit before filtering. A match on **any** full InChIKey, 14-character connectivity block or available numeric source CID excludes a candidate from the shared training pools. Connectivity also excludes stereoisomers sharing a skeleton. Dataset row identifiers are not CIDs.

The protected union includes 3,301 ChEBI validation rows (3,294 distinct full keys), 3,300 test rows, all 3,000 official PCDes test lines, and retention panels of 256 and 512 rows. Length or tokenization failures do not remove a molecule from protection. The union contains **9,999 full keys, 9,251 blocks and 7,078 numeric CIDs**.

| Audit | Paired | Unlabeled |
|:--|--:|--:|
| Full InChIKey overlap | 0 | 0 |
| Connectivity-block overlap | 0 | 0 |
| Known CID overlap | 0 | 0 |

The second column of counts below attributes each distinct molecule to the first source that supplied it. The structure budget is soft: paired identities and long structures take precedence over the nominal 1,050,000 cap.

| Origin | Pairs | First contribution to unique VAE pool |
|:--|--:|--:|
| ChEBI-20 | 20,457 | 20,262 |
| PubChemSTM | 116,881 | 80,858 |
| PubChemSFT | 236,434 | 134,204 |
| Mol-Instructions | 105,976 | 100,739 |
| L+M-24 split_train | 115,252 | 112,657 |
| PubChem IUPAC shard | 480,000 | 484,622 |
| Additional unlabeled | — | 115,676 |
| Additional CID2SMILES | — | 1,357 |
| **Total** | **1,075,000** | **1,050,375** |

Of 26,252 ChEBI training candidates, 78 were too long, 1,468 matched protected keys and another 4,249 shared connectivity. The 950-token vocabulary uses training structures only. Token coverage on the 384-position validation/test panels was 99.99639% / 99.99634%; six rows in each contained an unknown token and remained in scoring.

### Scope of zero leakage

- **ChEBI refinement.** The larger supervised pool uses a full-key check, not the stronger three-way broad filter. All 26,252 `train_no_leak.jsonl` rows had zero full-key overlap with ChEBI validation/test, both retention panels and the matched PCDes 583/570. After 78 length/missing and 19 vocabulary exclusions, 26,155 remained. This branch does **not** protect the entire official PCDes test partition.
- **PCDes supervision.** Begin from the shared broad generator. The 10,500 official training lines yield 9,108 rows after removing 1,330 protected keys, 45 long, 12 out-of-vocabulary, three invalid and two failed SELFIES conversions. The 1,330 refer to the entire deny union, not just test duplicates. No full-key collisions remained between supervised train and validation/test, or between replay and supervised or protected identities.
- **PCDes validation.** Of 1,500 validation lines, 1,483 were eligible and test-disjoint. Five keys were shared with test and excluded from selection. Upstream paired/VAE training already contained 1,027/1,055 validation identities by row (363/373 on the first 512) and 7,207/7,402 supervised training identities. Validation is a selection set, not an unbiased unseen-molecule estimate. Out-of-fold mining isolates supervised updates only.
- **Exposure.** ChEBI-20 is marked `test_previously_seen: true`. The matched PCDes subset was also evaluated in earlier experiments. Validation locks prevent reselection in this evaluation; they do not make either benchmark blind or audit the biomedical language encoder's pretraining text.

### Cross-benchmark overlap

Before exclusion, **2,364/3,000 (78.8%)** official PCDes test rows matched full keys in the earlier ChEBI-20 and PubChemSTM collections: 1,442 ChEBI train, 176 validation, 168 test and 578 PubChemSTM. These are row counts under the original filtering order, not 2,364 distinct leaked training molecules. The shared corpus removes protected identities before fitting.

The original transfer panel retained 583 rows after further removing one invalid graph, two missing keys, 19 length failures, 29 vocabulary failures and two repeated keys. An additional 13 matches to an earlier unlabeled training set were removed for the 570 panel. That subset has a different distribution from the official test set.

## Scoring

- **Strict Exact** requires equal canonical isomeric SMILES. **InChI** agreement is reported separately. Invalid outputs are misses. BLEU uses character n-grams without smoothing; edit is mean unit-cost Levenshtein distance.
- **Similarity** is Tanimoto on MACCS, RDKit path fingerprints or Morgan (radius 2, 2,048-bit or sparse count). Bit similarities count failures as zero. Sparse Morgan on ChEBI and transfer panels uses valid pairs. FCD uses valid distributions; lower is better.
- **Unique** is the unique fraction of valid predictions. **Novel** compares unique predictions with the corresponding supervised training set; **union novel** adds the shared paired structures. Novelty is not evidence of chemical discovery.
- **B10/B16** denote beam widths. All rerankers share one canonical B16 bank. Oracle@16 is the fraction containing the reference, not an achievable top-one policy. Two-root marginalization pools unnormalized sequence probabilities from canonical and enumerated B10 searches under equal priors.
- **Retrieval** ranks the entire named panel in each direction with stable source-order ties. Recall is not a generation score. Nested panels reuse rows and are not independent replications.

## ChEBI-20

All 3,300 prompts were decoded with 384 molecular positions. The historical length filter is applied to references, not predictions. The additional 27 rows contributed no extra strict hits, even at Oracle@16. A one-hit advantage of raw B10 over B16 on test did not change the validation-selected pure policy.

### Table 1a · Length ≤256 (3,273)

Canonical Oracle@16: **2,351/3,273 (71.83%)**.

| Decoder | Exact | InChI | BLEU-4 | MACCS | RDK | Bit Morgan | Sparse Morgan | FCD ↓ | Valid | Unique | Novel | Union novel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 1,585 (48.43%) | 1,600 (48.88%) | 0.8607 | 0.9261 | 0.8617 | 0.7904 | 0.8044 | 0.2801 | 100.00% | 98.44% | 87.24% | 86.10% |
| Canonical B10 | 1,623 (49.59%) | 1,637 (50.02%) | 0.8765 | 0.9333 | 0.8737 | 0.8079 | 0.8216 | 0.2440 | 100.00% | 98.32% | 85.67% | 84.31% |
| Canonical B16 (pure) | 1,622 (49.56%) | 1,636 (49.98%) | 0.8784 | 0.9336 | 0.8739 | 0.8089 | 0.8225 | 0.2408 | 100.00% | 98.29% | 85.58% | 84.18% |
| Augmented B16 | 1,361 (41.58%) | 1,376 (42.04%) | 0.8444 | 0.9279 | 0.8566 | 0.7827 | 0.7995 | 0.2728 | 100.00% | 99.02% | 93.43% | 92.29% |
| Two-root B10 + B10 | 1,619 (49.47%) | 1,633 (49.89%) | 0.8714 | 0.9324 | 0.8734 | 0.8075 | 0.8210 | 0.2478 | 100.00% | 98.44% | 85.79% | 84.33% |
| Alignment | 1,671 (51.05%) | 1,687 (51.54%) | 0.8957 | 0.9422 | 0.8869 | 0.8274 | 0.8401 | 0.2009 | 100.00% | 98.50% | 85.33% | 84.18% |
| SMILES-only | 1,700 (51.94%) | 1,716 (52.43%) | 0.9010 | 0.9455 | 0.8935 | 0.8355 | 0.8473 | 0.1830 | 100.00% | 98.59% | 85.34% | 83.98% |
| RDKit | 1,791 (54.72%) | 1,808 (55.24%) | 0.9025 | 0.9454 | 0.8954 | 0.8384 | 0.8496 | 0.1814 | 100.00% | 98.87% | 87.18% | 86.06% |

### Table 1b · Full official test (3,300)

Canonical Oracle@16: **2,351/3,300 (71.24%)**.

| Decoder | Exact | InChI | BLEU-4 | MACCS | RDK | Bit Morgan | Sparse Morgan | FCD ↓ | Valid | Unique | Novel | Union novel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 1,585 (48.03%) | 1,600 (48.48%) | 0.8492 | 0.9259 | 0.8615 | 0.7890 | 0.8031 | 0.2778 | 100.00% | 98.36% | 87.09% | 85.95% |
| Canonical B10 | 1,623 (49.18%) | 1,637 (49.61%) | 0.8664 | 0.9332 | 0.8739 | 0.8073 | 0.8206 | 0.2434 | 100.00% | 98.15% | 85.37% | 84.01% |
| Canonical B16 (pure) | 1,622 (49.15%) | 1,636 (49.58%) | 0.8684 | 0.9336 | 0.8740 | 0.8082 | 0.8215 | 0.2401 | 100.00% | 98.12% | 85.27% | 83.88% |
| Augmented B16 | 1,361 (41.24%) | 1,376 (41.70%) | 0.8201 | 0.9273 | 0.8556 | 0.7806 | 0.7970 | 0.2823 | 100.00% | 99.00% | 93.45% | 92.32% |
| Two-root B10 + B10 | 1,619 (49.06%) | 1,633 (49.48%) | 0.8611 | 0.9324 | 0.8735 | 0.8068 | 0.8200 | 0.2467 | 100.00% | 98.27% | 85.48% | 84.03% |
| Alignment | 1,671 (50.64%) | 1,687 (51.12%) | 0.8842 | 0.9421 | 0.8869 | 0.8265 | 0.8390 | 0.2010 | 100.00% | 98.42% | 85.07% | 83.93% |
| SMILES-only | 1,700 (51.52%) | 1,716 (52.00%) | 0.8895 | 0.9453 | 0.8935 | 0.8345 | 0.8460 | 0.1836 | 100.00% | 98.45% | 85.07% | 83.72% |
| RDKit | 1,791 (54.27%) | 1,808 (54.79%) | 0.8910 | 0.9453 | 0.8954 | 0.8376 | 0.8484 | 0.1814 | 100.00% | 98.79% | 86.87% | 85.77% |

The verifier abstained for 153/3,300 prompts under the joint input budget. Abstention sets its contribution to zero, without dropping a row. The [published comparisons](../README.md) are contextual: their identity criteria, invalid-output policies, fingerprint representations and training exposures are not harmonized.

## PCDes

Physical lines in the [source split](https://github.com/thunlp/KV-PLM/blob/83f6292f559fef4a17e179c9611c8e84a9d31905/Ret/sci_preprocess.py) are zero-based. Train spans 0–10,499, validation 10,500–11,999 and test 12,000–14,999. Test lines are not compacted.

| Panel | Definition |
|---|---|
| 2,980 | Sanitized, SELFIES encodable within 384 positions, no unknown tokens |
| 2,998 | All non-wildcard rows, the primary comparison denominator |
| 3,000 | Every official line, including wildcards at indices 13119 and 13717 |
| 570 | Identical ordered indices and prompts to the historical strict zero-shot comparison |

There are **2,997 sanitized references**. Row **12072** (perchloryl fluoride) fails sanitization. An unsanitized parse supplies a blocked identity, not a scoring reference. Rows 13119 and 13717 are wildcards with no graph identity. The files contain **no CID column**; test protection for defined PCDes graphs uses keys and connectivity, not independent CID evidence.

Thirteen additional molecules exceed 384 positions and four have unknown tokens. These 17 remain scorable for generation. The missing reference counts as a miss on 2,998; all three missing references count as misses on 3,000. All panels below index one locked 3,000-list trace.

### Table 2A · Bidirectional retrieval

Recall@1 / 5 / 10 in percent. Both models use 384 text positions and the same frozen molecular encoder. Every prompt enters the gallery. Unavailable chemical embeddings are masked, counting 18 misses on 2,998 and 20 on 3,000 in **both** directions rather than embedding truncated molecules.

| Panel | Model | Text → molecule | Molecule → text |
|---|---|---|---|
| 2,980 eligible | Zero-shot | 60.60 / 78.12 / 82.18 | 59.30 / 78.32 / 82.68 |
| 2,980 eligible | Align-PCDes | 64.36 / 82.95 / 86.81 | 61.14 / 83.39 / 87.25 |
| 2,998 non-wildcard | Zero-shot | 60.24 / 77.65 / 81.69 | 58.87 / 77.85 / 82.02 |
| 2,998 non-wildcard | Align-PCDes | 63.98 / 82.45 / 86.29 | 60.77 / 82.72 / 86.62 |
| 3,000 raw | Zero-shot | 60.20 / 77.60 / 81.63 | 58.83 / 77.80 / 81.97 |
| 3,000 raw | Align-PCDes | 63.93 / 82.40 / 86.23 | 60.73 / 82.67 / 86.57 |
| 570 matched | Zero-shot | 45.96 / 68.77 / 75.26 | 46.32 / 70.18 / 76.49 |
| 570 matched | Align-PCDes | 55.61 / 78.60 / 83.33 | 54.91 / 77.89 / 85.26 |

### Table 2B · Supervised generation

The validation-selected pure decoder uses two roots. Raw B16 is a separate reference for the shared reranking bank. Each verifier abstained on 137 official lists (136 over budget, one without a scorable candidate).

#### Primary · 2,998 non-wildcard · Oracle@16 1,436/2,998 (47.90%)

| Track | Strict hits (%) | InChI hits (%) | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Bit Morgan | Count Morgan | FCD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw B16 | 920 (30.69%) | 934 (31.15%) | 0.7701 | 0.6971 | 20.3359 | 0.8183 | 0.7137 | 0.6291 | 0.6409 | 0.5627 |
| Two-root | 931 (31.05%) | 946 (31.55%) | 0.7543 | 0.6841 | 19.7382 | 0.8168 | 0.7122 | 0.6299 | 0.6412 | 0.5831 |
| Align-PCDes | 934 (31.15%) | 952 (31.75%) | 0.7905 | 0.7174 | 19.8362 | 0.8272 | 0.7233 | 0.6379 | 0.6507 | 0.4765 |
| SMILES-only | 944 (31.49%) | 961 (32.05%) | 0.7847 | 0.7128 | 19.9430 | 0.8274 | 0.7262 | 0.6413 | 0.6530 | 0.5073 |
| RDKit | 934 (31.15%) | 952 (31.75%) | 0.7904 | 0.7172 | 19.8529 | 0.8272 | 0.7233 | 0.6377 | 0.6506 | 0.4773 |

#### Official · 3,000 · Oracle@16 1,436/3,000 (47.87%)

| Track | Strict hits (%) | InChI hits (%) | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Bit Morgan | Count Morgan | FCD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw B16 | 920 (30.67%) | 934 (31.13%) | 0.7696 | 0.6967 | 20.3223 | 0.8178 | 0.7132 | 0.6287 | 0.6404 | 0.5627 |
| Two-root | 931 (31.03%) | 946 (31.53%) | 0.7538 | 0.6836 | 19.7250 | 0.8163 | 0.7118 | 0.6294 | 0.6408 | 0.5831 |
| Align-PCDes | 934 (31.13%) | 952 (31.73%) | 0.7900 | 0.7169 | 19.8230 | 0.8267 | 0.7228 | 0.6375 | 0.6502 | 0.4765 |
| SMILES-only | 944 (31.47%) | 961 (32.03%) | 0.7842 | 0.7123 | 19.9297 | 0.8268 | 0.7257 | 0.6409 | 0.6526 | 0.5073 |
| RDKit | 934 (31.13%) | 952 (31.73%) | 0.7899 | 0.7167 | 19.8397 | 0.8266 | 0.7228 | 0.6373 | 0.6501 | 0.4773 |

#### Native · 2,980 eligible · Oracle@16 1,436/2,980 (48.19%)

| Track | Strict hits (%) | InChI hits (%) | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Bit Morgan | Count Morgan | FCD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw B16 | 920 (30.87%) | 934 (31.34%) | 0.8069 | 0.7305 | 17.8997 | 0.8198 | 0.7152 | 0.6314 | 0.6437 | 0.5532 |
| Two-root | 931 (31.24%) | 946 (31.74%) | 0.7950 | 0.7210 | 17.1658 | 0.8186 | 0.7139 | 0.6324 | 0.6444 | 0.5718 |
| Align-PCDes | 934 (31.34%) | 952 (31.95%) | 0.8214 | 0.7467 | 17.6403 | 0.8286 | 0.7249 | 0.6403 | 0.6533 | 0.4714 |
| SMILES-only | 944 (31.68%) | 961 (32.25%) | 0.8207 | 0.7459 | 17.5648 | 0.8289 | 0.7278 | 0.6436 | 0.6559 | 0.4979 |
| RDKit | 934 (31.34%) | 952 (31.95%) | 0.8213 | 0.7465 | 17.6570 | 0.8286 | 0.7249 | 0.6401 | 0.6532 | 0.4723 |

#### Matched · 570 · Oracle@16 141/570 (24.74%)

| Track | Strict hits (%) | InChI hits (%) | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Bit Morgan | Count Morgan | FCD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw B16 | 85 (14.91%) | 86 (15.09%) | 0.7233 | 0.6279 | 31.0123 | 0.7567 | 0.6676 | 0.5434 | 0.5473 | 3.2470 |
| Two-root | 84 (14.74%) | 85 (14.91%) | 0.7052 | 0.6132 | 30.6614 | 0.7513 | 0.6630 | 0.5396 | 0.5432 | 3.2370 |
| Align-PCDes | 83 (14.56%) | 84 (14.74%) | 0.7229 | 0.6277 | 31.2298 | 0.7563 | 0.6683 | 0.5375 | 0.5436 | 3.0048 |
| SMILES-only | 85 (14.91%) | 86 (15.09%) | 0.7244 | 0.6289 | 31.1035 | 0.7579 | 0.6723 | 0.5468 | 0.5518 | 3.2272 |
| RDKit | 83 (14.56%) | 84 (14.74%) | 0.7229 | 0.6276 | 31.2298 | 0.7563 | 0.6683 | 0.5375 | 0.5435 | 3.0038 |

The official panels multiply defined-pair BLEU and edit by reference coverage. This is not corpus BLEU on 3,000 defined strings. Unadjusted fields have the suffix `_defined`. Count Morgan weights valid pairs by their fraction of the full panel. Missing references reduce reported validity. FCD excludes missing references and is therefore identical on 2,998 and 3,000.

#### Validity, uniqueness and novelty

After validity, each cell gives **unique / novel / union novel** (%).

| Panel | Validity | Raw B16 | Two-root | Align-PCDes | SMILES-only | RDKit |
|---|---:|---|---|---|---|---|
| 2,980 eligible | 100.00% | 95.74 / 83.39 / 77.32 | 95.67 / 83.62 / 77.41 | 96.74 / 85.61 / 80.02 | 96.58 / 83.88 / 78.49 | 96.74 / 85.61 / 80.09 |
| 2,998 non-wildcard | 99.97% | 95.73 / 83.37 / 77.27 | 95.66 / 83.57 / 77.33 | 96.73 / 85.58 / 80.03 | 96.56 / 83.86 / 78.51 | 96.73 / 85.58 / 80.10 |
| 3,000 raw | 99.90% | 95.73 / 83.37 / 77.27 | 95.66 / 83.57 / 77.33 | 96.73 / 85.58 / 80.03 | 96.56 / 83.86 / 78.51 | 96.73 / 85.58 / 80.10 |
| 570 matched | 100.00% | 93.86 / 71.21 / 65.79 | 93.51 / 71.67 / 66.23 | 94.74 / 76.48 / 71.11 | 94.91 / 73.57 / 68.58 | 94.74 / 76.48 / 71.11 |

### Zero-shot generation from the ChEBI branch

These two nested panels use the ChEBI policy without PCDes supervision. They are not the full supervised split. The verifier abstained on 39/583 lists.

<details>
<summary>583 rows · Oracle@16 116/583 (19.90%)</summary>

| Decoder | Exact | InChI | BLEU-4 | MACCS | RDK | Bit Morgan | Sparse Morgan | FCD ↓ | Valid | Unique | Novel | Union novel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 63 (10.81%) | 65 (11.15%) | 0.4099 | 0.6688 | 0.5463 | 0.4135 | 0.4174 | 4.2108 | 100.00% | 90.74% | 85.44% | 77.13% |
| Canonical B10 | 68 (11.66%) | 70 (12.01%) | 0.5221 | 0.6860 | 0.5741 | 0.4478 | 0.4527 | 4.2209 | 100.00% | 90.57% | 81.06% | 71.02% |
| Canonical B16 (pure) | 68 (11.66%) | 70 (12.01%) | 0.5233 | 0.6864 | 0.5752 | 0.4459 | 0.4512 | 4.2358 | 100.00% | 90.74% | 80.72% | 70.70% |
| Augmented B16 | 69 (11.84%) | 70 (12.01%) | 0.4480 | 0.6585 | 0.5284 | 0.4035 | 0.4101 | 5.0734 | 100.00% | 93.65% | 91.03% | 85.90% |
| Two-root B10 + B10 | 70 (12.01%) | 72 (12.35%) | 0.5228 | 0.6843 | 0.5755 | 0.4513 | 0.4558 | 4.1538 | 100.00% | 91.42% | 81.05% | 70.36% |
| Alignment | 72 (12.35%) | 74 (12.69%) | 0.5533 | 0.6951 | 0.5856 | 0.4534 | 0.4599 | 4.0674 | 100.00% | 92.28% | 83.64% | 73.05% |
| SMILES-only | 69 (11.84%) | 71 (12.18%) | 0.5400 | 0.6963 | 0.5865 | 0.4460 | 0.4534 | 3.9848 | 100.00% | 93.48% | 84.22% | 73.94% |
| RDKit | 68 (11.66%) | 70 (12.01%) | 0.5351 | 0.6929 | 0.5810 | 0.4423 | 0.4514 | 4.0085 | 100.00% | 93.31% | 85.48% | 75.55% |

</details>

<details>
<summary>570 matched rows · Oracle@16 116/570 (20.35%)</summary>

| Decoder | Exact | InChI | BLEU-4 | MACCS | RDK | Bit Morgan | Sparse Morgan | FCD ↓ | Valid | Unique | Novel | Union novel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 63 (11.05%) | 65 (11.40%) | 0.4063 | 0.6686 | 0.5456 | 0.4148 | 0.4193 | 4.2660 | 100.00% | 90.53% | 85.47% | 77.13% |
| Canonical B10 | 68 (11.93%) | 70 (12.28%) | 0.5204 | 0.6861 | 0.5740 | 0.4493 | 0.4548 | 4.2731 | 100.00% | 90.53% | 81.20% | 71.32% |
| Canonical B16 (pure) | 68 (11.93%) | 70 (12.28%) | 0.5217 | 0.6865 | 0.5752 | 0.4473 | 0.4533 | 4.2854 | 100.00% | 90.70% | 80.85% | 70.99% |
| Augmented B16 | 69 (12.11%) | 70 (12.28%) | 0.4486 | 0.6584 | 0.5297 | 0.4054 | 0.4115 | 5.1679 | 100.00% | 93.51% | 90.81% | 85.55% |
| Two-root B10 + B10 | 70 (12.28%) | 72 (12.63%) | 0.5264 | 0.6842 | 0.5752 | 0.4529 | 0.4582 | 4.1661 | 100.00% | 91.40% | 81.19% | 70.63% |
| Alignment | 72 (12.63%) | 74 (12.98%) | 0.5536 | 0.6954 | 0.5856 | 0.4546 | 0.4616 | 4.0970 | 100.00% | 92.28% | 83.65% | 73.19% |
| SMILES-only | 69 (12.11%) | 71 (12.46%) | 0.5401 | 0.6964 | 0.5865 | 0.4473 | 0.4553 | 4.0335 | 100.00% | 93.51% | 84.24% | 73.92% |
| RDKit | 68 (11.93%) | 70 (12.28%) | 0.5336 | 0.6932 | 0.5814 | 0.4440 | 0.4533 | 4.0713 | 100.00% | 93.16% | 85.69% | 75.52% |

</details>

## Validation

The first 512 eligible prompts (`val_512`) contain the 256 used for generator monitoring. Selection maximizes strict hits, then bit Morgan, then grid order. Neither bridge removal nor descriptor interventions are eligible. [Fusion coefficients and schedules](ARCHITECTURE.md) are fixed independently per benchmark.

### ChEBI-20 · val_512

| val_512 | Exact n | Exact | InChI n | Bit Morgan | FCD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 244 | 47.66% | 245 | 0.7907 | 1.1410 |
| Canonical B10 | 247 | 48.24% | 248 | 0.8025 | 1.1039 |
| Canonical B16 (pure) | 249 | 48.63% | 250 | 0.8024 | 1.0968 |
| Two-root B10 + B10 | 247 | 48.24% | 248 | 0.8042 | 1.1099 |
| Greedy, bridge dropped | 244 | 47.66% | 245 | 0.7883 | 1.1333 |
| B16, bridge dropped | 251 | 49.02% | 252 | 0.8052 | 1.1019 |
| Augmented B16 | 209 | 40.82% | 209 | 0.7675 | 1.3103 |
| Alignment | 253 | 49.41% | 254 | 0.8128 | 1.0135 |
| RDKit | 275 | 53.71% | 276 | 0.8198 | 0.9310 |
| SMILES-only | 259 | 50.59% | 260 | 0.8212 | 0.9260 |
| Shuffled prompts | 244 | 47.66% | 244 | 0.8120 | 1.0114 |
| Candidate only | 251 | 49.02% | 252 | 0.8139 | 1.0487 |
| Stereo masked | 261 | 50.98% | 262 | 0.8167 | 0.9816 |
| Composition masked | 264 | 51.56% | 264 | 0.8154 | 0.9562 |

Canonical Oracle@16 was **369/512 (72.07%)**. The full verifier recovered 22 hits over alignment; the SMILES-only arm recovered six. The interventions below the matched arms change **only the verifier** at fixed fusion coefficients. Composition masking removes formula, element counts and chain length; stereo masking removes the stereo fields. These are controlled inference interventions, not retraining experiments.

| Interpretation | Observed change in strict hits |
|:--|--:|
| Shuffle verifier prompts | 275 → 244 |
| Remove verifier text | 275 → 251 |
| Mask stereo | 275 → 261 |
| Mask composition | 275 → 264 |

**Verifier alone**, without generation, cosine or consensus scores:

| Standalone signal | Exact n | Exact | Bit Morgan |
| --- | ---: | ---: | ---: |
| SMILES-only | 59 | 11.52% | 0.6517 |
| RDKit | 99 | 19.34% | 0.6786 |
| Shuffled prompts | 34 | 6.64% | 0.6170 |
| Candidate only | 39 | 7.62% | 0.6198 |
| Stereo masked | 70 | 13.67% | 0.6622 |
| Composition masked | 62 | 12.11% | 0.6581 |

### ChEBI-20 · Validation-only exploration of end-of-molecule calibration and latent plans

**Can a single generator replace external ranking?** We trained a two-logit readout at the end of each molecule using 4,096 out-of-fold candidate lists. With uniformly sampled negatives it selected 222 correct structures from the fixed bank; with the closest molecular negatives it selected 230. The latter was the prespecified model for fresh generation. Without the chemical bridge or external scoring, it achieved **233/512** strict matches, versus 249 for the original generator and 275 for the full ranking system. Its beam contained the target in 364 cases.

On the same fresh proposals, shuffling the text only during calibration reduced matches to 204. Yet disabling the correction **increased** matches to 254. The correction rescued 11 predictions and spoiled 32 (−4.10 percentage points, paired 95% CI −6.64 to −1.76). It responded to the text but made selection worse.

**Can the decoder use a correct latent plan?** In a separate diagnostic on 256 validation prompts, supplying the target molecule's latent representation produced 123 greedy matches, versus 116 with empty slots and 111 with length-matched shuffled plans. Neither gain met the required 13 additional matches. These are target-assisted diagnostics, not text-only generation scores. We did not train a plan predictor or change the benchmark system. Neither experiment used test data.

### PCDes · val_512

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

The descriptor arm made one fewer hit than alignment; shuffling or removing verifier text restored that hit in aggregate. SMILES-only and RDKit alone made 51 and 27 hits respectively. Both abstained on 23 validation lists. The data do not support a general benefit from descriptors across domains.

At the 335M text-encoder scale, dropping the bridge increased B16 hits from 249 to 251 on ChEBI and 183 to 188 on PCDes. This suggests limited additional inference value. It does not estimate the effect of removing the training-time anchor loss.

<details>
<summary>Checkpoint diagnostics · ChEBI-20 and PCDes</summary>

**ChEBI-20 alignment** · validation at 384 positions (selected observations)

| Phase | Phase epoch | Step | Validation-384 text → molecule R@1 | Molecule → text R@1 | Mean R@1 |
|:--|--:|--:|--:|--:|--:|
| Broad | 1 | 2,100 | 51.32% | 51.05% | 51.19% |
| Broad | 2 | 4,200 | 57.68% | 57.95% | 57.81% |
| Broad | 4 | 8,400 | 65.95% | 64.85% | 65.40% |
| Broad | 6 | 12,600 | 69.81% | 68.08% | 68.94% |
| Hard negatives | 2 | 12,696 | 73.46% | 72.39% | 72.92% |
| Hard negatives | 10 | 13,080 | 77.99% | 76.28% | 77.14% |
| Hard negatives | 14 | 13,272 | 79.20% | 77.62% | 78.41% |
| Hard negatives | 18 | 13,464 | 79.23% | 77.56% | 78.40% |
| **Hard negatives** | **20** | **13,560** | **79.39%** | **77.74%** | **78.56%** |

**ChEBI-20 generator** · greedy on 256 validation rows

| Phase | Epoch | Exact / 256 | Bit Morgan | NLL (256) | NLL (512) | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| broad | 1 | 34 | 0.5744 | 0.3353 | 0.3955 | yes |
| broad | 2 | 54 | 0.6081 | 0.2955 | 0.3462 | yes |
| broad | 3 | 70 | 0.6480 | 0.2689 | 0.3217 | yes |
| broad | 4 | 75 | 0.6593 | 0.2588 | 0.3124 | yes |
| deep | 1 | 73 | 0.6595 | — | — | — |
| deep | 5 | 75 | 0.6940 | — | — | — |
| deep | 10 | 87 | 0.7176 | 0.2691 | 0.3298 | yes |
| deep | 15 | 88 | 0.7279 | — | — | — |
| deep | 20 | 93 | 0.7331 | 0.2756 | 0.3429 | yes |
| deep | 25 | 98 | 0.7391 | — | — | — |
| deep | 30 | 106 | 0.7451 | 0.2781 | 0.3456 | yes |
| deep | 34 | 108 | 0.7480 | — | — | — |
| deep | 38 | 110 | 0.7616 | 0.2536 | 0.3221 | yes |
| deep | 42 | 113 | 0.7639 | 0.2506 | 0.3194 | yes |

**PCDes alignment** · 1,483-way R@1 / 5 / 10 (%)

| Epoch | Text → molecule | Molecule → text | Mean R@1 |
|---|---|---|---:|
| 0 | 75.79 / 87.12 / 90.02 | 74.98 / 88.00 / 91.44 | 75.39% |
| 1 | 75.25 / 90.09 / 92.18 | 73.70 / 91.30 / 94.27 | 74.48% |
| 3 | 77.95 / 91.03 / 93.80 | 77.34 / 92.31 / 95.68 | 77.65% |
| **6** | 79.30 / 91.64 / 94.47 | 78.83 / 92.99 / 95.48 | 79.06% |
| 9 | 78.42 / 91.71 / 94.34 | 78.49 / 93.32 / 95.55 | 78.46% |
| 12 | 78.89 / 91.84 / 94.40 | 78.62 / 93.46 / 95.55 | 78.76% |
| 15 | 79.10 / 91.77 / 94.47 | 78.76 / 93.53 / 95.55 | 78.93% |

**PCDes generator** · greedy on 256 validation rows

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

The fixed final PCDes EMA passed its retention guard. Epoch 30 made six more greedy hits than epoch 45, but was not eligible for export.

</details>

## Paired comparisons

Differences are in percentage points of strict Exact. Rescues and regressions count discordant rows for the first method relative to the second. **95% CIs** are percentile intervals from **10,000 paired bootstrap draws** over normalized-caption clusters (seed 42), retaining all rows per cluster. **McNemar p** is the two-sided exact binomial test on discordant rows. Tests are nominal, not multiplicity-adjusted, and do not quantify training-seed variation.

### PCDes · matched rerankers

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

For 2,998 rows, RDKit versus SMILES-only gives **−0.33 pp [−1.00, +0.33]**, p = 0.38657. RDKit and alignment have the same hit count, with one rescue and one regression. Neither comparison establishes an improvement.

### PCDes · supervised versus zero-shot on the same 570 rows

The comparator is the ChEBI-trained alignment reranker (72 hits). Domain data, initialization branch and prompt length change together. The five contrasts are correlated.

| Contrast | Wins / losses | Δ pp | 95% CI | p |
|---|---:|---:|---:|---:|
| Raw B16 − zero-shot | 25 / 12 | +2.28 | +0.18 to +4.41 | 0.04703 |
| Two-root − zero-shot | 24 / 12 | +2.11 | 0.00 to +4.22 | 0.06525 |
| Align-PCDes − zero-shot | 22 / 11 | +1.93 | 0.00 to +3.93 | 0.08014 |
| SMILES-only − zero-shot | 25 / 12 | +2.28 | +0.18 to +4.41 | 0.04703 |
| RDKit − zero-shot | 22 / 11 | +1.93 | 0.00 to +3.93 | 0.08014 |

### ChEBI-20 · paired historical baselines

The archived paired tests compare **whole systems**, not the current verifier arms against one another. The earlier single/dual systems use one/two generator banks; the exact-reward system uses policy optimization; the earlier dual-space system is shown with three ranking rules. All comparisons check prompt order and archived hits. Only the earlier dual-space system has complete full-panel predictions. We exclude sensitivity estimates that pad missing outcomes.

For example, versus the earlier dual-space RDKit model on 3,273 rows, the current RDKit system gained 645 hits: **+19.71 pp [18.12, 21.33]**, p = 1.144e−122. Bit Morgan improved by 0.1028 [0.0947, 0.1112]. Corpus, architecture, training and verifier changed together.

<details>
<summary>All 24 contrasts on 3,273 paired observations</summary>

| Current | Archive (hits) | Rescues | Regressions | Δ Exact | 95% CI | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RDKit | Earlier single (1126) | 769 | 104 | +20.32 | [+18.70, +22.00] | 4.375e-126 |
| Alignment | Earlier single (1126) | 699 | 154 | +16.65 | [+14.97, +18.33] | 1.294e-83 |
| Pure B16 | Earlier single (1126) | 659 | 163 | +15.15 | [+13.47, +16.80] | 2.053e-71 |
| SMILES-only | Earlier single (1126) | 724 | 150 | +17.54 | [+15.86, +19.22] | 7.436e-91 |
| RDKit | Earlier dual (1145) | 750 | 104 | +19.74 | [+18.12, +21.36] | 2.013e-121 |
| Alignment | Earlier dual (1145) | 677 | 151 | +16.07 | [+14.42, +17.72] | 3.216e-80 |
| Pure B16 | Earlier dual (1145) | 636 | 159 | +14.57 | [+12.99, +16.22] | 2.667e-68 |
| SMILES-only | Earlier dual (1145) | 708 | 153 | +16.96 | [+15.28, +18.64] | 5.33e-86 |
| RDKit | Exact-reward (1095) | 803 | 107 | +21.26 | [+19.62, +22.95] | 1.367e-132 |
| Alignment | Exact-reward (1095) | 699 | 123 | +17.60 | [+15.98, +19.22] | 1.606e-98 |
| Pure B16 | Exact-reward (1095) | 662 | 135 | +16.10 | [+14.51, +17.72] | 3.264e-84 |
| SMILES-only | Exact-reward (1095) | 726 | 121 | +18.48 | [+16.86, +20.10] | 7.252e-106 |
| RDKit | Earlier dual-space B10 (1068) | 804 | 81 | +22.09 | [+20.47, +23.74] | 1.715e-150 |
| Alignment | Earlier dual-space B10 (1068) | 702 | 99 | +18.42 | [+16.83, +20.01] | 9.689e-113 |
| Pure B16 | Earlier dual-space B10 (1068) | 658 | 104 | +16.93 | [+15.37, +18.52] | 3.163e-99 |
| SMILES-only | Earlier dual-space B10 (1068) | 730 | 98 | +19.31 | [+17.72, +20.93] | 3.207e-120 |
| RDKit | Earlier dual-space multi-root (1078) | 797 | 84 | +21.78 | [+20.13, +23.43] | 1.675e-146 |
| Alignment | Earlier dual-space multi-root (1078) | 695 | 102 | +18.12 | [+16.53, +19.71] | 3.023e-109 |
| Pure B16 | Earlier dual-space multi-root (1078) | 647 | 103 | +16.62 | [+15.06, +18.21] | 3.535e-97 |
| SMILES-only | Earlier dual-space multi-root (1078) | 723 | 101 | +19.00 | [+17.42, +20.62] | 1.188e-116 |
| RDKit | Earlier dual-space RDKit (1146) | 745 | 100 | +19.71 | [+18.12, +21.33] | 1.144e-122 |
| Alignment | Earlier dual-space RDKit (1146) | 676 | 151 | +16.04 | [+14.42, +17.72] | 5.261e-80 |
| Pure B16 | Earlier dual-space RDKit (1146) | 639 | 163 | +14.54 | [+12.89, +16.19] | 2.468e-67 |
| SMILES-only | Earlier dual-space RDKit (1146) | 702 | 148 | +16.93 | [+15.25, +18.61] | 5.804e-87 |

</details>

<details>
<summary>All 12 contrasts on 3,300 paired observations</summary>

| Current | Archive (hits) | Rescues | Regressions | Δ Exact | 95% CI | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RDKit | Earlier dual-space B10 (1068) | 804 | 81 | +21.91 | [+20.30, +23.52] | 1.715e-150 |
| Alignment | Earlier dual-space B10 (1068) | 702 | 99 | +18.27 | [+16.73, +19.85] | 9.689e-113 |
| Pure B16 | Earlier dual-space B10 (1068) | 658 | 104 | +16.79 | [+15.24, +18.33] | 3.163e-99 |
| SMILES-only | Earlier dual-space B10 (1068) | 730 | 98 | +19.15 | [+17.58, +20.76] | 3.207e-120 |
| RDKit | Earlier dual-space multi-root (1078) | 797 | 84 | +21.61 | [+20.00, +23.21] | 1.675e-146 |
| Alignment | Earlier dual-space multi-root (1078) | 695 | 102 | +17.97 | [+16.42, +19.58] | 3.023e-109 |
| Pure B16 | Earlier dual-space multi-root (1078) | 647 | 103 | +16.48 | [+15.00, +18.00] | 3.535e-97 |
| SMILES-only | Earlier dual-space multi-root (1078) | 723 | 101 | +18.85 | [+17.27, +20.42] | 1.188e-116 |
| RDKit | Earlier dual-space RDKit (1146) | 745 | 100 | +19.55 | [+17.94, +21.15] | 1.144e-122 |
| Alignment | Earlier dual-space RDKit (1146) | 676 | 151 | +15.91 | [+14.30, +17.52] | 5.261e-80 |
| Pure B16 | Earlier dual-space RDKit (1146) | 639 | 163 | +14.42 | [+12.82, +16.03] | 2.468e-67 |
| SMILES-only | Earlier dual-space RDKit (1146) | 702 | 148 | +16.79 | [+15.15, +18.39] | 5.804e-87 |

</details>

## Representations

Reconstruction supplies the **reference molecule** to the encoder. No molecule was truncated. The native test panel adds 17 molecules but no additional hits.

| Panel | Exact / total | Exact | Valid | Unique | Novel | MACCS | RDK | Morgan | FCD ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ChEBI validation ≤256 | 3,180 / 3,274 | 97.13% | 99.97% | 99.85% | 99.79% | 0.9960 | 0.9925 | 0.9902 | 0.00795 |
| ChEBI validation ≤384 | 3,181 / 3,289 | 96.72% | 99.97% | 99.82% | 99.76% | 0.9958 | 0.9920 | 0.9885 | 0.00829 |
| ChEBI test ≤256 | 3,190 / 3,273 | 97.46% | 100% | 99.82% | 99.76% | 0.9964 | 0.9913 | 0.9902 | 0.00734 |
| ChEBI test ≤384 | 3,190 / 3,290 | 96.96% | 100% | 99.82% | 99.73% | 0.9962 | 0.9907 | 0.9882 | 0.00829 |
| PCDes strict | 548 / 570 | 96.14% | 100% | 100% | 100% | 0.9973 | 0.9932 | 0.9907 | 0.05938 |

The shared aligner uses 224 text positions here. Re-ranking the 570 with a **384**-position text encoder in Table 2A gives slightly different results. The original representation assessment is reported below, independently of the generator.

| Panel | Candidates | Text → molecule R@1 / 5 / 10 (%) | Molecule → text R@1 / 5 / 10 (%) |
|:--|--:|--:|--:|
| ChEBI validation ≤256 | 3,274 | 79.54 / 95.24 / 96.92 | 77.79 / 95.05 / 97.07 |
| ChEBI validation ≤384 | 3,289 | 79.39 / 95.23 / 96.93 | 77.74 / 95.04 / 97.08 |
| ChEBI test ≤256 | 3,273 | 78.95 / 95.60 / 97.46 | 77.85 / 95.66 / 97.65 |
| ChEBI test ≤384 | 3,290 | 78.97 / 95.62 / 97.48 | 77.84 / 95.65 / 97.66 |
| PCDes paired-disjoint | 583 | 45.63 / 68.44 / 75.30 | 45.97 / 69.64 / 75.99 |
| PCDes strict | 570 | 45.96 / 68.77 / 75.44 | 46.49 / 70.00 / 76.49 |

<details>
<summary>Frozen retrieval as recomputed in the generation evaluation</summary>

| Panel | Direction | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: | ---: |
| ChEBI · 3,273 | Text → molecule | 78.95% | 95.60% | 97.46% |
| ChEBI · 3,273 | Molecule → text | 77.85% | 95.69% | 97.65% |
| PCDes · 570 | Text → molecule | 45.96% | 68.77% | 75.44% |
| PCDes · 570 | Molecule → text | 46.49% | 70.00% | 76.49% |

The generation evaluation records 95.69% rather than 95.66% for ChEBI molecule-to-text R@5. These are separate recorded evaluations, not alternative rounded values selected for the same table.

</details>

<details>
<summary>Eight hand-written descriptions · exploratory checks only</summary>

| Target | Pure | Align | SMILES | RDKit | Oracle | RDKit prediction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fluorobenzene | hit | hit | hit | hit | hit | `Fc1ccccc1` |
| 3-Fluoropyridine | hit | hit | hit | hit | hit | `Fc1cccnc1` |
| Aspirin | hit | hit | hit | hit | hit | `CC(=O)Oc1ccccc1C(=O)O` |
| L-serine | hit | hit | hit | hit | hit | `N[C@@H](CO)C(=O)O` |
| Beta-lactam | miss | miss | miss | miss | hit | `O=C1CCCN1` |
| Methyl beta-D-glucoside | hit | hit | hit | hit | hit | `CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O` |
| Caffeine | miss | miss | miss | miss | hit | `CN(C=O)c1cc(=O)n(C)c(=O)n1C` |
| Palmitic acid | miss | hit | hit | hit | hit | `CCCCCCCCCCCCCCCC(=O)O` |

All eight targets occurred in the beam. Pure generation solved five and each ranking rule solved six. This small set is not a substitute for held-out evaluation.

</details>
