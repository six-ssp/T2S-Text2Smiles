# M9-2 · Locked text-to-molecule generation

One generator, three scoring tracks and a matched SMILES-only control.
On the historical ChEBI panel, direct Beam-16 scored **49.56%** and the
RDKit v3 stack **54.72%**. On strict PCDes, Align alone scored **12.63%**
and v3 **11.93%**. These are the same rules in both domains.
The bridge did not improve validation Exact when enabled at inference.

The [training protocol](M9_2_RUN.md) was committed before training.
The val_512 lock was sealed on 2027-01-01 at 14:02:50 UTC, before starting
the single held-out job. Historical benchmark exposure:
`test_previously_seen: true`. The lock SHA-256 is
`3174cd67a335dd69bfa1a932add88a575eed005abafaabf7a0d1dd1a6a144253`.

## Validation and selection

The first 512 val_len256 prompts include the 256 used in checkpoint
selection. The held-out panels were not used to select any weight or
decoder. Greedy and both beam widths were independent searches. Multi-root
marginalization summed **raw** spelling probabilities by canonical isomer
over canonical B10 and augmented B10 under equal root priors. It did not
use an external ranker or length-normalized scores.

| val_512 | Exact n | Exact | InChI n | Bit Morgan | FCD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 244 | 47.66% | 245 | 0.7907 | 1.1410 |
| Canonical B10 | 247 | 48.24% | 248 | 0.8025 | 1.1039 |
| Canonical B16 (pure) | 249 | 48.63% | 250 | 0.8024 | 1.0968 |
| Two-root B10 + B10 | 247 | 48.24% | 248 | 0.8042 | 1.1099 |
| Greedy, bridge dropped | 244 | 47.66% | 245 | 0.7883 | 1.1333 |
| B16, bridge dropped | 251 | 49.02% | 252 | 0.8052 | 1.1019 |
| Augmented B16 | 209 | 40.82% | 209 | 0.7675 | 1.3103 |
| Align v5 | 253 | 49.41% | 254 | 0.8128 | 1.0135 |
| RDKit v3 | 275 | 53.71% | 276 | 0.8198 | 0.9310 |
| SMILES-only v3 | 259 | 50.59% | 260 | 0.8212 | 0.9260 |
| Shuffled prompts | 244 | 47.66% | 244 | 0.8120 | 1.0114 |
| Candidate only | 251 | 49.02% | 252 | 0.8139 | 1.0487 |
| Stereo masked | 261 | 50.98% | 262 | 0.8167 | 0.9816 |
| Composition masked | 264 | 51.56% | 264 | 0.8154 | 0.9562 |

Oracle@16: **369/512 (72.07%)**. The canonical bridge-on comparison
was 244 vs 244 hits for greedy and 249 vs 251 for Beam-16. This intervention
tests whether the trained decoder needs the bridge at inference, not the
effect of removing its auxiliary loss in training. The RDKit stack recovered
22 additional exact answers relative to Align alone; the SMILES-only
control recovered six. The latter had slightly higher validation Morgan.

Selection maximized Exact count, then bit Morgan, then grid order. Pure
selected canonical B16. Other tracks used the same B16 draws. The score is
`a × LM + cosine + b × consensus + d × verifier`. LM is log probability
divided by decoded length to the power 0.6. Cosine is frozen Align v5.
Consensus averages bit Morgan similarity to the other 15 draws. The
verifier is standardized per prompt over scorable draws, using an SD
floor of 0.25 and clipping to ±3. The grid comprised a ∈ {0.125, 0.25,
0.5, 1}, b ∈ {0, 0.10, 0.25}, d ∈ {0.05, 0.10, 0.15, 0.25, 0.35} for
the verifier arms; d = 0 for space. Neither diagnostic masks nor the dropped
bridge were eligible for production.

| Locked rule | a | Cosine | b | d |
| --- | ---: | ---: | ---: | ---: |
| Align v5 | 0.5 | 1.0 | 0.0 | 0.0 |
| RDKit v3 | 0.5 | 1.0 | 0.1 | 0.1 |
| SMILES-only v3 | 0.5 | 1.0 | 0.25 | 0.05 |

**Verifier diagnostics.** The mask and shuffle rows above retain the full
RDKit fusion coefficients. For comparison, ranking on the verifier signal
alone, with no LM, consensus or cosine term, gives:

| Standalone signal | Exact n | Exact | Bit Morgan |
| --- | ---: | ---: | ---: |
| SMILES-only v3 | 59 | 11.52% | 0.6517 |
| RDKit v3 | 99 | 19.34% | 0.6786 |
| Shuffled prompts | 34 | 6.64% | 0.6170 |
| Candidate only | 39 | 7.62% | 0.6198 |
| Stereo masked | 70 | 13.67% | 0.6622 |
| Composition masked | 62 | 12.11% | 0.6581 |

The v2 suffix used by the inherited collator and score kernels names
the input layout. Both v3 arms are fresh Large models. The v3 joint
512-token limit led to prompt-level abstention rather than truncation:
153/3,300 ChEBI and 39/583 PCDes prompts had no verifier contribution.
These prompts remain in every reported denominator.

## Locked outcomes

Exact uses strict RDKit canonical isomeric SMILES. InChI agreement is
reported separately. BLEU-4 uses character n-grams. Bit Morgan uses radius
2 and 2,048 bits; sparse Morgan uses counts. Invalid draws are misses.
Sparse Morgan and FCD are evaluated on valid outputs. Novelty uses unique
valid outputs relative to M0 train_no_leak; union novelty also includes
the Broad paired molecules. Oracle@16 is a candidate availability measure,
not accuracy of a deployable ranking rule.

### ChEBI-20 · ≤256

Canonical B16 Oracle: 2,351/3,273 (71.83%).

| Decoder | Exact | InChI | BLEU-4 | MACCS | RDK | Bit Morgan | Sparse Morgan | FCD ↓ | Valid | Unique | Novel | Union novel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 1,585 (48.43%) | 1,600 (48.88%) | 0.8607 | 0.9261 | 0.8617 | 0.7904 | 0.8044 | 0.2801 | 100.00% | 98.44% | 87.24% | 86.10% |
| Canonical B10 | 1,623 (49.59%) | 1,637 (50.02%) | 0.8765 | 0.9333 | 0.8737 | 0.8079 | 0.8216 | 0.2440 | 100.00% | 98.32% | 85.67% | 84.31% |
| Canonical B16 (pure) | 1,622 (49.56%) | 1,636 (49.98%) | 0.8784 | 0.9336 | 0.8739 | 0.8089 | 0.8225 | 0.2408 | 100.00% | 98.29% | 85.58% | 84.18% |
| Augmented B16 | 1,361 (41.58%) | 1,376 (42.04%) | 0.8444 | 0.9279 | 0.8566 | 0.7827 | 0.7995 | 0.2728 | 100.00% | 99.02% | 93.43% | 92.29% |
| Two-root B10 + B10 | 1,619 (49.47%) | 1,633 (49.89%) | 0.8714 | 0.9324 | 0.8734 | 0.8075 | 0.8210 | 0.2478 | 100.00% | 98.44% | 85.79% | 84.33% |
| Align v5 | 1,671 (51.05%) | 1,687 (51.54%) | 0.8957 | 0.9422 | 0.8869 | 0.8274 | 0.8401 | 0.2009 | 100.00% | 98.50% | 85.33% | 84.18% |
| SMILES-only v3 | 1,700 (51.94%) | 1,716 (52.43%) | 0.9010 | 0.9455 | 0.8935 | 0.8355 | 0.8473 | 0.1830 | 100.00% | 98.59% | 85.34% | 83.98% |
| RDKit v3 | 1,791 (54.72%) | 1,808 (55.24%) | 0.9025 | 0.9454 | 0.8954 | 0.8384 | 0.8496 | 0.1814 | 100.00% | 98.87% | 87.18% | 86.06% |

### ChEBI-20 · full RDKit

Canonical B16 Oracle: 2,351/3,300 (71.24%).

| Decoder | Exact | InChI | BLEU-4 | MACCS | RDK | Bit Morgan | Sparse Morgan | FCD ↓ | Valid | Unique | Novel | Union novel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 1,585 (48.03%) | 1,600 (48.48%) | 0.8492 | 0.9259 | 0.8615 | 0.7890 | 0.8031 | 0.2778 | 100.00% | 98.36% | 87.09% | 85.95% |
| Canonical B10 | 1,623 (49.18%) | 1,637 (49.61%) | 0.8664 | 0.9332 | 0.8739 | 0.8073 | 0.8206 | 0.2434 | 100.00% | 98.15% | 85.37% | 84.01% |
| Canonical B16 (pure) | 1,622 (49.15%) | 1,636 (49.58%) | 0.8684 | 0.9336 | 0.8740 | 0.8082 | 0.8215 | 0.2401 | 100.00% | 98.12% | 85.27% | 83.88% |
| Augmented B16 | 1,361 (41.24%) | 1,376 (41.70%) | 0.8201 | 0.9273 | 0.8556 | 0.7806 | 0.7970 | 0.2823 | 100.00% | 99.00% | 93.45% | 92.32% |
| Two-root B10 + B10 | 1,619 (49.06%) | 1,633 (49.48%) | 0.8611 | 0.9324 | 0.8735 | 0.8068 | 0.8200 | 0.2467 | 100.00% | 98.27% | 85.48% | 84.03% |
| Align v5 | 1,671 (50.64%) | 1,687 (51.12%) | 0.8842 | 0.9421 | 0.8869 | 0.8265 | 0.8390 | 0.2010 | 100.00% | 98.42% | 85.07% | 83.93% |
| SMILES-only v3 | 1,700 (51.52%) | 1,716 (52.00%) | 0.8895 | 0.9453 | 0.8935 | 0.8345 | 0.8460 | 0.1836 | 100.00% | 98.45% | 85.07% | 83.72% |
| RDKit v3 | 1,791 (54.27%) | 1,808 (54.79%) | 0.8910 | 0.9453 | 0.8954 | 0.8376 | 0.8484 | 0.1814 | 100.00% | 98.79% | 86.87% | 85.77% |

### PCDes · 583

Canonical B16 Oracle: 116/583 (19.90%).

| Decoder | Exact | InChI | BLEU-4 | MACCS | RDK | Bit Morgan | Sparse Morgan | FCD ↓ | Valid | Unique | Novel | Union novel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 63 (10.81%) | 65 (11.15%) | 0.4099 | 0.6688 | 0.5463 | 0.4135 | 0.4174 | 4.2108 | 100.00% | 90.74% | 85.44% | 77.13% |
| Canonical B10 | 68 (11.66%) | 70 (12.01%) | 0.5221 | 0.6860 | 0.5741 | 0.4478 | 0.4527 | 4.2209 | 100.00% | 90.57% | 81.06% | 71.02% |
| Canonical B16 (pure) | 68 (11.66%) | 70 (12.01%) | 0.5233 | 0.6864 | 0.5752 | 0.4459 | 0.4512 | 4.2358 | 100.00% | 90.74% | 80.72% | 70.70% |
| Augmented B16 | 69 (11.84%) | 70 (12.01%) | 0.4480 | 0.6585 | 0.5284 | 0.4035 | 0.4101 | 5.0734 | 100.00% | 93.65% | 91.03% | 85.90% |
| Two-root B10 + B10 | 70 (12.01%) | 72 (12.35%) | 0.5228 | 0.6843 | 0.5755 | 0.4513 | 0.4558 | 4.1538 | 100.00% | 91.42% | 81.05% | 70.36% |
| Align v5 | 72 (12.35%) | 74 (12.69%) | 0.5533 | 0.6951 | 0.5856 | 0.4534 | 0.4599 | 4.0674 | 100.00% | 92.28% | 83.64% | 73.05% |
| SMILES-only v3 | 69 (11.84%) | 71 (12.18%) | 0.5400 | 0.6963 | 0.5865 | 0.4460 | 0.4534 | 3.9848 | 100.00% | 93.48% | 84.22% | 73.94% |
| RDKit v3 | 68 (11.66%) | 70 (12.01%) | 0.5351 | 0.6929 | 0.5810 | 0.4423 | 0.4514 | 4.0085 | 100.00% | 93.31% | 85.48% | 75.55% |

### PCDes · strict 570

Canonical B16 Oracle: 116/570 (20.35%).

| Decoder | Exact | InChI | BLEU-4 | MACCS | RDK | Bit Morgan | Sparse Morgan | FCD ↓ | Valid | Unique | Novel | Union novel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical greedy | 63 (11.05%) | 65 (11.40%) | 0.4063 | 0.6686 | 0.5456 | 0.4148 | 0.4193 | 4.2660 | 100.00% | 90.53% | 85.47% | 77.13% |
| Canonical B10 | 68 (11.93%) | 70 (12.28%) | 0.5204 | 0.6861 | 0.5740 | 0.4493 | 0.4548 | 4.2731 | 100.00% | 90.53% | 81.20% | 71.32% |
| Canonical B16 (pure) | 68 (11.93%) | 70 (12.28%) | 0.5217 | 0.6865 | 0.5752 | 0.4473 | 0.4533 | 4.2854 | 100.00% | 90.70% | 80.85% | 70.99% |
| Augmented B16 | 69 (12.11%) | 70 (12.28%) | 0.4486 | 0.6584 | 0.5297 | 0.4054 | 0.4115 | 5.1679 | 100.00% | 93.51% | 90.81% | 85.55% |
| Two-root B10 + B10 | 70 (12.28%) | 72 (12.63%) | 0.5264 | 0.6842 | 0.5752 | 0.4529 | 0.4582 | 4.1661 | 100.00% | 91.40% | 81.19% | 70.63% |
| Align v5 | 72 (12.63%) | 74 (12.98%) | 0.5536 | 0.6954 | 0.5856 | 0.4546 | 0.4616 | 4.0970 | 100.00% | 92.28% | 83.65% | 73.19% |
| SMILES-only v3 | 69 (12.11%) | 71 (12.46%) | 0.5401 | 0.6964 | 0.5865 | 0.4473 | 0.4553 | 4.0335 | 100.00% | 93.51% | 84.24% | 73.92% |
| RDKit v3 | 68 (11.93%) | 70 (12.28%) | 0.5336 | 0.6932 | 0.5814 | 0.4440 | 0.4533 | 4.0713 | 100.00% | 93.16% | 85.69% | 75.52% |

All 3,300 ChEBI captions were decoded natively with a 384-position
limit. The 27 beyond the historical subset contributed no additional
canonical Exact hits, even at Oracle@16. Raw B10 beat B16 by one hit
on test; this did not change the val-selected pure rule. The two PCDes
denominators are nested subsets of a single 583-prompt trace. The strict
subset is not a second independent experiment.

## Paired historical comparisons

Every comparison below uses matched row order, confirmed prompt digests
and archived hit counts. Differences are M9-2 minus the indicated baseline
in percentage points. The interval is the 2.5th to 97.5th percentile over
10,000 paired normalized-caption cluster resamples (seed 42). The p-value
is the two-sided exact binomial McNemar test on discordant rows. These
are descriptive comparisons, not adjusted for multiple testing.

### ChEBI · 3,273 observed pairs

| M9-2 | Archive (hits) | Rescues | Regressions | Δ Exact | 95% CI | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RDKit v3 | M7-2 single (1126) | 769 | 104 | +20.32 | [+18.70, +22.00] | 4.375e-126 |
| Align v5 | M7-2 single (1126) | 699 | 154 | +16.65 | [+14.97, +18.33] | 1.294e-83 |
| Pure B16 | M7-2 single (1126) | 659 | 163 | +15.15 | [+13.47, +16.80] | 2.053e-71 |
| SMILES-only v3 | M7-2 single (1126) | 724 | 150 | +17.54 | [+15.86, +19.22] | 7.436e-91 |
| RDKit v3 | M7-2 dual (1145) | 750 | 104 | +19.74 | [+18.12, +21.36] | 2.013e-121 |
| Align v5 | M7-2 dual (1145) | 677 | 151 | +16.07 | [+14.42, +17.72] | 3.216e-80 |
| Pure B16 | M7-2 dual (1145) | 636 | 159 | +14.57 | [+12.99, +16.22] | 2.667e-68 |
| SMILES-only v3 | M7-2 dual (1145) | 708 | 153 | +16.96 | [+15.28, +18.64] | 5.33e-86 |
| RDKit v3 | M8-1 (1095) | 803 | 107 | +21.26 | [+19.62, +22.95] | 1.367e-132 |
| Align v5 | M8-1 (1095) | 699 | 123 | +17.60 | [+15.98, +19.22] | 1.606e-98 |
| Pure B16 | M8-1 (1095) | 662 | 135 | +16.10 | [+14.51, +17.72] | 3.264e-84 |
| SMILES-only v3 | M8-1 (1095) | 726 | 121 | +18.48 | [+16.86, +20.10] | 7.252e-106 |
| RDKit v3 | M8-2 B10 (1068) | 804 | 81 | +22.09 | [+20.47, +23.74] | 1.715e-150 |
| Align v5 | M8-2 B10 (1068) | 702 | 99 | +18.42 | [+16.83, +20.01] | 9.689e-113 |
| Pure B16 | M8-2 B10 (1068) | 658 | 104 | +16.93 | [+15.37, +18.52] | 3.163e-99 |
| SMILES-only v3 | M8-2 B10 (1068) | 730 | 98 | +19.31 | [+17.72, +20.93] | 3.207e-120 |
| RDKit v3 | M8-2 multi-root (1078) | 797 | 84 | +21.78 | [+20.13, +23.43] | 1.675e-146 |
| Align v5 | M8-2 multi-root (1078) | 695 | 102 | +18.12 | [+16.53, +19.71] | 3.023e-109 |
| Pure B16 | M8-2 multi-root (1078) | 647 | 103 | +16.62 | [+15.06, +18.21] | 3.535e-97 |
| SMILES-only v3 | M8-2 multi-root (1078) | 723 | 101 | +19.00 | [+17.42, +20.62] | 1.188e-116 |
| RDKit v3 | M8-2 RDKit (1146) | 745 | 100 | +19.71 | [+18.12, +21.33] | 1.144e-122 |
| Align v5 | M8-2 RDKit (1146) | 676 | 151 | +16.04 | [+14.42, +17.72] | 5.261e-80 |
| Pure B16 | M8-2 RDKit (1146) | 639 | 163 | +14.54 | [+12.89, +16.19] | 2.468e-67 |
| SMILES-only v3 | M8-2 RDKit (1146) | 702 | 148 | +16.93 | [+15.25, +18.61] | 5.804e-87 |

### ChEBI · 3,300 observed pairs

| M9-2 | Archive (hits) | Rescues | Regressions | Δ Exact | 95% CI | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RDKit v3 | M8-2 B10 (1068) | 804 | 81 | +21.91 | [+20.30, +23.52] | 1.715e-150 |
| Align v5 | M8-2 B10 (1068) | 702 | 99 | +18.27 | [+16.73, +19.85] | 9.689e-113 |
| Pure B16 | M8-2 B10 (1068) | 658 | 104 | +16.79 | [+15.24, +18.33] | 3.163e-99 |
| SMILES-only v3 | M8-2 B10 (1068) | 730 | 98 | +19.15 | [+17.58, +20.76] | 3.207e-120 |
| RDKit v3 | M8-2 multi-root (1078) | 797 | 84 | +21.61 | [+20.00, +23.21] | 1.675e-146 |
| Align v5 | M8-2 multi-root (1078) | 695 | 102 | +17.97 | [+16.42, +19.58] | 3.023e-109 |
| Pure B16 | M8-2 multi-root (1078) | 647 | 103 | +16.48 | [+15.00, +18.00] | 3.535e-97 |
| SMILES-only v3 | M8-2 multi-root (1078) | 723 | 101 | +18.85 | [+17.27, +20.42] | 1.188e-116 |
| RDKit v3 | M8-2 RDKit (1146) | 745 | 100 | +19.55 | [+17.94, +21.15] | 1.144e-122 |
| Align v5 | M8-2 RDKit (1146) | 676 | 151 | +15.91 | [+14.30, +17.52] | 5.261e-80 |
| Pure B16 | M8-2 RDKit (1146) | 639 | 163 | +14.42 | [+12.82, +16.03] | 2.468e-67 |
| SMILES-only v3 | M8-2 RDKit (1146) | 702 | 148 | +16.79 | [+15.15, +18.39] | 5.804e-87 |

Only M8-2 has all 3,300 historical predictions. The JSON field
`blank_padded_sensitivity` records a separate sensitivity analysis for M7-2
and M8-1 treating 27 missing predictions as misses. That is not a measured
3,300-pair comparison. The primary 3,273-row comparison with M8-2 RDKit
also gives Δ bit Morgan +0.1028 (95% CI +0.0947 to +0.1112).

## Hand-written probes

Five of eight were solved by pure generation and six by each reranking
track. All eight targets were present in the canonical Beam-16 bank.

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

Both reranking approaches corrected the one-carbon-short palmitic acid
prediction. The β-lactam probe returned a five-membered ring instead of
the requested four-membered ring. Caffeine was also missed.

## Retrieval (frozen v5; not generation)

The two directions rank the entire corresponding panel. These diagnostic
values never serve as labels or checkpoint selection scores.

| Panel | Direction | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: | ---: |
| ChEBI · 3,273 | t2m | 78.95% | 95.60% | 97.46% |
| ChEBI · 3,273 | m2t | 77.85% | 95.69% | 97.65% |
| PCDes · 570 | t2m | 45.96% | 68.77% | 75.44% |
| PCDes · 570 | m2t | 46.49% | 70.00% | 76.49% |

## Interpretation

The 645 additional ChEBI hits over the M8-2 RDKit stack compare complete
systems. More training pairs, different representations, a new Deep
curriculum and new verifier weights changed together. The comparison
cannot isolate the causal effect of scale, cooldown or the bridge.
Moreover, in-domain gains from the verifier did not transfer to PCDes
Exact. No track was reselected on the external data.
