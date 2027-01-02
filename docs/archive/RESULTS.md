# Text-guided molecule generation · ChEBI-20 and PCDes

## M10-Pilot · Validation-Only Falsification

**Keep M9-2. Neither proposal met its preregistered thresholds.** The
frozen stack replayed at 274/512 under FP16 and **275/512** under the
authorized historical BF16/TF32 setting (Raw 249, Oracle 369, dropped 251).
All new training, generation and interventions used FP16 AMP without TF32.

**A: No-Go.** Trained on 4,096 matched natural OOF groups, Uniform and AlignNear
reached 222 and 230 strict hits on the fixed validation bank. The primary
AlignNear arm regenerated 233/512, with 364/512 Oracle@16 and 100% validity.
Holding proposals fixed, removing the EOS correction improved hits to 254
(11 rescues vs 32 regressions with the head; −4.10 pp, paired 95% CI
−6.64 to −1.76, exact p=.00191). Shuffling prompts only for EOS scoring
dropped hits to 204. Text sensitivity did not yield better selection.
Retention NLL was .319242 vs .319421; live generation took 98.68 s
(192.73 ms/prompt amortized, 9.10 GiB peak allocation).

**B: Gate 1 No-Go.** True-plan greedy reached 123/256 versus null 116
and same-length shuffle 111 (+7 and +12; both needed +13). No Gate 2
training, head-to-head comparison or test evaluation. See the
[paired validation report](M10_PILOT_REPORT.md).

## M9-3 · Supervised PCDes (Table 2)

The [supervised protocol](M9_3_RUN.md) preserves the Broad test firewall.
It is a separate model from the **54.72% ChEBI-20** generator. The
preregistered final EMA passed the retention guard. All supervised
test policies were locked on the same validation subset.

| Official non-wildcard rows (2,998) | Strict Exact | InChI | Bit Morgan | FCD |
|---|---:|---:|---:|---:|
| Canon B16 | 920 | 934 | .6291 | .5627 |
| Pure two-root | 931 | 946 | .6299 | .5831 |
| Align-PCDes | 934 | 952 | .6379 | .4765 |
| SMILES-only | 944 | 961 | .6413 | .5073 |
| RDKit | 934 | 952 | .6377 | .4773 |

Supervised text-to-molecule R@1 increased from 60.24% to 63.98%;
molecule-to-text R@1 increased from 58.87% to 60.77%. The highest
observed Exact was 31.49% (31.47% over all 3,000 lines). RDKit versus
SMILES-only: −0.33 pp, 95% CI −1.00 to +0.33, p = .387. The validation
leader, Align-PCDes, reached 83/570 against 72/570 for the archived
Align-v5 zero-shot model (+1.93 pp, 95% CI 0.00 to +3.93, p = .080).
The [complete tables](M9_3_METRICS.md) distinguish 2,998 non-wildcard
lines, 2,997 sanitized structures and 2,980 natively encodable targets.

## M9-2 · Native-384 generation

The [preregistered run](M9_2_RUN.md) retained the strict Broad firewall
and admitted 5,698 additional ChEBI rows for Deep under a full-InChIKey
rule. On 3,273 ChEBI prompts the validation-selected raw B16, Align v5 and
RDKit v3 tracks achieved 1,622, 1,671 and 1,791 exact matches respectively.

| Panel | v3 Exact | v3 InChI | v3 bit Morgan | v3 FCD | Align-only Exact |
|---|---:|---:|---:|---:|---:|
| ChEBI ≤256 | 1,791/3,273 | 1,808/3,273 | .8384 | .1814 | 1,671/3,273 |
| ChEBI full | 1,791/3,300 | 1,808/3,300 | .8376 | .1814 | 1,671/3,300 |
| PCDes | 68/583 | 70/583 | .4423 | 4.0085 | 72/583 |
| PCDes strict | 68/570 | 70/570 | .4440 | 4.0713 | 72/570 |

Against M8-2 RDKit, v3 rescued 745 and lost 100 of the same 3,273 rows
(+19.71 pp, paired 95% CI +18.12 to +21.33; exact McNemar p = 1.14e−122).
All 27 additional ChEBI prompts were decoded, none exactly. Across eight
hand-written probes the raw and reranked tracks solved five and six,
respectively. Validation showed no Exact gain from the bridge at inference.
The changes in training data, encoder, decoder and curriculum preclude
assigning the cross-generation gain to any one component. See the
[full ledger](M9_2_METRICS.md). Historical exposure: `test_previously_seen: true`.

## M9-1 · Representation learning

The [M9-1 audit](M9_1_RUN.md) retained 1,075,000 text–molecule pairs
and 1,050,375 distinct training InChIKeys. Natural descriptions account for
55.35% of pairs. The vocabulary was fitted on training structures alone.
All 16,868 retained structures with 201–384 SELFIES tokens, including boundary
tokens, participate in training. The protected identity set includes all
3,301 archived ChEBI validation rows, not a nominal 3,300-row subset.

| Audit | Paired | Unlabeled |
|:--|--:|--:|
| Full InChIKey overlap | 0 | 0 |
| Connectivity-block overlap | 0 | 0 |
| Known CID overlap | 0 | 0 |

The canonical 256-token panels retain the M7-2 denominators of 3,274
validation and 3,273 test rows. Native 384-token panels contain 3,289 and
3,290, respectively. Token coverage exceeds 99.99% in both; six rows on
each panel contain an unknown token. They are not removed from scoring.

### PerceiverChemVAE-XL reconstruction

The epoch-10 EMA reconstructed **3,190 of 3,290 ChEBI test structures**
at the native 384-token limit. All 2,048 latent coordinates were active.
The input is the reference molecule, not a caption. Novelty is measured
against the 1,050,375 training structures; it does not measure the discovery
of new molecules. All five panels had zero truncations.

| Panel | Exact / total | Exact | Valid | Unique | Novel | MACCS | RDK | Morgan | FCD ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ChEBI validation ≤256 | 3,180 / 3,274 | 97.13% | 99.97% | 99.85% | 99.79% | 0.9960 | 0.9925 | 0.9902 | 0.00795 |
| ChEBI validation ≤384 | 3,181 / 3,289 | 96.72% | 99.97% | 99.82% | 99.76% | 0.9958 | 0.9920 | 0.9885 | 0.00829 |
| ChEBI test ≤256 | 3,190 / 3,273 | 97.46% | 100% | 99.82% | 99.76% | 0.9964 | 0.9913 | 0.9902 | 0.00734 |
| ChEBI test ≤384 | 3,190 / 3,290 | 96.96% | 100% | 99.82% | 99.73% | 0.9962 | 0.9907 | 0.9882 | 0.00829 |
| PCDes strict | 548 / 570 | 96.14% | 100% | 100% | 100% | 0.9973 | 0.9932 | 0.9907 | 0.05938 |

The larger context admitted 15 additional validation and 17 additional
test structures. The exact counts rose by one and zero, respectively.
The aggregate rates therefore do not establish reliable reconstruction
of long molecules. Both validation panels had one invalid reconstruction.

### BiomedBERT-large Align v5 retrieval

The selection criterion was the mean of the two validation-384 R@1
values, evaluated before rounding. Hard-negative epoch 20 scored **78.56%**.
Each query ranks all candidates in its panel. Both PCDes panels were
excluded from M9 training and selection. The strict panel uses the
corresponding 570 embeddings from the 583-way evaluation and reranks
them against one another.

| Panel | Candidates | Text → molecule R@1 / 5 / 10 (%) | Molecule → text R@1 / 5 / 10 (%) |
|:--|--:|--:|--:|
| ChEBI validation ≤256 | 3,274 | 79.54 / 95.24 / 96.92 | 77.79 / 95.05 / 97.07 |
| ChEBI validation ≤384 | 3,289 | 79.39 / 95.23 / 96.93 | 77.74 / 95.04 / 97.08 |
| ChEBI test ≤256 | 3,273 | 78.95 / 95.60 / 97.46 | 77.85 / 95.66 / 97.65 |
| ChEBI test ≤384 | 3,290 | 78.97 / 95.62 / 97.48 | 77.84 / 95.65 / 97.66 |
| PCDes paired-disjoint | 583 | 45.63 / 68.44 / 75.30 | 45.97 / 69.64 / 75.99 |
| PCDes strict | 570 | 45.96 / 68.77 / 75.44 | 46.49 / 70.00 / 76.49 |

On identical candidate panels, v5 improved both retrieval directions
relative to M7-2 v4. Changes are percentage points against the published
v4 percentages. The two columns in each pair are text → molecule and
molecule → text, respectively.

| Panel | v4 R@1 (%) | v5 R@1 (%) | Change (pp) |
|:--|--:|--:|--:|
| ChEBI test ≤256 | 70.82 / 71.40 | 78.95 / 77.85 | +8.13 / +6.45 |
| PCDes 583 | 37.22 / 40.48 | 45.63 / 45.97 | +8.41 / +5.49 |
| PCDes 570 | 37.37 / 41.05 | 45.96 / 46.49 | +8.59 / +5.44 |

The training corpus, exclusion rules, VAE and text encoder all changed.
The comparison does not isolate the contribution of any single change.
PCDes is zero-shot for these models, not a previously unreported benchmark.
Neither reconstruction nor retrieval is a text-to-SMILES generation score.

## M8-2 · Dual-space generation

**The generator used its learned molecular memory, but none of the
preference-updated checkpoints beat its initialization.** Validation
selected canonical SFT Beam-10 for production. It recovered 1,068 of
3,273 ChEBI structures, five fewer than the M8-1 pure rule. The separate
RDKit verifier recovered 1,146, one more than the M7-2 RDKit ensemble.
Neither difference establishes an Exact improvement.

[Run record and checkpoint selection](M8_2_RUN.md#a800-run-record--31-december-2026) ·
[Complete metric tables](M8_2_METRICS.md) ·
[Paired comparisons](M8_2_METRICS.md#paired-inference)

### Training and validation

The two training pools contained 26,174 length-eligible clean ChEBI
rows and 280,000 audited external pairs. Neither pool shared a protected
InChIKey with validation, test, PCDes or retention. Enumeration yielded
309,252 and 837,340 alternate spellings, respectively. The decoder
learned both spelling modes, while the teacher always encoded the
canonical reference and only when it fit the frozen 256-token VAE.

Two folds produced 52,334 preferences for 26,173 prompts. Cross-fitting
applied only to Deep updates: the shared Broad parent had seen both
halves. Of the negatives, 52,307 came from Beam-16 and 27 from typed
edits. The six preference-updated checkpoints scored **53, 49, 47, 52,
55 and 56** on canonical greedy val_256, below **75** at step zero.
All six passed the retention NLL guard. The RPO export therefore contains
the SFT model, not the final updated policy. Its matching validation and
test scores are a consequence of selection, not independent replication.

| val_512 decision or diagnostic | SFT Exact | Selected RPO Exact | SFT bit Morgan |
|:--|--:|--:|--:|
| Canonical greedy, bridge enabled | 165 | 165 | .69321 |
| Canonical greedy, bridge dropped | 153 | — | .68713 |
| **Canonical B10, production** | **177** | **177** | **.72832** |
| Canonical B16, bridge enabled | 177 | 177 | .72812 |
| Canonical B16, bridge dropped | 170 | — | .72390 |
| Augmented B16 | 138 | 138 | .66923 |
| Multi-root, canonical B10 + augmented B10 | 175 | 175 | .72497 |
| Length-scaled multi-root, diagnostic only | 155 | 155 | .71373 |
| Canonical B16 + frozen cosine | 186 | 186 | .74175 |
| Canonical B16 + frozen RDKit verifier | 186 | 186 | .73714 |
| Canonical Oracle@16 | 316 | 316 | .84648 |

The null-slot ablation cost 12 greedy hits and seven B16 hits. It tests
reliance on the trained bridge, not the causal effect of anchor training.
Likewise the spelling comparison does not isolate the training benefit
of enumeration. B10 beat B16 on the Morgan tie-break. Graph probability
marginalization finished two hits behind B10. Neither diagnostic nor
oracle was eligible to replace a selected rule.

### One sealed evaluation

The SHA-256 lock
`d209de2be316d2ba3279392b94dc0d2da8ad594b345f2398d7e4244277747514`
was written before the held-out invocation. Counts below require matching
canonical isomeric SMILES. InChI counts are separate. All three locked
rules produced valid molecules for all 3,300 ChEBI prompts.
`test_previously_seen: true` reflects earlier use of the benchmarks.

| Rule | Exact / 3,273 | Exact / 3,300 | InChI on both | Morgan 3,273 / 3,300 | FCD 3,273 / 3,300 |
|:--|--:|--:|--:|--:|--:|
| Pure B10 | 1,068 (32.63%) | 1,068 (32.36%) | 1,082 | .71542 / .71438 | .36462 / .36270 |
| Dual-space B16 | 1,056 (32.26%) | 1,056 (32.00%) | 1,069 | .72623 / .72516 | .32100 / .32012 |
| Optional RDKit B16 | 1,146 (35.01%) | 1,146 (34.73%) | 1,160 | .73559 / .73445 | .29097 / .29092 |

The canonical B16 bank contained 1,949 exact structures on both panels.
On 3,273 rows, greedy, raw B16, augmented B16 and multi-root recovered
1,012, 1,068, 832 and 1,078 respectively. Multi-root's ten-hit advantage
over B10 on test does not change the validation choice. Cosine ranking
improved Morgan and FCD relative to raw B16 but lost 12 exact matches.

Extending the length screen recovered 17 references (3,273 → 3,290).
The generator decoded **all 3,300** descriptions regardless of reference
eligibility. The extra 27 contributed no Exact hits but had mean bit
Morgan .58810 under B10. Historical baselines instead have 27 blank
predictions at the original indices, so the full-panel comparison also
measures coverage.

### Matched uncertainty and transfer

Deltas are percentage points on 3,273 ordered pairs. Intervals use 10,000
normalized-caption cluster bootstrap draws. The p-values are two-sided
exact McNemar tests, unadjusted for multiple comparisons. They do not
quantify between-seed variation.

| M8-2 minus archive | Wins / losses | Δ Exact [95% CI] | p |
|:--|--:|--:|--:|
| Greedy − M7-2 greedy | 255 / 278 | −0.703 [−2.078, +0.642] | .340635 |
| Greedy − M8-1 tiered greedy | 251 / 287 | −1.100 [−2.475, +0.275] | .131233 |
| B16 − M7-2 B16 | 273 / 275 | −0.061 [−1.467, +1.314] | .965932 |
| B10 − M8-1 tiered B10 | 270 / 275 | −0.153 [−1.528, +1.222] | .863976 |
| Dual-space − M7-2 control | 244 / 281 | −1.130 [−2.475, +0.244] | .116058 |
| Dual-space − M8-1 exact-only space | 249 / 288 | −1.192 [−2.566, +0.183] | .100953 |
| RDKit − M7-2 single RDKit | 270 / 250 | +0.611 [−0.733, +1.986] | .404752 |
| RDKit − M7-2 dual RDKit | 248 / 247 | +0.031 [−1.314, +1.375] | 1 |

The verifier's bit Morgan difference from M7-2 single RDKit was
+0.00779 [+0.00058, +0.01504], versus +0.00066 [−0.00648, +0.00778] against
dual RDKit. The latter comparison illustrates why a one-hit lead should
not be interpreted as a new performance threshold.

Each locked rule solved **5/8 probes**: fluorobenzene, 3-fluoropyridine,
aspirin, methyl beta-D-glucoside and palmitic acid. L-serine, beta-lactam
and caffeine were absent from canonical B16. Multi-root added L-serine
(6/8). No rule was retuned for PCDes:

| Locked rule | Exact / 583 | Exact / 570 | Strict bit Morgan | Strict FCD |
|:--|--:|--:|--:|--:|
| Pure B10 | 29 (4.97%) | 29 (5.09%) | .41143 | 4.27159 |
| Dual-space | 31 (5.32%) | 31 (5.44%) | .41399 | 4.17888 |
| Optional RDKit | 32 (5.49%) | 32 (5.61%) | .41203 | 4.09626 |

Oracle@16 recovered 83/583 and 82/570. The highest PCDes hit count
among the prespecified ablations, 33 on both panels for augmented B16,
did not authorize reselection. The frozen v4 text-to-molecule R@1/5/10
was 37.37/65.44/74.74% on the strict subset.

## M8-1 · Matched policy optimization

**The 35% pure-generation target was not reached.** Tiered GRPO activated
more prompt groups than binary Exact (31.90% versus 17.49%), but the
increase in within-group reward variation did not translate into a clear
Exact advantage. [Full metrics, 98 paired comparisons and file digests](M8_1_METRICS.md).

The [protocol and recovery guide](M8_1_RUN.md) separates two questions:
whether GRPO improves pure greedy and raw beam decoding over SFT, and
whether a tiered reward improves those same endpoints over binary Exact.
The clean SFT reference on the first 256 validation rows recovered 77
structures (30.08%, bit Morgan .6767); its Retention R token NLL was
.29062. This fixes the admissibility threshold at .44062 before training.
Neither training reward nor Oracle@16 selects a checkpoint. The initial
tiered pilot lost nine validation hits by step 300 (−3.52 percentage
points), crossing the restart threshold. Both arms use one fifth of the
pilot learning rates, with the same KL coefficient. The pilot is excluded
from the comparison.

### Validation lock

Strict isomeric Exact counts out of 512; the value after the slash is
bit Morgan. Beam widths were decoded independently. Space applies only
the frozen v4 cosine and the normalized language-model score to Beam-16.
Oracle@16 requires the reference and is never a decision rule.

| Generator | Greedy | Beam-5 | Beam-10 | Beam-16 | Space | Oracle@16 |
|:--|--:|--:|--:|--:|--:|--:|
| M7-2 SFT | 165 / .6981 | 169 / .7209 | 170 / .7219 | 170 / .7219 | 182 / .7382 | 309 |
| Exact-only | 170 / .6939 | 171 / .7090 | 171 / .7083 | 172 / .7100 | **185 / .7306** | 311 |
| Tiered | 172 / .6989 | 172 / .7179 | **173 / .7193** | 173 / .7191 | 181 / .7272 | 305 |

The pure choice was **tiered Beam-10** (33.79%); Morgan broke its tie
with Beam-16. The overall choice was **exact-only + space** (36.13%).
The validation LM coefficients were .25, .50 and .25 in table order;
the cosine coefficient was 1. There was no verifier or ensemble.
The SHA-256 lock
`1c2df4233e99c2535aa102a53bf990fe830398bc9d9b86f02dd47c14bf6052ba`
was sealed at 04:54:55 UTC on 2026-12-31 and verified before held-out
scoring. The evaluation uses `test_previously_seen: true`. Strict Exact
compares canonical isomeric SMILES; InChI agreement is reported separately.

### Locked evaluation and matched ablations

| Rule | Exact / 3,273 | Exact / 3,300 | InChI hits | Bit Morgan¹ | FCD¹ | Probes / 8 | PCDes 583 / 570² |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SFT greedy | 1,035 (31.62%) | 1,035 (31.36%) | 1,044 | .6921 | .4766 | 6 | 28 / 28 |
| Exact-only greedy | 1,043 (31.87%) | 1,043 (31.61%) | 1,051 | .6916 | .4688 | 6 | 26 / 26 |
| Tiered greedy | 1,048 (32.02%) | 1,048 (31.76%) | 1,058 | .6930 | .4674 | 5 | 24 / 24 |
| SFT Beam-16 | 1,070 (32.69%) | 1,070 (32.42%) | 1,077 | .7125 | .3942 | 6 | 28 / 28 |
| Exact-only Beam-16 | 1,067 (32.60%) | 1,067 (32.33%) | 1,074 | .7095 | .3979 | 7 | 27 / 27 |
| Tiered Beam-16 | 1,072 (32.75%) | 1,072 (32.48%) | 1,081 | .7107 | .4040 | 6 | 24 / 24 |
| **Pure lock: tiered Beam-10** | **1,073 (32.78%)** | **1,073 (32.52%)** | 1,082 | .7108 | .4051 | 5 | 24 / 24 |
| **Overall lock: exact-only + space** | **1,095 (33.46%)** | **1,095 (33.18%)** | 1,103 | .7232 | .3562 | 6 | 30 / 30 |

¹ On the 3,273-row panel. Adding 27 empty predictions lowered validity
from 100% to 99.18% for every M8 arm and left strict and InChI hit counts
unchanged. SFT values come from the verified M7-2 archive.
² Counts, not percentages. Both subsets use one PCDes trace with no retuning.

**Internalization.** Relative to SFT, tiered greedy gained 13 hits
(+0.40 pp, paired 95% CI −0.24 to +1.07, p=.2672). At matched Beam-16,
it gained two (+0.06 pp, −0.58 to +0.70, p=.9267). Oracle@16 fell
from 1,886 to 1,859 for tiered and 1,856 for exact-only. The validation
choice of Beam-10 stands even though tiered Beam-5 recovered one more
test molecule. Greedy-to-beam comparisons confound learning with search.

**Reward shaping.** Against exact-only GRPO the tiered differences were
+5, +6, +7 and +5 hits for greedy and widths 5, 10 and 16. The largest,
at Beam-10, was +0.21 pp (−0.34 to +0.79, p=.5203). All four paired
intervals include zero. This single-seed study does not establish
superiority or equivalence. The overall lock was close to the archived
M7 control (+2 hits, p=.9312) and below the single and dual RDKit rules
(−31 and −50 hits, nominal p=.0396 and .0089). These are unadjusted
two-sided exact McNemar tests; intervals use 10,000 paired prompt-cluster
resamples.

**Transfer and retention.** Both EMA selections passed the R guard
(NLL .29474 exact-only, .30235 tiered, versus .29062 SFT). This did
not ensure preserved zero-shot Exact: on strict PCDes tiered greedy and
Beam-16 each recovered 24 versus 28 for SFT. The overall lock recovered
30/570 (5.26%, Morgan .4251) versus 31 for M7 single RDKit. Each M8
Beam-16 bank covered seven of eight probe targets; only beta-lactam was
absent. The overall lock missed caffeine as well, while the pure lock
missed 3-fluoropyridine and palmitic acid in addition to beta-lactam.

## M7-2 · Removing the predicted prior

**Locked results:** single RDKit **1,126/3,273** on ChEBI; validation-preferred dual SMILES **1,117/3,273**. On strict PCDes both reached **31/570**. The separately locked dual RDKit arm recovered **1,145** ChEBI structures but was not selected for deployment.

[ChEBI and compatibility](#one-locked-chebi-20-test-evaluation) · [Paired inference](#paired-inference) · [Eight probes](#m7-2-hand-written-probes) · [PCDes](#external-transfer--pcdes) · [Recovery](#reproduction-and-verified-artifacts)

### What the M7-1 ablation established

The larger VAE reconstructed **3,134/3,274** validation molecules (95.72%, up from 88.64%), with Morgan .9841, FCD .0194 and 100% validity. On the same 3,274-way pool, the BiomedBERT full-text aligner reached **71.87 / 92.91 / 95.42%** text→molecule and **72.97 / 93.16 / 95.75%** molecule→text at ranks 1/5/10. The corresponding SciBERT v2 top-1 rates were 64.69% and 65.27%. Better reconstruction and retrieval did not guarantee better generation.

On identical prompts and **the same M7-1 weights**, substituting the learned null memory for the MLP output gained 24 greedy hits and 31 fixed Beam-10 hits. That is direct evidence that the predicted prior hurt this decoder at inference. Memorization is a plausible explanation, not an isolated causal finding. MLP training MSE fell .2831 → .2386 from epoch 40 to 80 while validation MSE changed only .4226 → .4216. The often-cited .0646 was the **Hybrid’s** Deep-40 loss after smoothing was removed, not the MLP loss.

### Validation · 512 prompts, three generators

Fixed score = .25 × length-normalized LM + v4 cosine + .10 × Morgan consensus. Prefix-8 recomputes consensus on the first eight Beam-10 slots. Beam-16 is independent. Oracle is reference-aware coverage, not a prediction. The M7-1 prior rows reuse the sealed validation banks. The archived M6-1B three-signal Beam-10 had 154 hits (T4).

| Generator | Search | Raw | Fixed | Oracle | InChI | Morgan | Sparse | FCD ↓ |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| M7-1 + MLP | Greedy | 125 | — | — | 126 | .6448 | .6659 | 1.9936 |
| | Prefix-8 | 122 | 135 | 254 | 136 | .6683 | .6931 | 1.8247 |
| | Beam-10 | 122 | 135 | 260 | 136 | .6680 | .6923 | 1.8175 |
| | Beam-16 | 122 | 135 | 269 | 136 | .6663 | .6911 | 1.8026 |
| M7-1 prior dropped | Greedy | 149 | — | — | 150 | .6609 | .6812 | 1.8943 |
| | Prefix-8 | 156 | 164 | 275 | 165 | .7112 | .7341 | 1.6160 |
| | Beam-10 | 156 | 166 | 282 | 167 | .7132 | .7365 | 1.6039 |
| | Beam-16 | 156 | 166 | 298 | 167 | .7150 | .7379 | 1.6069 |
| Clean Deep | Greedy | 165 | — | — | 165 | .6981 | .7158 | 1.7913 |
| | Prefix-8 | 170 | 177 | 298 | 177 | .7341 | .7539 | 1.4614 |
| | Beam-10 | 170 | 177 | 302 | 177 | .7348 | .7546 | 1.4235 |
| | Beam-16 | 170 | **179** | **309** | 179 | **.7362** | .7562 | 1.4391 |

The last four columns describe the fixed pick or greedy output. **Clean Deep** wins on fixed Exact rate + Morgan across the two independent widths, with Oracle@16 as first tiebreaker. Unlike the inference ablation, this comparison changes both the Deep training regime and its duration (35 vs 40 epochs).

<details><summary>Deep schedule, validation and retention</summary>

The clean run resets optimizer, cosine schedule and EMA at the frozen [Broad-8 checkpoint](M7_1_RESULTS.md). The live text tower attends through the 512-wide, eight-layer chemical decoder with 48 learned null slots. Every Deep forward receives `z_chem=None`. Each of 35 epochs uses 26,015 ChEBI pairs and 4,591 distinct rotating external rows. Text LR 2.5e−5 → 1e−6 and decoder LR 2e−4 → 5e−6, 5% warmup, batch 128, EMA .999, smoothing .03 through 29 then zero. Native A800 BF16 with TF32, 8,400 updates, no skipped updates. The fixed final EMA is exported as `best.pt`; neither validation nor R chooses an epoch. All monitored validation panels had 100% validity.

| Epoch | Exact / 256 | NLL | Morgan | MACCS | Length ratio | R exact / 256 |
|:--|--:|--:|--:|--:|--:|--:|
| 1 | 37 | .2699 | .5528 | .8107 | .9649 | — |
| 5 | 51 | .2434 | .6238 | .8437 | .9730 | — |
| 10 | 63 | .2406 | .6529 | .8532 | .9594 | 20 |
| 15 | 64 | .2503 | .6671 | .8606 | .9804 | — |
| 20 | 68 | .2625 | .6833 | .8734 | .9858 | 18 |
| 25 | 74 | .2742 | .6822 | .8720 | .9795 | — |
| 29 | 75 | .2802 | .6780 | .8702 | .9824 | 19 |
| 32 | 76 | .2718 | .6755 | .8694 | .9805 | — |
| 35 | 77 | .2797 | .6767 | .8701 | .9825 | 22 |

M7-1 Deep-40 with the prior scored 56/256 on validation and 18/256 on R. Clean Deep-35 had R NLL .2906, Morgan .3880 and validity 100%. No separate dropped-prior retention score was used. R is not part of model or fusion selection.

</details>

### Candidate mining and verification

The full InChIKey SHA-256 parity split gives A = 13,096 and B = 12,919 eligible ChEBI rows. Each teacher updates on the **other** half plus 15% rotating external replay. The last three of 15 epochs use zero smoothing. Of 24,870 eligible, unambiguous training anchors, 3,072 per fold are hash-sampled before search. **This is Deep-stage OOF, not end-to-end OOF.** Both teachers start from the same Broad-8 EMA, which already saw the full ChEBI training set. The M7-1 deny list covers 7,423 distinct keys across validation, RDKit test, PCDes and R.

Each verifier starts from fresh BiomedBERT full-text pretraining. Embeddings and layers 0–3 are frozen; layers 4–11, added embeddings and a dropout .1 + linear CLS head train for three fixed epochs. Each update accumulates two microbatches of eight lists. Loss is FP32 listwise cross-entropy + .20 × margin loss. Both arms use case-sensitive ASCII SMILES. Only the symbolic arm adds composition, chain, rings, aromaticity, charge, fragments and stereochemical sites/bonds. The eleven v1 SMARTS flags are absent. M6-2’s validation masking result motivated this choice; removing tags was not itself a controlled M7-2 intervention.

| Held-out half | Deep training rows | Replay / epoch | Prompts | Raw top 1 | Oracle@10 |
|:--|--:|--:|--:|--:|--:|
| A | 12,919 | 2,280 | 3,072 | 836 | 1,653 |
| B | 13,096 | 2,311 | 3,072 | 839 | 1,675 |
| Total | — | — | 6,144 | 1,675 (27.26%) | 3,328 (54.17%) |

Of 61,440 beam slots, 61,423 were valid and 59,069 were distinct within prompts. The Deep bank naturally contained gold for 3,328 prompts; the other 2,816 required gold injection. Of the 6,144 groups, 6,114 admitted four distinct wrong beams, 14 admitted three, 12 admitted two, three admitted one and one admitted none. Sampling did not depend on the search outcome.

| Source | Lists | Wrong beams | Chain | Stereo | Position | Element | Isomer | Adjacent | Morgan |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Deep-stage OOF | 6,144 | 24,525 | 894 | 2,165 | 2,544 | 2,690 | 4,744 | 3,851 | 1,595 |
| Other ChEBI | 2,048 | — | 335 | 803 | 987 | 1,007 | 1,983 | 1,821 | 7,400 |
| External | 4,096 | — | 542 | 886 | 2,893 | 2,082 | 4,888 | 3,057 | 14,324 |

Each of 12,288 distinct tokenized prompts has one positive and seven negatives (98,304 pairs). Neighbors come from the eligible ChEBI train rows and a 16,384-row hash sample of external training, not the entire external corpus. Typed edits must pass mapped-atom checks; same-connectivity stereo alternatives require a text cue. Real neighbors backfill unavailable edit and beam slots. All candidate positions had **zero denied-key overlap**; synthetic edits had zero overlap with paired positives. This does not rule out semantically plausible alternative answers.

The sealed bank SHA-256 is `abf3f96b9a751eb699745c9f7b94caf62b3167688542c28f18368df214c5602d`; the group stream is `b020da8eb89dad19551f20ea9bf23e5767893480d9128f8260e8eb0a2269ea8e`.

### Validation protocol

The [grid](../../scripts/m7_fusion.py) maximizes exact rate + strict Morgan, then hits, then favors smaller coefficients. For each width, the single model uses .25 LM + v4 cosine + b consensus + d verifier, with b ∈ {0, .10, .25} and d ∈ {0, .05, .10, .15, .25, .35}. The two arms share d = 0. The best positive-d rule per arm competes against the control. We also lock the SMILES arm at the RDKit coefficients for a matched comparison. The selected width applies to every single-model test arm.

For the ensemble, pool the two Beam-10 lists by canonical isomeric SMILES. Each graph receives the maximum length-normalized LM score (α = .6), a binary cross-generator agreement flag, and both frozen aligner cosines. Morgan consensus counts the other 19 draws, including duplicates. Scores are w × LM + .65 × v4 cosine + .35 × v2 cosine + a × agreement + .10 × consensus + d × verifier. The grid has w ∈ {.125, .25}, a ∈ {0, .10, .25}, d ∈ {0, .05, .15}: 30 distinct settings across arms. Within-list verifier scores use population standard deviation floored at .25 and clip to ±3. Joint overflow or descriptor failure sets the verifier contribution to zero for the entire prompt. Only jointly re-encodable graphs compete; the fallback is first valid LM, then blank.

Both branches use A800 BF16 and TF32 for this comparison, including the archived SciBERT weights. M7 uses 320 KV slots and M6 uses 1,280 in both validation and deployment. This differs from historical M6 FP16 inference. Report both locked tracks regardless of which wins validation. No inference rule uses the reference or oracle membership.

### What the lock selected

Both verifiers made 2,304 updates. Their common initial state had SHA-256 `bb1db5063391fa36cd77c0096069addd6b833ad40a9c6b424c3287da69d7a1f5`, and all three epoch order hashes matched. Training losses for SMILES were 2.171 / 2.143 / 2.099 (290 s); with RDKit, 2.103 / 1.999 / 1.931 (388 s). These are training diagnostics, not calibrated probabilities.

| Validation bank | Oracle | Grid control | SMILES v2 | RDKit v2 | Matched SMILES¹ |
|:--|--:|--:|--:|--:|--:|
| Single B10 | 302 | 180 / .7368 | 181 / .7386 | 192 / .7367 | 179 / .7334 |
| Single B16 | 309 | 182 / .7382 | 182 / .7383 | **192 / .7406** | 180 / .7334 |
| Dual B10 + B10 | 313 | 195 / .7537 | **196 / .7540** | 198 / .7477 | 196 / .7540 |

Cells are exact hits / Morgan on 512 prompts. ¹Same weights as the RDKit rule, not a second grid optimum. The pooled bank had 1,204 distinct prompt–candidate matches supported by both generators. The verifiers abstained on 5, 6 and 6 prompts respectively.

- **Single:** B16, .25 LM + v4 cosine + .05 RDKit. Both widths gave 192 hits; B16 had higher Morgan. The three-signal grid control selected **b = 0** at this width. Its 182 hits therefore differ from the fixed b = .10 result of 179. The SMILES grid winner used b = .25 and d = .05.
- **Preferred track: ensemble.** B10 + B10, .25 LM + .65 v4 + .35 v2 + .10 agreement + .10 consensus + .05 **SMILES-only**. At identical coefficients RDKit selected two additional exact structures but lost .0063 Morgan, giving J = 1.13438 vs 1.13680. The RDKit ensemble remains a locked comparison, not the validation winner.
- **Lock:** `30c1413f723a4c10038e1c3de3ed16732d76ce44398063f82aae7b75c19b4ba6`. The validation process exited successfully and the SHA-256 of both weights and linked validation report was checked before the final process began.

#### Sanity controls on the same 512 descriptions

Each cell is verifier-only / fused exact hits. Only the verifier prompt changes under shuffling or removal. Generator and alignment inputs stay intact. Field masks preserve sequence length. A diagnostic drop is evidence of reliance on that signal, not proof of an independent causal benefit.

| Verifier | Original | Shuffled | Candidate only | Mask composition | Mask stereo |
|:--|--:|--:|--:|--:|--:|
| B10 SMILES | 26 / 181 | 23 / 177 | 17 / 175 | — | — |
| B10 RDKit | 53 / 192 | 24 / 170 | 16 / 168 | 39 / 187 | 41 / 173 |
| B16 SMILES | 14 / 182 | 13 / 181 | 6 / 175 | — | — |
| B16 RDKit | 35 / 192 | 14 / 172 | 8 / 168 | 31 / 188 | 28 / 176 |

| Five-way partition | Invalid | Exact | Stereo only | Same formula, wrong connectivity | Formula mismatch |
|:--|--:|--:|--:|--:|--:|
| B16 control | 0 | 182 | 41 | 55 | 234 |
| B16 SMILES | 0 | 182 | 40 | 59 | 231 |
| B16 RDKit | 0 | 192 | 30 | 56 | 234 |
| Dual control | 0 | 195 | 41 | 54 | 222 |
| Dual SMILES | 0 | 196 | 42 | 54 | 220 |
| Dual RDKit | 0 | 198 | 34 | 52 | 228 |

### One locked ChEBI-20 test evaluation

**Test was previously seen across milestones** (`test_previously_seen: true`). One set of prompt-only decodes serves both denominators. M4-B recovered 504 eligible structures, M5-2 Beam-10 recovered 809, and M6-2 RDKit recovered 911 (919 InChI). M6-2’s own production rule had 882. Paired comparisons below use the archived **911-hit** trace, not aggregates or a regenerated model.

The validation-selected **single** recovered 1,126/3,273 and the preferred **dual** recovered 1,117/3,273. Their nine-hit difference is inconclusive (dual minus single, p = .647). The separately locked dual RDKit comparison had the highest observed exact and Morgan scores, **1,145 and .7349**, but did not win validation. This is a project comparison, not evidence of an external leaderboard rank.

#### Eligible ChEBI · 3,273

| Rule | Strict exact | Morgan | MACCS | RDK | BLEU-2 | BLEU-4 | Edit ↓ | FCD ↓ | Valid | Unique | Novel | Novel¹ | InChI exact | Sparse |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Single · greedy | 1035 (31.62%) | 0.6921 | 0.8744 | 0.7756 | 0.8768 | 0.8302 | 16.1155 | 0.4766 | 100.00% | 97.16% | 72.55% | 70.19% | 1044 (31.90%) | 0.7096 |
| Single · raw B16 | 1070 (32.69%) | 0.7125 | 0.8856 | 0.7932 | 0.8898 | 0.8464 | 15.0672 | 0.3942 | 100.00% | 96.88% | 68.87% | 66.29% | 1077 (32.91%) | 0.7289 |
| Single · control | 1093 (33.39%) | 0.7261 | 0.8988 | 0.8069 | 0.9105 | 0.8678 | 13.9856 | 0.3516 | 100.00% | 97.31% | 71.62% | 68.48% | 1102 (33.67%) | 0.7451 |
| Single · SMILES | 1104 (33.73%) | 0.7280 | 0.8990 | 0.8080 | 0.9142 | 0.8710 | 14.2295 | 0.3531 | 100.00% | 97.40% | 71.86% | 68.63% | 1112 (33.97%) | 0.7471 |
| Single · matched SMILES | 1100 (33.61%) | 0.7244 | 0.8979 | 0.8055 | 0.9121 | 0.8684 | 14.4491 | 0.3578 | 100.00% | 97.59% | 71.73% | 68.75% | 1109 (33.88%) | 0.7442 |
| Single · RDKit (locked) | 1126 (34.40%) | 0.7278 | 0.9003 | 0.8076 | 0.9171 | 0.8747 | 13.9921 | 0.3291 | 100.00% | 97.53% | 72.46% | 68.98% | 1135 (34.68%) | 0.7474 |
| Dual · no verifier | 1123 (34.31%) | 0.7324 | 0.9028 | 0.8118 | 0.9086 | 0.8663 | 13.6361 | 0.3311 | 100.00% | 97.80% | 70.35% | 67.64% | 1133 (34.62%) | 0.7513 |
| Dual · SMILES (locked) | 1117 (34.13%) | 0.7324 | 0.9033 | 0.8124 | 0.9156 | 0.8729 | 13.8225 | 0.3455 | 100.00% | 97.80% | 69.82% | 67.29% | 1129 (34.49%) | 0.7516 |
| Dual · RDKit | 1145 (34.98%) | 0.7349 | 0.9043 | 0.8138 | 0.9151 | 0.8733 | 13.6208 | 0.3186 | 100.00% | 97.59% | 70.95% | 68.03% | 1158 (35.38%) | 0.7542 |

#### All RDKit ChEBI · 3,300

| Rule | Strict exact | Morgan | MACCS | RDK | BLEU-2 | BLEU-4 | Edit ↓ | FCD ↓ | Valid | Unique | Novel | Novel¹ | InChI exact | Sparse |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Single · greedy | 1035 (31.36%) | 0.6864 | 0.8672 | 0.7693 | 0.8157 | 0.7723 | 20.8415 | 0.4890 | 99.18% | 97.16% | 72.55% | 70.19% | 1044 (31.64%) | 0.7096 |
| Single · raw B16 | 1070 (32.42%) | 0.7066 | 0.8784 | 0.7867 | 0.8282 | 0.7878 | 19.8018 | 0.4051 | 99.18% | 96.88% | 68.87% | 66.29% | 1077 (32.64%) | 0.7289 |
| Single · control | 1093 (33.12%) | 0.7202 | 0.8914 | 0.8003 | 0.8486 | 0.8088 | 18.7291 | 0.3584 | 99.18% | 97.31% | 71.62% | 68.48% | 1102 (33.39%) | 0.7451 |
| Single · SMILES | 1104 (33.45%) | 0.7221 | 0.8916 | 0.8014 | 0.8559 | 0.8155 | 18.9709 | 0.3598 | 99.18% | 97.40% | 71.86% | 68.63% | 1112 (33.70%) | 0.7471 |
| Single · matched SMILES | 1100 (33.33%) | 0.7184 | 0.8905 | 0.7989 | 0.8555 | 0.8144 | 19.1888 | 0.3629 | 99.18% | 97.59% | 71.73% | 68.75% | 1109 (33.61%) | 0.7442 |
| Single · RDKit (locked) | 1126 (34.12%) | 0.7218 | 0.8930 | 0.8010 | 0.8554 | 0.8158 | 18.7355 | 0.3369 | 99.18% | 97.53% | 72.46% | 68.98% | 1135 (34.39%) | 0.7474 |
| Dual · no verifier | 1123 (34.03%) | 0.7264 | 0.8955 | 0.8052 | 0.8462 | 0.8069 | 18.3824 | 0.3508 | 99.18% | 97.80% | 70.35% | 67.64% | 1133 (34.33%) | 0.7513 |
| Dual · SMILES (locked) | 1117 (33.85%) | 0.7264 | 0.8959 | 0.8057 | 0.8537 | 0.8139 | 18.5673 | 0.3644 | 99.18% | 97.80% | 69.82% | 67.29% | 1129 (34.21%) | 0.7516 |
| Dual · RDKit | 1145 (34.70%) | 0.7289 | 0.8969 | 0.8071 | 0.8529 | 0.8139 | 18.3673 | 0.3385 | 99.18% | 97.59% | 70.95% | 68.03% | 1158 (35.09%) | 0.7542 |

The full denominator includes blank predictions for 26 overlength molecules and one failed conversion. Strict exact uses canonical isomeric SMILES. Invalid or absent outputs contribute zero to strict fingerprint similarities. The last two columns are the **literature compatibility panel**: InChI identity over the stated denominator and sparse-count Morgan on valid pairs only. Standard Morgan uses radius 2 and 2,048 bits. BLEU is character-level. FCD uses valid predictions and the full reference distribution for that denominator. Novelty is over distinct valid structures against ChEBI training; ¹ adds the M7 paired corpus, not unlabeled or language-model pretraining. The dual also uses a historical generator with different training exposure.

Oracle exact was **1,886/3,273 (57.62%)** for single B16 and **1,932/3,273 (59.03%)** for pooled B10+B10. Every exact oracle hit was re-encodable. Bank expansion added 46 net opportunities but did not improve the validation-selected test exact count. The verifiers abstained on 70 single and 76 pooled lists. ChEBI test v4 retrieval among 3,273 eligible rows: T→M **70.82 / 93.83 / 96.52%**, M→T **71.40 / 93.13 / 96.39%** (R@1/5/10).

#### Paired inference

The [outcome code](../../scripts/m6_metrics.py) resamples normalized caption clusters 10,000 times (seed 42), keeping all member rows. Intervals are paired percentile intervals. McNemar p-values use the two-sided exact binomial test on discordant rows. These are nominal comparisons, not adjusted for multiple testing or training-seed variation. Rows without a “Dual” label use the single bank. “Control” is the validation-optimized three-signal grid, here b = 0; “matched” holds coefficients identical. “No V” removes just the verifier logit.

At equal fusion weights, single RDKit won 96 and lost 70 against SMILES. Its bootstrap interval narrowly excludes zero but the exact test gives p = .052. Against the independently optimized SMILES arm the exact test gives p = .107. These do not establish a consistent descriptor advantage. By contrast, RDKit versus the single control gained 33 hits (p = .009).

<details open><summary>ChEBI · 3,273 eligible rows</summary>

| First minus second | Wins | Losses | Δ exact, pp [95% CI] | Δ Morgan [95% CI] | McNemar p |
| :-- | --: | --: | --: | --: | --: |
| Control − M6-2 | 361 | 179 | 5.561 [4.186, 6.936] | 0.04741 [0.03972, 0.05512] | 3.726e-15 |
| SMILES − M6-2 | 371 | 178 | 5.897 [4.491, 7.272] | 0.04927 [0.04142, 0.05719] | 1.227e-16 |
| RDKit − M6-2 | 382 | 167 | 6.569 [5.194, 7.974] | 0.04906 [0.04108, 0.05693] | 2.156e-20 |
| Dual SMILES − M6-2 | 303 | 97 | 6.294 [5.133, 7.455] | 0.05362 [0.04706, 0.06022] | 8.956e-26 |
| Dual RDKit − M6-2 | 317 | 83 | 7.149 [5.958, 8.310] | 0.05620 [0.04959, 0.06279] | 2.605e-33 |
| SMILES − control | 38 | 27 | 0.336 [-0.153, 0.825] | 0.00186 [-0.00112, 0.00491] | 0.2145 |
| RDKit − control | 92 | 59 | 1.008 [0.275, 1.742] | 0.00165 [-0.00202, 0.00524] | 0.008987 |
| RDKit − SMILES | 96 | 74 | 0.672 [-0.122, 1.436] | -0.00021 [-0.00401, 0.00353] | 0.107 |
| RDKit − matched SMILES | 96 | 70 | 0.794 [0.031, 1.558] | 0.00344 [-0.00020, 0.00701] | 0.05201 |
| Dual SMILES − control | 129 | 105 | 0.733 [-0.153, 1.619] | 0.00621 [0.00094, 0.01141] | 0.1325 |
| Dual RDKit − control | 183 | 131 | 1.589 [0.550, 2.628] | 0.00879 [0.00345, 0.01418] | 0.00393 |
| Dual SMILES − single RDKit | 148 | 157 | -0.275 [-1.314, 0.764] | 0.00456 [-0.00063, 0.00986] | 0.647 |
| Dual RDKit − dual SMILES | 111 | 83 | 0.855 [0.031, 1.650] | 0.00257 [-0.00086, 0.00604] | 0.05228 |
| Dual SMILES − dual no V | 29 | 35 | -0.183 [-0.672, 0.306] | -0.00007 [-0.00283, 0.00280] | 0.5323 |
| Dual RDKit − dual no V | 105 | 83 | 0.672 [-0.122, 1.497] | 0.00251 [-0.00108, 0.00616] | 0.1254 |

</details>

<details><summary>ChEBI · 3,300 RDKit rows</summary>

| First minus second | Wins | Losses | Δ exact, pp [95% CI] | Δ Morgan [95% CI] | McNemar p |
| :-- | --: | --: | --: | --: | --: |
| Control − M6-2 | 361 | 179 | 5.515 [4.152, 6.879] | 0.04702 [0.03952, 0.05487] | 3.726e-15 |
| SMILES − M6-2 | 371 | 178 | 5.848 [4.485, 7.212] | 0.04887 [0.04109, 0.05679] | 1.227e-16 |
| RDKit − M6-2 | 382 | 167 | 6.515 [5.152, 7.879] | 0.04866 [0.04082, 0.05664] | 2.156e-20 |
| Dual SMILES − M6-2 | 303 | 97 | 6.242 [5.091, 7.394] | 0.05318 [0.04670, 0.05992] | 8.956e-26 |
| Dual RDKit − M6-2 | 317 | 83 | 7.091 [5.939, 8.242] | 0.05574 [0.04923, 0.06251] | 2.605e-33 |
| SMILES − control | 38 | 27 | 0.333 [-0.152, 0.818] | 0.00185 [-0.00110, 0.00477] | 0.2145 |
| RDKit − control | 92 | 59 | 1.000 [0.273, 1.727] | 0.00164 [-0.00198, 0.00518] | 0.008987 |
| RDKit − SMILES | 96 | 74 | 0.667 [-0.121, 1.424] | -0.00021 [-0.00393, 0.00343] | 0.107 |
| RDKit − matched SMILES | 96 | 70 | 0.788 [0.030, 1.545] | 0.00342 [-0.00022, 0.00698] | 0.05201 |
| Dual SMILES − control | 129 | 105 | 0.727 [-0.182, 1.636] | 0.00616 [0.00110, 0.01124] | 0.1325 |
| Dual RDKit − control | 183 | 131 | 1.576 [0.545, 2.606] | 0.00871 [0.00344, 0.01389] | 0.00393 |
| Dual SMILES − single RDKit | 148 | 157 | -0.273 [-1.303, 0.758] | 0.00452 [-0.00065, 0.00967] | 0.647 |
| Dual RDKit − dual SMILES | 111 | 83 | 0.848 [0.030, 1.667] | 0.00255 [-0.00089, 0.00599] | 0.05228 |
| Dual SMILES − dual no V | 29 | 35 | -0.182 [-0.667, 0.303] | -0.00007 [-0.00283, 0.00274] | 0.5323 |
| Dual RDKit − dual no V | 105 | 83 | 0.667 [-0.152, 1.485] | 0.00249 [-0.00108, 0.00606] | 0.1254 |

</details>

### M7-2 hand-written probes

M3 0/8 → M4-B 3/8 → M5-2 2/8 → M6-2 4/8 → **M7-2 single 6/8 and dual 5/8**. These prompts were not used for tuning, but the targets are not a certified training-disjoint panel. Greedy and raw also scored 6/8, single SMILES 5/8 and the alternate dual RDKit rule 5/8.

| Probe | Reference | Single B16 · RDKit | Dual · SMILES | Gold available¹ |
| :-- | --: | --: | --: | --: |
| Fluorobenzene | `Fc1ccccc1` | `Fc1ccccc1` ✓ | `Fc1ccccc1` ✓ | yes / yes |
| 3-Fluoropyridine | `Fc1cccnc1` | `Fc1cccnc1` ✓ | `Fc1cccnc1` ✓ | yes / yes |
| Aspirin | `CC(=O)Oc1ccccc1C(=O)O` | `CC(=O)Oc1ccccc1C(=O)O` ✓ | `CC(=O)Oc1ccccc1C(=O)O` ✓ | yes / yes |
| L-serine | `N[C@@H](CO)C(=O)O` | `N[C@@H](CO)C(=O)O` ✓ | `N[C@@H](CO)CC(=O)O` | yes / yes |
| Beta-lactam | `O=C1CCN1` | `O=C1CCC(=O)N1` | `O=C1CCCN1` | no / no |
| Methyl beta-D-glucoside | `CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O` | `CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O` ✓ | `CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O` ✓ | yes / yes |
| Caffeine | `Cn1c(=O)c2c(ncn2C)n(C)c1=O` | `CNC1=C(C)C(=O)C(=O)C(C)=C1C` | `CNC1=C(C)C(=O)C(=O)C(C)=C(C)C1` | yes / yes |
| Palmitic acid | `CCCCCCCCCCCCCCCC(=O)O` | `CCCCCCCCCCCCCCCC(=O)O` ✓ | `CCCCCCCCCCCCCCCC(=O)O` ✓ | yes / yes |

¹ Single / pooled oracle membership. Both missed β-lactam at search time; both generated caffeine but failed to choose it. Only the single selected L-serine, although both banks contained it.

### External transfer · PCDes

No PCDes optimization or retuning. Both denominators reuse the same 583 predictions, with 570 also disjoint from historical unlabeled training. M7 excludes all 583 keys via the earlier deny manifest. This identity check cannot certify what either original language model saw in scientific pretraining. There were zero v4 target OOV rows. Retrieval uses the known candidate pool and recomputes rankings in the smaller subset.

| Pool | Model | Text → molecule @1 / 5 / 10 (%) | Molecule → text @1 / 5 / 10 (%) |
|:--|:--|--:|--:|
| 583 | M6 SciBERT v2 | 26.42 / 49.91 / 60.72 | 29.85 / 51.80 / 61.58 |
| 583 | M7 BiomedBERT v4 | 37.22 / 65.01 / 73.93 | 40.48 / 65.01 / 74.44 |
| 570 | M6 SciBERT v2 | 26.84 / 50.00 / 60.88 | 30.00 / 51.93 / 61.75 |
| 570 | M7 BiomedBERT v4 | 37.37 / 65.44 / 74.74 | 41.05 / 64.91 / 74.56 |

On 570 strict examples, M4-B recovered 3, M5-2 recovered 10 and M6’s locked three-signal rule recovered 21 (Morgan .3326). **Both selected M7-2 tracks recovered 31**; the single control recovered 33. Single SMILES gave the best M7-2 Morgan (.4375), BLEU-4 (.5493) and FCD (3.9267). The single RDKit rule sacrificed two control hits and .0130 Morgan. The dual SMILES rule improved Morgan over the single RDKit rule but gave lower BLEU-4 and worse FCD. No PCDes result changes the lock.

#### Paired-disjoint · 583

| Rule | Strict exact | Morgan | MACCS | RDK | BLEU-2 | BLEU-4 | Edit ↓ | FCD ↓ | Valid | Unique | Novel | Novel¹ | InChI exact | Sparse |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Single · greedy | 28 (4.80%) | 0.3683 | 0.6307 | 0.4948 | 0.5766 | 0.4695 | 45.7341 | 4.6881 | 100.00% | 90.39% | 84.25% | 70.21% | 28 (4.80%) | 0.3782 |
| Single · raw B16 | 28 (4.80%) | 0.4166 | 0.6660 | 0.5344 | 0.6142 | 0.5209 | 33.1578 | 4.1862 | 100.00% | 91.60% | 73.41% | 55.99% | 28 (4.80%) | 0.4242 |
| Single · control | 33 (5.66%) | 0.4310 | 0.6829 | 0.5514 | 0.6479 | 0.5467 | 33.8525 | 3.9438 | 100.00% | 92.28% | 78.62% | 63.01% | 33 (5.66%) | 0.4396 |
| Single · SMILES | 32 (5.49%) | 0.4394 | 0.6879 | 0.5585 | 0.6551 | 0.5510 | 35.0686 | 3.8353 | 100.00% | 93.65% | 81.68% | 63.37% | 32 (5.49%) | 0.4489 |
| Single · matched SMILES | 32 (5.49%) | 0.4262 | 0.6821 | 0.5527 | 0.6502 | 0.5447 | 35.3139 | 3.9147 | 100.00% | 93.48% | 81.47% | 64.95% | 32 (5.49%) | 0.4376 |
| Single · RDKit (locked) | 31 (5.32%) | 0.4183 | 0.6752 | 0.5404 | 0.6450 | 0.5374 | 35.8336 | 4.0592 | 100.00% | 93.14% | 83.98% | 66.67% | 31 (5.32%) | 0.4275 |
| Dual · no verifier | 30 (5.15%) | 0.4326 | 0.6829 | 0.5543 | 0.6181 | 0.5159 | 34.3310 | 4.1166 | 100.00% | 92.62% | 79.81% | 60.37% | 30 (5.15%) | 0.4389 |
| Dual · SMILES (locked) | 32 (5.49%) | 0.4256 | 0.6812 | 0.5506 | 0.6252 | 0.5148 | 35.4597 | 4.1024 | 100.00% | 92.80% | 83.18% | 62.48% | 32 (5.49%) | 0.4342 |
| Dual · RDKit | 31 (5.32%) | 0.4224 | 0.6778 | 0.5413 | 0.6251 | 0.5216 | 35.1475 | 4.0400 | 100.00% | 92.80% | 81.89% | 62.85% | 31 (5.32%) | 0.4283 |

#### All-disjoint · 570

| Rule | Strict exact | Morgan | MACCS | RDK | BLEU-2 | BLEU-4 | Edit ↓ | FCD ↓ | Valid | Unique | Novel | Novel¹ | InChI exact | Sparse |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Single · greedy | 28 (4.91%) | 0.3695 | 0.6302 | 0.4946 | 0.5767 | 0.4704 | 45.2281 | 4.7635 | 100.00% | 90.18% | 83.85% | 69.65% | 28 (4.91%) | 0.3797 |
| Single · raw B16 | 28 (4.91%) | 0.4150 | 0.6647 | 0.5321 | 0.6138 | 0.5215 | 32.6596 | 4.2713 | 100.00% | 91.40% | 73.51% | 56.05% | 28 (4.91%) | 0.4231 |
| Single · control | 33 (5.79%) | 0.4290 | 0.6817 | 0.5492 | 0.6460 | 0.5458 | 33.3316 | 4.0177 | 100.00% | 92.28% | 78.71% | 62.93% | 33 (5.79%) | 0.4384 |
| Single · SMILES | 32 (5.61%) | 0.4375 | 0.6867 | 0.5559 | 0.6528 | 0.5493 | 34.5105 | 3.9267 | 100.00% | 93.68% | 81.46% | 63.11% | 32 (5.61%) | 0.4481 |
| Single · matched SMILES | 32 (5.61%) | 0.4240 | 0.6806 | 0.5497 | 0.6476 | 0.5426 | 34.7965 | 3.9846 | 100.00% | 93.51% | 81.24% | 64.73% | 32 (5.61%) | 0.4365 |
| Single · RDKit (locked) | 31 (5.44%) | 0.4161 | 0.6736 | 0.5377 | 0.6433 | 0.5361 | 35.5947 | 4.1469 | 100.00% | 93.16% | 84.18% | 66.67% | 31 (5.44%) | 0.4260 |
| Dual · no verifier | 30 (5.26%) | 0.4315 | 0.6823 | 0.5529 | 0.6166 | 0.5153 | 33.8193 | 4.1930 | 100.00% | 92.46% | 79.89% | 60.34% | 30 (5.26%) | 0.4384 |
| Dual · SMILES (locked) | 31 (5.44%) | 0.4245 | 0.6804 | 0.5490 | 0.6241 | 0.5138 | 34.9684 | 4.1905 | 100.00% | 92.81% | 82.99% | 62.19% | 31 (5.44%) | 0.4339 |
| Dual · RDKit | 30 (5.26%) | 0.4209 | 0.6759 | 0.5394 | 0.6241 | 0.5208 | 34.8368 | 4.1235 | 100.00% | 92.98% | 81.89% | 62.64% | 30 (5.26%) | 0.4272 |

| Pool | Single oracle hits / Morgan | Dual oracle hits / Morgan |
|:--|--:|--:|
| 583 | 81 / 0.5550 | 88 / 0.5671 |
| 570 | 81 / 0.5544 | 87 / 0.5666 |

Oracle hits and similarities are independent maxima, not one deployable selection. The paired M6-2 reference below uses the archived RDKit arm (also 21/570, Morgan .3276), distinct from M6’s selected control.

<details><summary>PCDes paired contrasts · 583 then 570</summary>

**583 paired-disjoint**

| First minus second | Wins | Losses | Δ exact, pp [95% CI] | Δ Morgan [95% CI] | McNemar p |
| :-- | --: | --: | --: | --: | --: |
| RDKit − M6-2 | 16 | 7 | 1.544 [0.000, 3.136] | 0.08963 [0.06798, 0.11127] | 0.09314 |
| Dual SMILES − M6-2 | 14 | 4 | 1.715 [0.344, 3.215] | 0.09694 [0.07839, 0.11646] | 0.03088 |
| Dual RDKit − M6-2 | 12 | 3 | 1.544 [0.337, 2.921] | 0.09375 [0.07574, 0.11244] | 0.03516 |
| RDKit − control | 4 | 6 | -0.343 [-1.386, 0.693] | -0.01272 [-0.02337, -0.00240] | 0.7539 |
| RDKit − matched SMILES | 4 | 5 | -0.172 [-1.203, 0.859] | -0.00795 [-0.01923, 0.00287] | 1 |
| Dual SMILES − single RDKit | 7 | 6 | 0.172 [-1.027, 1.382] | 0.00731 [-0.00745, 0.02194] | 1 |
| Dual RDKit − dual SMILES | 2 | 3 | -0.172 [-0.874, 0.521] | -0.00319 [-0.01241, 0.00585] | 1 |
| Dual SMILES − dual no V | 3 | 1 | 0.343 [-0.342, 1.040] | -0.00698 [-0.01628, 0.00153] | 0.625 |

**570 all-disjoint**

| First minus second | Wins | Losses | Δ exact, pp [95% CI] | Δ Morgan [95% CI] | McNemar p |
| :-- | --: | --: | --: | --: | --: |
| RDKit − M6-2 | 16 | 6 | 1.754 [0.175, 3.381] | 0.08848 [0.06654, 0.11091] | 0.05248 |
| Dual SMILES − M6-2 | 14 | 4 | 1.754 [0.348, 3.232] | 0.09697 [0.07822, 0.11669] | 0.03088 |
| Dual RDKit − M6-2 | 12 | 3 | 1.579 [0.345, 2.988] | 0.09334 [0.07537, 0.11223] | 0.03516 |
| RDKit − control | 4 | 6 | -0.351 [-1.421, 0.708] | -0.01297 [-0.02397, -0.00250] | 0.7539 |
| RDKit − matched SMILES | 4 | 5 | -0.175 [-1.235, 0.877] | -0.00791 [-0.01970, 0.00319] | 1 |
| Dual SMILES − single RDKit | 6 | 6 | 0.000 [-1.224, 1.230] | 0.00849 [-0.00648, 0.02372] | 1 |
| Dual RDKit − dual SMILES | 2 | 3 | -0.175 [-1.027, 0.533] | -0.00363 [-0.01327, 0.00593] | 1 |
| Dual SMILES − dual no V | 2 | 1 | 0.175 [-0.355, 0.867] | -0.00696 [-0.01618, 0.00177] | 1 |

</details>

### Reproduction and verified artifacts

[Reproduce M7](https://github.com/six-ssp/T2S-Text2Smiles/blob/d0938caaac6e0c3adf3d0a0068dc664e3187e33e/README.md#reproduce-m7) · [Training](../../scripts/train_hybrid_v4_clean.py) · [Deep OOF mining](../../scripts/m7_deep_oof.py) · [Evaluation](../../scripts/eval_m7_2.py). Implementation `57374bc`. Windows and A800: **226 tests passed on each**. The final scoring loop took 16.45 minutes excluding startup. Inference exports and reports only, under `E:\t2s_artifacts\m7_2`. Both fold checkpoints were removed after banking and verified clean-model backup. Rolling training checkpoints were removed only after final cross-verification. The SHA-256 of `weights.json` is also the contents of `weights.lock.sha256` on A800.

```text
b6ded8aed60bb78dbfac68567b5a9850265f072461be1b4a5cfb14e3d799e2fa  hybrid_v4_clean_best.pt
ed8d363d61f75d4533d5897efb2f42c1bcd04747d2bdcf0fcd79f3d96bbabef9  verifier_v2_neuro_best.pt
8a29926e9568c5146ae4918df0518c355465af9723adce421481d703e91871bc  verifier_v2_smiles_best.pt
30c1413f723a4c10038e1c3de3ed16732d76ce44398063f82aae7b75c19b4ba6  weights.json
5d1b6e1dd41308785791fa81cff03d45a987a528d2fcc078bc847f535b61070a  metrics.json
44715044877d14fbcd6161ecba9eabd66d005b5f60fb43647a40f62ab90e2805  pcdes_zeroshot.json
```

## M7-1 · A800 validation only

On 512 validation prompts the new hybrid recovered **149 exact structures
with the predicted prior dropped**, versus 125 with all 48 slots. Fixed
three-signal Beam-10 recovered 135, below M6-1B's 154 despite a larger
oracle (260 vs 257). M7-1 did not evaluate ChEBI test or PCDes.

[Validation tables and all 50 hybrid epochs](M7_1_RESULTS.md) ·
[Corpus provenance, protocol and recovery](M7_1_RUN.md)

## M6-2 · Locked ranking experiment

**The validation-selected rule remains M6-1B with three signals.**
It recovered 882/3,273 exact structures (26.95%). Adding the RDKit
verifier recovered 911 (27.83%), versus 888 (27.13%) for matched
SMILES alone. Neither verifier cleared the five-hit validation gate.
These two comparisons were locked in advance, not promoted after
seeing test results. No method reached the 30% test target.

The RDKit arm improved exact recovery on this previously seen ChEBI
test set, but not on PCDes or the eight hand-written probes. These
results use one training seed and one final evaluation.

[Selection](#validation-lock-and-attribution) · [ChEBI](#one-locked-chebi-evaluation) · [Probes](#eight-original-hand-written-descriptions) · [PCDes](#pcdes--locked-external-transfer) · [Compatibility](#literature-compatibility-panel) · [Paired tests](#paired-uncertainty) · [Checksums](#verification-and-recovery)

### What M6-1B changed

The [completed replacement T4 run](M6_1_RUN.md) kept the **M5-1 v2**
aligner and MLP frozen for priors and scoring. It trained a separate
hybrid with direct text attention for eight broad and 30 deep epochs.
Deep used 4,591 rotating PubChem examples per epoch and removed label
smoothing in the final five epochs. Epoch 30 won the validation tiebreak.
The interrupted v3-aligner experiment did not supply any M6-2 models.

The archived T4 results below are **validation only**. Both independent
widths use α = .6. Prefix-8 reuses the ten-candidate search and recomputes
consensus. Oracle columns maximize each outcome independently.

| T4 · 512 prompts | Exact | Morgan | MACCS | RDK | FCD ↓ | Oracle exact |
|:--|--:|--:|--:|--:|--:|--:|
| Greedy, no prior | 125 | .6286 | .8397 | .7230 | 2.0397 | — |
| Greedy | 139 | .6451 | .8472 | .7320 | 1.9741 | — |
| Prefix-8, three signals | 154 | .6895 | .8747 | .7726 | 1.7264 | 252 |
| Beam-10, raw | 146 | .6706 | .8633 | .7568 | 1.7959 | 257 |
| Beam-10, three signals | 154 | .6883 | .8747 | .7726 | 1.7389 | 257 |
| Beam-16, raw | 146 | .6705 | .8626 | .7559 | 1.8044 | 266 |
| Beam-16, three signals | 153 | .6890 | .8764 | .7737 | 1.7170 | 266 |

### Matched verifier experiment

The [A800 implementation](../../scripts/train_verifier.py) differs from
the T4 proposal in four predeclared ways: train SciBERT layers 4–11,
use 12,288 groups, train three epochs at 16 groups/update, and include
d = .15. Both arms started from the same original uncased SciBERT
snapshot, without the pooler. Original embeddings and layers 0–3 were
frozen. The prompt used up to 222 content WordPieces. Canonical
isomeric SMILES used case-sensitive character IDs. Only the symbolic arm
also received [typed RDKit fields](../../src/t2s/utils/symbolic.py).
Rank, beam scores, source and injection flags were not verifier inputs.

| Group source | Requested | Retained or filled | Wrong beams | Chain | Stereo | Position | Element | Real alternatives |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Sealed Fold D | 3,072 | 3,024 | 9,035 | 401 | 711 | 1,696 | 1,490 | 7,835 |
| Other ChEBI | 5,120 | 5,159 | 0 | 894 | 2,067 | 2,454 | 2,520 | 28,178 |
| Other PubChemSTM | 4,096 | 4,105 | 0 | 576 | 0 | 3,615 | 2,428 | 22,116 |

**Why 48 replacements?** The 512-position symbolic input could not hold
39 ChEBI and nine PubChem Fold-D positive pairs. The longest chemical
sequence plus separators alone occupied 663 positions. Following
[§3.4](M6_RESEARCH.md), we replaced whole groups from the same source
rather than truncating structures. This excludes long pairs and can bias
coverage. The other pools also skipped 96 ChEBI and 34 PubChem anchors.
Of the retained D groups, 758 contained natural hits and 2,266 needed an
injected positive. Nothing was injected into evaluation banks. The
Broad-3 checkpoint generated the training beams **before any hybrid
updates on D**. The earlier v2 alignment did not exclude D.

The [builder](../../scripts/m6_verifier_data.py) recovered the original split
bytes (`6d2bcf74…`) and verified the entire bank (`6db535c6…`).
It replayed identities and indices, carrying forward the T4 PubChem latent
digest as provenance without re-exporting or using those tensors.
Across **98,304 pairs**, 12,288 distinct prompts and 61,518 distinct
InChIKeys, no selected key intersected the 7,167-key validation/test/PCDes
deny union or the 256 retention keys. No edited negative matched a known
paired training key. Real neighbors came from 23,967 ChEBI rows plus
16,384 PubChem keys. The 4,116 positive keys also used as real alternatives
make a pure real-vs-synthetic shortcut less reliable, not impossible.
Stereo-only negatives required explicit cues; cues do not guarantee a
unique answer. The audit flags 1,062 / 3,064 / 43 possible ambiguous
stereo negatives across the three sources.

The A800 used BF16 AMP, TF32 and gradient clipping at 1.0. Every update
averaged two eight-group microbatches, with eight candidates per group.
The loss was listwise cross-entropy plus 0.20 times mean negative hinge
loss (margin .50). AdamW used weight decay .01, 5% warmup and cosine
decay from 2e−5 to 2e−6 for the backbone and 2e−4 to 2e−5 for new
parameters. Same seed (42), initial weights, group order and candidate
permutations. No EMA, no epoch selection: both exports are step 2,304.


| Arm | Epoch 1 loss | Epoch 2 | Epoch 3 | Final positive rank | Wall time (s) | Peak MiB |
|:--|--:|--:|--:|--:|--:|--:|
| Matched SMILES | 2.0713 | 1.9802 | 1.9329 | 3.35 | 275.65 | 10901.58 |
| RDKit + SMILES | 2.0683 | 1.9577 | 1.8835 | 3.20 | 392.07 | 13148.23 |

A800 80 GB PCIe · PyTorch 2.6.0+cu124 · Transformers 5.20.2 · RDKit
2026.09.2 · SELFIES 2.2.0 · NumPy 1.26.4. The two training runs took
11 min 8 s combined. The final evaluation took 281.16 s after lock.

### Validation lock and attribution

The A800 **regenerated** both banks from the pinned M6-1B EMA, using a
larger decoding batch and the same FP16 hybrid, per-batch v2 features
and α = .6. They are not byte replays of T4. B10 raw changed from 146
to 147 and B16 with the legacy weights changed from 153 to 152.
Oracle counts reproduced. Every comparison below uses only the new
banks; we did not choose between reruns.

[Selection](../../scripts/m6_fusion.py) maximized exact rate + strict Morgan
on the first 512 eligible validation rows. Ties favor more hits, then
smaller d, then smaller b. The score was
`.25 LM + 1 cosine + b consensus + d verifier`. Consensus counts
duplicates and scores invalid comparisons zero. Verifier logits use
within-prompt population SD with a .25 floor, clipped to ±3 after
centering and scaling. If any usable candidate failed processing or
exceeded 512 positions, the whole prompt reverted to d = 0 at unchanged b.

For each width, the three control settings were b = 0, .10, .25.
Each verifier crossed these with d = .025, .05, .10, .15. The SMILES
comparison used the **same** b and d as the RDKit winner; its own
grid optimum is diagnostic only. The complete 54 rows are in
`metrics.json → val_512 → beam10/beam16 → grid`.

| A800 · 512 prompts | b | d | Exact | Morgan | MACCS | RDK | FCD ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Greedy | — | — | 139 (27.15%) | 0.6452 | 0.8476 | 0.7328 | 1.9537 |
| Greedy, no prior | — | — | 126 (24.61%) | 0.6287 | 0.8398 | 0.7231 | 2.0394 |
| Prefix-8, M5 fixed | 0.1 | 0 | 154 (30.08%) | 0.6890 | 0.8743 | 0.7722 | 1.7220 |
| Prefix-8, oracle | — | — | 252 (49.22%) | 0.7731 | 0.9244 | — | — |
| B10 · Raw LM | — | — | 147 (28.71%) | 0.6718 | 0.8636 | 0.7580 | 1.7979 |
| B10 · M5 fixed | 0.1 | 0 | 154 (30.08%) | 0.6882 | 0.8747 | 0.7725 | 1.7383 |
| B10 · Three signals | 0.1 | 0 | 154 (30.08%) | 0.6882 | 0.8747 | 0.7725 | 1.7383 |
| B10 · Matched SMILES | 0.1 | 0.025 | 156 (30.47%) | 0.6921 | 0.8750 | 0.7761 | 1.6921 |
| B10 · SMILES grid best | 0.25 | 0.05 | 157 (30.66%) | 0.6950 | 0.8770 | 0.7801 | 1.6624 |
| B10 · RDKit + SMILES | 0.1 | 0.025 | 157 (30.66%) | 0.6951 | 0.8763 | 0.7798 | 1.6797 |
| B10 · Oracle | — | — | 257 (50.20%) | 0.7781 | 0.9275 | — | — |
| B10 · Scorable oracle | — | — | 257 (50.20%) | 0.7776 | 0.9257 | — | — |
| B16 · Raw LM | — | — | 146 (28.52%) | 0.6707 | 0.8627 | 0.7565 | 1.8025 |
| B16 · M5 fixed | 0.1 | 0 | 152 (29.69%) | 0.6888 | 0.8765 | 0.7739 | 1.7312 |
| B16 · Control (no MBR) | 0 | 0 | 153 (29.88%) | 0.6877 | 0.8760 | 0.7732 | 1.7373 |
| B16 · Matched SMILES | 0.25 | 0.025 | 155 (30.27%) | 0.6982 | 0.8787 | 0.7817 | 1.6574 |
| B16 · SMILES grid best | 0.1 | 0.025 | 157 (30.66%) | 0.6952 | 0.8780 | 0.7801 | 1.6494 |
| B16 · RDKit + SMILES | 0.25 | 0.025 | 157 (30.66%) | 0.7006 | 0.8806 | 0.7829 | 1.6674 |
| B16 · Oracle | — | — | 266 (51.95%) | 0.7924 | 0.9340 | — | — |
| B16 · Scorable oracle | — | — | 266 (51.95%) | 0.7919 | 0.9322 | — | — |

Admission required at least five additional hits, strictly higher
exact rate + Morgan, and a Morgan decrease no larger than .002. The
same thresholds applied to the width upgrade, together with a 1.6×
time limit and an hour for projected inference.

**Decision: B10, (.25, 1, .10, 0).** Both symbolic optima improved the
objective and Morgan. Neither added the required five hits over its own
control: B10 gained three (12 fixes, 9 losses); B16 gained four (13 fixes,
9 losses). The B16 control actually switches off consensus. B16 took
24.02 s vs 16.57 s for the retained control paths (1.45×; projected
181 s for 3,864 prompts, excluding diagnostic arms and metric computation).
Its 153 hits did not beat 154, so the time check did not affect selection.
No verifier epoch, alternative weight or search width was selected on
external results.

The [evaluation](../../scripts/eval_m6_2.py) wrote `weights.json` and
`weights.lock.sha256` at 2026-12-30 10:14:39 UTC, before generating any test, probe or PCDes
predictions. SHA-256:
`034bdc6c608b2efbc72e95bab45b94716cda4047d15375500a1ee2a5ba6bdc6b`.
The production selector is the control. Both prespecified contrasts
still use b = .10 and d = .025 in every final panel.

#### What did the verifiers learn?

Cells are **exact hits / strict Morgan** on the natural 512-prompt banks.
Only the verifier's text changed; the generator and cosine still had the
original description. “V only” removes all three original scores. Its
ties, including abstentions, follow beam order.

| Bank · arm | Normal | Shuffled | No text | Normal V only | Shuffled V only | No text V only | Abstentions¹ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| B10 · Matched SMILES | 156 / 0.6921 | 149 / 0.6884 | 146 / 0.6794 | 30 / 0.5397 | 22 / 0.5292 | 13 / 0.4753 | 6 / 2 / 1 |
| B10 · RDKit + SMILES | 157 / 0.6951 | 155 / 0.6943 | 146 / 0.6774 | 36 / 0.5553 | 18 / 0.5304 | 15 / 0.4921 | 6 / 2 / 1 |
| B16 · Matched SMILES | 155 / 0.6982 | 149 / 0.6949 | 146 / 0.6838 | 18 / 0.5064 | 14 / 0.4968 | 6 / 0.4370 | 9 / 2 / 1 |
| B16 · RDKit + SMILES | 157 / 0.7006 | 155 / 0.6987 | 148 / 0.6837 | 26 / 0.5244 | 12 / 0.5072 | 7 / 0.4572 | 9 / 2 / 1 |

¹ Normal / shuffled / empty prompt. The shuffled prompts follow a
fixed permutation with no fixed row; the candidate-only test removes
content WordPieces. Some long candidates fit after the change. These
are stress tests, not a causal estimate. On B10, the symbolic logit alone
selected only 36 exact graphs despite 257 being available. Shuffling
halved that count, but the fused selector lost only two hits. The model
appears sensitive to the text, yet the original ranking signals do most
of the work. This does not rule out synthetic-negative shortcuts.

For the symbolic arm, mask whole field spans without shifting the other
positions, or drop one fusion term at fixed weights. The composition
mask covers formula, element counts and chain; stereo covers counts and
indexed sites/bonds. “No V” is not a reoptimized control.

| Bank | Composition | Stereo | Tags | No LM | No cosine | No MBR | No V |
|:--|--:|--:|--:|--:|--:|--:|--:|
| B10 | 150 / 0.6934 | 153 / 0.6836 | 158 / 0.6916 | 86 / 0.6373 | 149 / 0.6804 | 157 / 0.6899 | 154 / 0.6882 |
| B16 | 150 / 0.6970 | 153 / 0.6902 | 156 / 0.6979 | 91 / 0.6557 | 151 / 0.6847 | 156 / 0.6927 | 150 / 0.6916 |

Removing composition cost seven hits at either width, and hiding stereo
cost four. Masking tags did not consistently hurt. These perturbations
change the input distribution. They are not matched retraining and do
not by themselves demonstrate a descriptor benefit.

#### Error attribution

Classify once, in order: invalid, exact isomeric, same graph after
stereo removal, same formula but different connectivity, or formula
mismatch. The C flags are prediction minus reference within formula
mismatches, not extra classes or necessarily pure homolog errors.

| Bank · arm | Invalid | Exact | Stereo only | Connectivity | Formula | C−2/−1/+1/+2 | Fixed / lost vs raw |
|:--|--:|--:|--:|--:|--:|--:|--:|
| B10 · Raw LM | 0 | 147 | 38 | 54 | 273 | 28 / 40 / 31 / 16 | — |
| B10 · Three signals | 0 | 154 | 41 | 56 | 261 | 21 / 35 / 24 / 17 | 12 / 5 |
| B10 · Matched SMILES | 0 | 156 | 42 | 53 | 261 | 22 / 35 / 24 / 18 | 15 / 6 |
| B10 · RDKit + SMILES | 0 | 157 | 37 | 57 | 261 | 22 / 36 / 27 / 20 | 19 / 9 |
| B16 · Raw LM | 0 | 146 | 38 | 54 | 274 | 28 / 40 / 29 / 16 | — |
| B16 · Control (no MBR) | 0 | 153 | 41 | 55 | 263 | 23 / 36 / 24 / 19 | 13 / 6 |
| B16 · Matched SMILES | 0 | 155 | 44 | 55 | 258 | 22 / 39 / 21 / 20 | 18 / 9 |
| B16 · RDKit + SMILES | 0 | 157 | 40 | 53 | 262 | 26 / 41 / 24 / 20 | 19 / 8 |
| Test · Raw LM | 0 | 837 | 214 | 364 | 1858 | 148 / 282 / 246 / 125 | — |
| Test · Three signals | 0 | 882 | 220 | 386 | 1785 | 132 / 286 / 264 / 125 | 85 / 40 |
| Test · Matched SMILES | 0 | 888 | 218 | 393 | 1774 | 136 / 295 / 243 / 125 | 103 / 52 |
| Test · RDKit + SMILES | 0 | 911 | 205 | 398 | 1759 | 133 / 284 / 251 / 133 | 136 / 62 |

Test rows here use the 3,273 length-eligible prompts.
On B10 validation, formula mismatches remained **261** in all three
rerankers. The symbolic arm reduced the stereo-only count from 41 to 37
relative to control. Those are marginal counts, not a transition matrix.


### One locked ChEBI evaluation

The same B10 predictions serve both denominators. The full benchmark
adds **27 blank outputs** for one failed SELFIES conversion and 26
overlength targets. Test was previously seen (`test_previously_seen: true`); these are not blind-test results. All M6 rows below come from
the single A800 evaluation of the same M6-1B generator. No earlier
test bank was used to choose coefficients.

Strict exact is canonical isomeric SMILES equality. Fingerprints use
zero for invalid outputs. Morgan is nonchiral, radius 2, 2,048 bits.
Uniqueness is over valid predictions; novelty is over distinct valid
outputs against ¹ ChEBI train_no_leak and ² that set plus all clean
PubChemSTM structures. BLEU is unsmoothed character corpus BLEU.
Levenshtein includes blank outputs. FCD uses fcd_torch 1.0.7, valid
outputs vs all references; there is no oracle FCD.

**Length eligible · 3,273**

| Method | Exact | Valid | Unique | Novel¹ | Novel² | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Morgan | FCD ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Greedy | 791 (24.17%) | 100.00% | 98.14% | 77.09% | 75.75% | 0.8516 | 0.7919 | 19.1063 | 0.8442 | 0.7186 | 0.6221 | 0.6657 |
| Raw LM | 837 (25.57%) | 100.00% | 97.34% | 72.72% | 71.28% | 0.8719 | 0.8198 | 16.9511 | 0.8636 | 0.7471 | 0.6587 | 0.4907 |
| Three signals | 882 (26.95%) | 100.00% | 97.65% | 73.72% | 72.47% | 0.8896 | 0.8390 | 15.8656 | 0.8754 | 0.7619 | 0.6738 | 0.4384 |
| Matched SMILES | 888 (27.13%) | 100.00% | 97.65% | 73.40% | 72.09% | 0.8925 | 0.8421 | 15.8570 | 0.8765 | 0.7636 | 0.6758 | 0.4168 |
| RDKit + SMILES | 911 (27.83%) | 100.00% | 97.95% | 74.39% | 72.93% | 0.8920 | 0.8425 | 15.7363 | 0.8778 | 0.7668 | 0.6787 | 0.4086 |

**All RDKit references · 3,300**

| Method | Exact | Valid | Unique | Novel¹ | Novel² | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Morgan | FCD ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Greedy | 791 (23.97%) | 99.18% | 98.14% | 77.09% | 75.75% | 0.7913 | 0.7358 | 23.8079 | 0.8373 | 0.7127 | 0.6170 | 0.6792 |
| Raw LM | 837 (25.36%) | 99.18% | 97.34% | 72.72% | 71.28% | 0.8105 | 0.7620 | 21.6703 | 0.8565 | 0.7410 | 0.6533 | 0.5079 |
| Three signals | 882 (26.73%) | 99.18% | 97.65% | 73.72% | 72.47% | 0.8280 | 0.7810 | 20.5936 | 0.8682 | 0.7557 | 0.6683 | 0.4574 |
| Matched SMILES | 888 (26.91%) | 99.18% | 97.65% | 73.40% | 72.09% | 0.8309 | 0.7840 | 20.5852 | 0.8693 | 0.7573 | 0.6703 | 0.4360 |
| RDKit + SMILES | 911 (27.61%) | 99.18% | 97.95% | 74.39% | 72.93% | 0.8304 | 0.7843 | 20.4655 | 0.8706 | 0.7605 | 0.6732 | 0.4286 |

The [earlier paired tables](#paired-generation-results) give the M4-B
and M5-2 baselines. On 3,273 prompts, exact hits progressed from
504 (M4-B v1) or 526 (v2 rescoring) to 809 (M5-2), then **882**
(M6-1B control). These historical changes are not isolated verifier
effects. Within the current bank, the symbolic arm recovered **911**,
29 more than control and 23 more than matched SMILES. It fixed 136 raw
errors but lost 62 raw hits. Of 1,573 prompts with the answer available,
662 still went unselected. Neither verifier reached 30%.

The two verifiers shared 73 abstentions (72 overflows, one with no
scorable candidate). The B10 bank took 108.44 s; verifying 29,664
distinct prompt–candidate pairs took 9.01 s for SMILES and 12.66 s
for RDKit, excluding shared descriptor processing and outcome metrics.

### Eight original hand-written descriptions

The same prompts and canonical targets as [M5-2](#m5-2-probe-comparison).
These examples are not guaranteed absent from training. M3 Flow ×8
matched **0/8**, M4-B **3/8**, M5-2 **2/8**. The M6-1B control and both
M6-2 comparisons recovered the **same four of eight**, all the answers
the beam contained.

Each structure is shown as formula / chain length / zero-based CIP
sites. “Exact” includes stereochemistry. The chain is the diameter in
carbon vertices outside rings and aromatic systems, not total carbons.
The bank columns check exact presence before and after re-encoding
eligibility.

| Target | In bank / scorable | Target formula / chain / sites | Three signals | SMILES | RDKit + SMILES | RDKit Morgan |
|:--|--:|--:|--:|--:|--:|--:|
| Fluorobenzene | yes / yes | C6H5F / 0 / — | **exact** | **exact** | **exact** | 1.0000 |
| 3-Fluoropyridine | yes / yes | C5H4FN / 0 / — | **exact** | **exact** | **exact** | 1.0000 |
| Aspirin | yes / yes | C9H8O4 / 2 / — | **exact** | **exact** | **exact** | 1.0000 |
| L-serine | no / no | C3H7NO3 / 3 / 1:S | C4H9NO3 / 4 / 1:R | C4H9NO3 / 4 / 1:R | C5H11NO3 / 3 / 1:S | 0.2593 |
| Beta-lactam | no / no | C3H5NO / 0 / — | C4H7NO / 0 / — | C4H7NO / 0 / — | C4H7NO / 0 / — | 0.6250 |
| Methyl beta-D-glucoside | yes / yes | C7H14O6 / 1 / 2:R, 4:R, 7:S, 9:S, 11:R | **exact** | **exact** | **exact** | 1.0000 |
| Caffeine | no / no | C8H10N4O2 / 1 / — | C8H14N4O2 / 1 / — | C8H14N4O2 / 1 / — | C8H14N4O2 / 1 / — | 0.1739 |
| Palmitic acid | no / no | C16H32O2 / 16 / — | C19H38O / 19 / — | C19H38O / 19 / — | C18H38 / 18 / — | 0.4706 |

<details><summary>Canonical probe predictions from the locked bank</summary>

| Probe | Three signals | SMILES only | RDKit + SMILES |
|:--|--:|--:|--:|
| Fluorobenzene | `Fc1ccccc1` | `Fc1ccccc1` | `Fc1ccccc1` |
| 3-Fluoropyridine | `Fc1cccnc1` | `Fc1cccnc1` | `Fc1cccnc1` |
| Aspirin | `CC(=O)Oc1ccccc1C(=O)O` | `CC(=O)Oc1ccccc1C(=O)O` | `CC(=O)Oc1ccccc1C(=O)O` |
| L-serine | `N[C@@H](CO)CC(=O)O` | `N[C@@H](CO)CC(=O)O` | `C[C@@H](CO)NC(=O)CO` |
| Beta-lactam | `O=C1CCCN1` | `O=C1CCCN1` | `O=C1CCCN1` |
| Methyl beta-D-glucoside | `CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O` | `CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O` | `CO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O` |
| Caffeine | `CNC(=O)c1c(N(C)C)[nH]c(=O)n1C` | `CNC(=O)c1c(N(C)C)[nH]c(=O)n1C` | `CNC(=O)c1c(N(C)C)[nH]c(=O)n1C` |
| Palmitic acid | `CCCCCCCCCCCCCCCCCCC=O` | `CCCCCCCCCCCCCCCCCCC=O` | `CCCCCCCCCCCCCCCCCC` |

</details>

All five assigned sites matched in methyl β-D-glucoside. For L-serine,
the symbolic prediction has an S label but on the wrong graph; this is
not a stereo correction. The other misses were a five-membered ring
instead of a four-membered β-lactam, four extra hydrogens for caffeine,
and a C18 alkane instead of C16 palmitic acid. The control predicted a
C19 aldehyde for the acid. A reranker alone cannot fix any of these four
when restricted to this bank.

### PCDes · locked external transfer

The original M5-2 index manifest (`90405475…`) and both source digests
matched. No text edits, fine-tuning, checkpoint selection, or weight
search used PCDes. We decoded each of the 583 selected paragraphs
once per decoding rule and sliced the same outcomes to 570, excluding
the 13 entries previously exposed to the Stage-1 unpaired corpus.
These nested sets are not independent. Disjointness concerns specified
identity sets, not all scientific pretraining or unrecorded historical
mutations. Prior aggregate PCDes results were known.

**Paired-disjoint · 583**

| Method | Exact | Valid | Unique | Novel¹ | Novel² | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Morgan | FCD ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Greedy | 17 (2.92%) | 100.00% | 94.00% | 91.06% | 83.58% | 0.4814 | 0.3540 | 43.6192 | 0.5916 | 0.4300 | 0.2886 | 5.3894 |
| Raw LM | 21 (3.60%) | 100.00% | 93.65% | 88.28% | 75.09% | 0.4774 | 0.3662 | 38.4048 | 0.6224 | 0.4672 | 0.3338 | 4.9171 |
| Three signals | 22 (3.77%) | 100.00% | 94.00% | 90.15% | 80.29% | 0.5116 | 0.3881 | 38.7959 | 0.6308 | 0.4754 | 0.3336 | 4.7210 |
| Matched SMILES | 20 (3.43%) | 100.00% | 94.17% | 90.35% | 80.33% | 0.5165 | 0.3907 | 39.0823 | 0.6290 | 0.4716 | 0.3287 | 4.7162 |
| RDKit + SMILES | 22 (3.77%) | 100.00% | 94.00% | 90.88% | 81.39% | 0.5081 | 0.3852 | 39.2899 | 0.6294 | 0.4715 | 0.3286 | 4.7205 |

**All-disjoint · 570**

| Method | Exact | Valid | Unique | Novel¹ | Novel² | BLEU-2 | BLEU-4 | Edit ↓ | MACCS | RDK | Morgan | FCD ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Greedy | 17 (2.98%) | 100.00% | 93.86% | 90.84% | 83.18% | 0.4783 | 0.3505 | 43.4754 | 0.5907 | 0.4279 | 0.2891 | 5.4757 |
| Raw LM | 20 (3.51%) | 100.00% | 93.51% | 87.99% | 74.67% | 0.4739 | 0.3618 | 38.2316 | 0.6209 | 0.4651 | 0.3328 | 5.0085 |
| Three signals | 21 (3.68%) | 100.00% | 93.86% | 89.91% | 80.00% | 0.5101 | 0.3852 | 38.5912 | 0.6293 | 0.4736 | 0.3326 | 4.8216 |
| Matched SMILES | 19 (3.33%) | 100.00% | 94.04% | 90.11% | 80.04% | 0.5135 | 0.3867 | 38.9000 | 0.6272 | 0.4695 | 0.3277 | 4.8052 |
| RDKit + SMILES | 21 (3.68%) | 100.00% | 93.86% | 90.65% | 81.12% | 0.5058 | 0.3815 | 39.0807 | 0.6275 | 0.4689 | 0.3276 | 4.8261 |

M4-B recovered **3** and M5-2 **10** on each subset. M6-1B reached
**22/583** and **21/570**. The RDKit arm recovered exactly the same
rows as the control and reduced mean Morgan by about .005. Matched
SMILES missed two of those rows. The improvement over M5-2 therefore
does not demonstrate a verifier gain on PCDes.

Median description length was 93 / 92 WordPieces (583 / 570); the
maximum was 437. Both sets contained 17 repeated descriptions beyond
their first occurrence. The 222-token cap truncated 22 descriptions
(3.77% / 3.86%), dropping 1,146 tokens. Each method recovered one of
those 22. On 583 prompts both verifiers abstained eight times: seven
overflows and one prompt without a scorable candidate.

#### Coverage and retrieval

Oracle exact asks whether *any* draw matched. Fingerprint columns use
independent maxima. The scorable oracle excludes candidates that
failed re-encoding, not those skipped by whole-prompt verifier fallback.

| Pool | Exact | Morgan | MACCS | Scorable exact | Scorable Morgan | Scorable MACCS |
|:--|--:|--:|--:|--:|--:|--:|
| 3273 | 1573 (48.06%) | 0.7747 | 0.9266 | 1573 (48.06%) | 0.7745 | 0.9262 |
| 3300 | 1573 (47.67%) | 0.7684 | 0.9190 | 1573 (47.67%) | 0.7682 | 0.9186 |
| 583 | 55 (9.43%) | 0.4443 | 0.7219 | 55 (9.43%) | 0.4433 | 0.7201 |
| 570 | 54 (9.47%) | 0.4448 | 0.7212 | 54 (9.47%) | 0.4437 | 0.7193 |

Frozen v2 paired-row retrieval, percentages. Stable source-order ties,
one paired target even with repeated captions. The 570-way similarity
matrix was ranked independently. Only eligible references enter the
ChEBI retrieval pool.

| Pool | T→M R@1 / 5 / 10 | M→T R@1 / 5 / 10 |
|:--|--:|--:|
| 3273 | 63.95 / 90.93 / 95.33 | 64.89 / 91.38 / 95.20 |
| 583 | 26.42 / 49.91 / 60.72 | 29.85 / 51.80 / 61.58 |
| 570 | 26.84 / 50.00 / 60.88 | 30.00 / 51.93 / 61.75 |

#### Literature compatibility panel

InChI identity over **all** rows and radius-2 sparse count Morgan
similarity over **valid pairs only**. These complement rather than
replace the strict metrics. Historical aggregate-only rows are not
retroactively converted.

| Method | InChI / 3,273 | Count M | InChI / 3,300 | Count M | InChI / 583 | Count M | InChI / 570 | Count M |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Greedy | 796 (24.32%) | 0.6479 | 796 (24.12%) | 0.6479 | 17 (2.92%) | 0.3052 | 17 (2.98%) | 0.3057 |
| Raw LM | 843 (25.76%) | 0.6822 | 843 (25.55%) | 0.6822 | 21 (3.60%) | 0.3477 | 20 (3.51%) | 0.3470 |
| Three signals | 890 (27.19%) | 0.6980 | 890 (26.97%) | 0.6980 | 22 (3.77%) | 0.3500 | 21 (3.68%) | 0.3494 |
| Matched SMILES | 896 (27.38%) | 0.6998 | 896 (27.15%) | 0.6998 | 20 (3.43%) | 0.3431 | 19 (3.33%) | 0.3422 |
| RDKit + SMILES | 919 (28.08%) | 0.7023 | 919 (27.85%) | 0.7023 | 22 (3.77%) | 0.3449 | 21 (3.68%) | 0.3439 |

#### Paired uncertainty

Each row contrasts the RDKit arm against the named baseline **on the
same bank**. Wins and losses are discordant exact matches. For each
contrast, 10,000 paired percentile bootstrap samples (seed 42) resample
normalized description clusters and retain all their rows. Exact
differences are percentage points; Morgan differences are raw similarity
units. The two-sided exact McNemar test assumes independent rows; the
last column excludes all repeated-caption clusters. These are nominal
intervals and p-values, not adjusted for multiple comparisons or
training-seed variability. Historical aggregate deltas are unpaired.

| Scope · RDKit minus | Wins | Losses | Δ exact pp [95% CI] | Δ Morgan [95% CI] | p (rows) | p (singletons) |
|:--|--:|--:|--:|--:|--:|--:|
| 3273 · Three signals | 70 | 41 | 0.886 [0.275, 1.497] | 0.004904 [0.001865, 0.008066] | 0.007585 | 0.007585 |
| 3273 · Matched SMILES | 68 | 45 | 0.703 [0.061, 1.344] | 0.002926 [-0.000009, 0.005910] | 0.03802 | 0.03802 |
| 3300 · Three signals | 70 | 41 | 0.879 [0.273, 1.515] | 0.004864 [0.001766, 0.007912] | 0.007585 | 0.007585 |
| 3300 · Matched SMILES | 68 | 45 | 0.697 [0.061, 1.333] | 0.002902 [-0.000078, 0.005798] | 0.03802 | 0.03802 |
| 583 · Three signals | 0 | 0 | 0.000 [0.000, 0.000] | -0.004951 [-0.012496, 0.002428] | 1.000 | 1.000 |
| 583 · Matched SMILES | 2 | 0 | 0.343 [0.000, 0.864] | -0.000059 [-0.007196, 0.007224] | 0.5000 | 0.5000 |
| 570 · Three signals | 0 | 0 | 0.000 [0.000, 0.000] | -0.005069 [-0.012747, 0.002313] | 1.000 | 1.000 |
| 570 · Matched SMILES | 2 | 0 | 0.351 [0.000, 0.887] | -0.000111 [-0.007309, 0.007342] | 0.5000 | 0.5000 |

On eligible ChEBI, the exact contrast with matched SMILES was
**+0.70 pp** (68 fixes, 45 regressions). Its nominal p = .038 would not
pass a two-contrast Bonferroni threshold of .025, and the corresponding
Morgan interval includes zero. Against control, the exact and Morgan
intervals both exclude zero. This supports a ranking gain on this trace,
not a universal descriptor advantage. It does not change the production
choice.

### Verification and recovery

The implementation under evaluation is `f05076b`. Windows and the A800
host each passed **180 CPU tests**, including offline training, interrupted
resume, label permutation, prompt abstention, stale-lock rejection and
one-use final evaluation. The initial worker queue exhausted file
descriptors while passing unused tensors. We removed those tensors from
worker jobs and raised the file limit. The 40-worker rebuild finished
in 98.5 s. The [five-file backup](https://github.com/six-ssp/T2S-Text2Smiles/blob/d0938caaac6e0c3adf3d0a0068dc664e3187e33e/README.md#reproduce-m6)
contains only inference exports and reports, not training state or
datasets. On the intact A800 workspace, resume training from
`latest.pt` if interrupted. A completed final evaluation refuses to
run again.

| Local backup file | Verified SHA-256 (A800 and Windows) |
|:--|:--|
| `verifier_neuro_best.pt` | `e1095fd7294fd026625cb82d7f0c717350ab584e8242924d7ded090ad796d012` |
| `verifier_smiles_best.pt` | `c9cdaf16e7f2862d30511b61c07b60e63643db05d10d2ece7ff42686e96ac8da` |
| `weights.json` | `034bdc6c608b2efbc72e95bab45b94716cda4047d15375500a1ee2a5ba6bdc6b` |
| `metrics.json` | `64b5d4e772868a40df85e0b92e500c2f39525d58d799444b8848742227a342f5` |
| `pcdes_zeroshot.json` | `f40d8376f24dc414a223d8e38f1e481e1a25565bea6df29e9875965c31449f79` |

## Earlier results · M0–M5-2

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

The [training overlay](../../configs/m5_hybrid.yaml) uses the M1 Phase A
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

[Recovery commands](https://github.com/six-ssp/T2S-Text2Smiles/blob/d0938caaac6e0c3adf3d0a0068dc664e3187e33e/README.md#m4-re-encoded-consensus-and-dual-memory-decoding).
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
