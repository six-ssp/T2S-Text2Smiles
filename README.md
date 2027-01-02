<div align="center">

# T2S-Text2Smiles

**From scientific descriptions to molecular structures: BiomedBERT, SciBERT and RDKit-guided ranking**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch AMP](https://img.shields.io/badge/PyTorch-FP16_%2F_BF16-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![RDKit and SELFIES](https://img.shields.io/badge/RDKit-SELFIES-167D73?style=flat-square)
![T4 and A800](https://img.shields.io/badge/NVIDIA-T4_%2F_A800-497A20?style=flat-square&logo=nvidia&logoColor=white)
![ChEBI-20 InChIKey audit](https://img.shields.io/badge/ChEBI--20-InChIKey_audit-126B83?style=flat-square)
![License not specified](https://img.shields.io/badge/License-not_specified-64748B?style=flat-square)

[Results](docs/RESULTS.md) · [M8-2 dual space](docs/M8_2_RUN.md) · [M8-1 GRPO](docs/M8_1_RUN.md) · [PCDes](#pcdes--external-zero-shot-benchmark) · [M6 design](docs/M6_RESEARCH.md) · [Dashboard](#live-monitoring-dashboard) · [Run M7](#reproduce-m7) · [All stages](#reproducing-each-stage)

</div>

## M9-3 · Supervised PCDes (Table 2)

The supervised PCDes branch starts from the protected M9-2 **Broad**
checkpoint, not the ChEBI-tuned generator that achieved **54.72%**.
On the official KV-PLM test split, SMILES-only reranking achieved
**944/2,998 strict matches (31.49%)**. Align-PCDes and the RDKit
verifier each achieved 934 (31.15%). The paired difference between
the verifiers was inconclusive (exact McNemar p = .387).

| PCDes strict Exact | Raw B16 | Two-root | Align-PCDes | SMILES-only | RDKit | Oracle@16 |
|---|---:|---:|---:|---:|---:|---:|
| Eligible · 2,980 | 30.87% | 31.24% | 31.34% | 31.68% | 31.34% | 48.19% |
| Non-wildcard · 2,998 | 30.69% | 31.05% | 31.15% | 31.49% | 31.15% | 47.90% |
| Raw · 3,000 | 30.67% | 31.03% | 31.13% | 31.47% | 31.13% | 47.87% |
| Matched · 570 | 14.91% | 14.74% | 14.56% | 14.91% | 14.56% | 24.74% |

All four panels use one locked trace. The 2,998 non-wildcard rows
include one reference that failed RDKit sanitization, scored as a miss.
No supervised training key intersected PCDes validation or test. Earlier
pretraining excluded official test identities but not validation as a
whole. See [split audit and reproduction](docs/M9_3_RUN.md) and
[retrieval, generation and paired intervals](docs/M9_3_METRICS.md).

## M9-2 · Native-384 text-to-molecule generation

One BiomedBERT-large generator produced **1,622/3,273 exact molecules
without reranking**. Frozen Align v5 raised this to 1,671; adding the
new RDKit verifier raised it to **1,791**. All three tracks used the same
canonical Beam-16 bank and validation-locked rules.

| Strict canonical Exact | Pure B16 | Align v5 | Align + v3 | Oracle@16 |
|---|---:|---:|---:|---:|
| ChEBI-20 ≤256 · 3,273 | 49.56% | 51.05% | **54.72%** | 71.83% |
| ChEBI-20 full · 3,300 | 49.15% | 50.64% | **54.27%** | 71.24% |
| PCDes · 583 | 11.66% | **12.35%** | 11.66% | 19.90% |
| PCDes strict · 570 | 11.93% | **12.63%** | 11.93% | 20.35% |

The [protocol](docs/M9_2_RUN.md) reuses the sealed 1,075,000-pair Broad
set and admits 26,155 ChEBI rows for Deep. On the historical 3,273 rows
v3 gained 19.71 percentage points over M8-2 RDKit (paired 95% CI
18.12–21.33). The verifier did not improve PCDes Exact over pure decoding.
The [ablations and paired results](docs/M9_2_METRICS.md) also show no
validation Exact advantage from retaining the bridge at inference.
No retuning on either external panel; `test_previously_seen: true`.

## M9-1 · Native-384 representation learning

The [M9-1 protocol](docs/M9_1_RUN.md) separates molecular reconstruction
and text–molecule retrieval from downstream generation. Its audited training
corpus contains **1,075,000 pairs** (595,000 natural descriptions and 480,000
systematic names) and **1,050,375 unique molecular identities**. Both pools
exclude the full ChEBI validation and test panels, all identifiable structures
in the official PCDes test range, and both retention panels. Neither full
InChIKeys, connectivity blocks nor known CIDs overlap the deny-list.

**PerceiverChemVAE-XL** reconstructed 3,190 of 3,290 ChEBI test molecules
at the native 384-token limit (96.96% Exact, 100% valid). **BiomedBERT-large
Align v5** retrieved the paired molecule first for 78.97% of descriptions on
that panel and 45.96% on the strict 570-way zero-shot PCDes panel.

| Evaluation panel | Reconstruction Exact | Text → molecule R@1 | Molecule → text R@1 |
|:--|--:|--:|--:|
| ChEBI validation ≤256 | 97.13% | 79.54% | 77.79% |
| ChEBI validation ≤384 | 96.72% | 79.39% | 77.74% |
| ChEBI test ≤256 | 97.46% | 78.95% | 77.85% |
| ChEBI test ≤384 | 96.96% | 78.97% | 77.84% |
| PCDes 583 | Not evaluated | 45.63% | 45.97% |
| PCDes 570 | 96.14% | 45.96% | 46.49% |

Both models were selected on ChEBI validation ≤384 alone. Relative to
M7-2 v4, text-to-molecule R@1 rose by 8.13 percentage points on the
matched ChEBI test ≤256 panel and 8.59 points on PCDes 570.
[Full metrics and limitations](docs/RESULTS.md#m9-1--representation-learning)
are separate from the M8 generation results below.

## M8-2 · Does the generator use its molecular bridge?

**Yes on validation, but preference updates did not improve the selected
model.** Replacing the learned bridge with null slots reduced canonical
Exact from 165 to 153 of 512 for greedy decoding and from 177 to 170 for
Beam-16. All six updated RPO checkpoints on 256 validation prompts trailed
the SFT initialization. The selection rule retained step zero.

| Validation-locked rule | ChEBI 3,273 | ChEBI 3,300 | Probes | PCDes 583 / 570 |
|:--|--:|--:|--:|--:|
| **Production: SFT canonical Beam-10** | **1,068 (32.63%)** | **1,068 (32.36%)** | 5/8 | 29 / 29 |
| Beam-16 + frozen v4 cosine | 1,056 (32.26%) | 1,056 (32.00%) | 5/8 | 31 / 31 |
| Optional Beam-16 + M7-2 RDKit verifier | 1,146 (35.01%) | 1,146 (34.73%) | 5/8 | 32 / 32 |

Only the optional verifier exceeded 35% on the 3,273 matched prompts.
Its one-hit lead over M7-2 dual RDKit was inconclusive (248 wins, 247
losses; exact McNemar p = 1). M8-2 decoded all 3,300 prompts. None of
the 27 additional rows was an exact match. Earlier milestones used this
benchmark (`test_previously_seen: true`).

[Interpretation](docs/RESULTS.md#m8-2--dual-space-generation) ·
[All metrics and paired intervals](docs/M8_2_METRICS.md) ·
[Training, recovery and verification](docs/M8_2_RUN.md)

## M8-1 · Can training improve the first hypothesis?

**Neither GRPO arm reached 35% without reranking.** Starting from the same
clean M7-2 BiomedBERT generator, tiered GRPO recovered **1,048/3,273**
greedy structures versus 1,035 for SFT (paired p=.267). At raw Beam-16
it recovered **1,072** versus 1,070 for SFT and 1,067 for exact-only GRPO.
The tiered reward gave more groups a learning signal, but none of the
four matched decoding comparisons established an Exact advantage.

Validation selected **tiered Beam-10** for pure generation (1,073 test
hits) and **exact-only + frozen cosine** overall (1,095 test hits).
On 570 strict PCDes examples they recovered 24 and 30, respectively.
ChEBI is a previously evaluated benchmark (`test_previously_seen: true`);
strict isomeric Exact is distinct from InChI agreement.

[Findings and validation lock](docs/RESULTS.md#m8-1--matched-policy-optimization) ·
[All metrics and paired intervals](docs/M8_1_METRICS.md) ·
[Protocol, restart and reproduction](docs/M8_1_RUN.md)

## M7-2 findings

- **34.40% exact on ChEBI-20 with one generator.** The clean BiomedBERT model with RDKit ranking recovered **1,126/3,273** structures. That is 215 more than M6-2 RDKit (+6.57 percentage points, paired 95% CI +5.19 to +7.97).
- **The ensemble improved similarity, not exact recovery.** Validation selected the dual SMILES-only rule: **1,117/3,273**, Morgan **.7324** versus .7278 for the single. A separately locked RDKit ensemble reached **1,145/3,273 (34.98%)** and .7349. It did not win validation, so we report it without switching the production rule.
- **Zero-shot transfer:** both selected rules recovered **31/570** strict PCDes structures, up from 21 for M6. BiomedBERT retrieval reached **37.37 / 65.44 / 74.74%** text→molecule R@1/5/10. On eight hand-written probes the single recovered **6**, the ensemble **5**.

[Full metrics and uncertainty](docs/RESULTS.md#one-locked-chebi-20-test-evaluation) · [What the validation lock selected](docs/RESULTS.md#what-the-lock-selected) · [Run M7](#reproduce-m7)

## Architecture Overview

M8-2 replaces the null slots of the M7-2 generator below with a
[jointly trained bridge](src/t2s/models/dual_space_generator.py). Its
48 queries predict canonical VAE latents even when the decoder learns
an alternate spelling. A separate mode token selects the spelling;
the decoder supports 384 positions without extending the frozen teacher.

```mermaid
flowchart TD
    Q["Scientific description"] --> T["BiomedBERT full text<br/>live token memory"]
    Q --> S["SciBERT + MLP v2"]
    T --> H["M7 · Hybrid v4<br/>512 × 8 decoder · 48 null slots"]
    S --> G["M6-1B · Hybrid v3<br/>384 × 6 decoder"]
    H --> A["Single · independent B10 or B16"]
    H -->|B10| P["Dual · pool and deduplicate<br/>canonical isomeric SMILES"]
    G -->|B10| P
    A --> F["LM + v4 cosine + Morgan consensus"]
    P --> D["Max LM + agreement + pooled consensus<br/>0.65 v4 cosine + 0.35 v2 cosine"]
    Q --> V["Fresh BiomedBERT cross-encoder"]
    A --> C["Candidate SMILES"]
    P --> C
    C --> V
    C --> R["RDKit · composition, rings, charge,<br/>chain, fragments and stereochemistry"]
    R -->|symbolic arm only| V
    F --> L["Validation selects width, arm and weights<br/>SHA-256 lock"]
    D --> L
    V -->|optional normalized score| L
    L --> E["One locked evaluation<br/>ChEBI-20 · eight probes · PCDes"]
    classDef learned fill:#eaf3ff,stroke:#3876a1,color:#163956
    classDef decode fill:#e2f5ee,stroke:#27846d,color:#134c3d
    class T,S,H,G,V learned
    class A,P,D,F,R,L,E decode
```

### Architecture & Key Design Choices

**Test the prior instead of assuming it helps.** M3 compares an MLP and Rectified Flow under the same frozen encoders. M6-1B uses the M5-1 SciBERT aligner and MLP v2. M7-1 pairs a larger chemical decoder with BiomedBERT. On identical validation prompts, replacing its MLP v4 outputs with learned null slots raises greedy recovery from **125 to 149** and three-signal Beam-10 from **135 to 166**. M7-2 also tests a separate 35-epoch Deep run that never feeds an MLP prediction to the decoder.

**Score the graph each model actually generated.** The single model re-encodes candidates with the frozen v4 chemical tower. The ensemble pools two ten-way searches, keeps stereoisomers distinct and uses both frozen aligners on every eligible graph. Duplicate draws still vote in Morgan consensus. Agreement requires support from both generators.

**Separate the effect of descriptors from text–SMILES matching.** Two [cross-encoders](src/t2s/models/verifier.py) start from the same biomedical language model and see the same shuffled eight-way lists. One reads case-sensitive SMILES alone alongside the prompt. The other adds [typed RDKit fields](src/t2s/utils/symbolic.py), without the 11 SMARTS tags. Neither receives gold features, beam rank or LM scores. The mined negatives are held out from **Deep updates only**: the Broad initialization had already seen ChEBI training pairs.

## Benchmark Progression · M0 → M7-2

**Data and reconstruction** · M0 retained **26,252** training rows after excluding 147 with held-out InChIKeys; 26,015 fit the length budget. M5-1 added **120,000** PubChemSTM pairs with zero InChIKey or CID overlap across all three ChEBI splits. M7-1 used 280,000 external pairs and 400,000 unlabeled structures, excluding the protected evaluation identities. [Source and overlap audit](docs/M7_1_RUN.md).

| Stage | Reconstruction on `val_len256` | Exact ↑ | Morgan ↑ |
|:--|:--|--:|--:|
| M1-v1 | Original VAE | 42.36% | 0.7173 |
| M1-v2 | Phase B · ChEBI fine-tuning | 87.02% | 0.9414 |
| M1-v2 | **Phase A · selected EMA** | 88.64% | 0.9492 |
| M7-1 | PerceiverChemVAE-Large · 48 × 32 | **95.72%** | **0.9841** |

**Retrieval** · Recall@1 / 5 / 10 (%) for the paired row among all eligible candidates. The reference is present in the pool; generation has no such guarantee.

| Stage | Aligner | Split | Text → molecule | Molecule → text |
|:--|:--|:--|--:|--:|
| M2 | v1 | Val | 64.26 / 89.68 / 93.46 | 63.23 / 89.52 / 93.83 |
| M5-1 | v2 · hard negatives | Val | 64.69 / 91.48 / 94.72 | 65.27 / 90.90 / 94.69 |
| M7-1 | v4 · BiomedBERT | Val | **71.87 / 92.91 / 95.42** | **72.97 / 93.16 / 95.75** |
| M2 | v1 | Test | 63.49 / 89.43 / 93.55 | 63.21 / 90.31 / 94.07 |
| M5-1 | v2 · hard negatives | Test | 63.95 / 90.99 / 95.36 | 64.93 / 91.38 / 95.20 |
| M7-2 | v4 · BiomedBERT | Test | 70.82 / 93.83 / 96.52 | 71.40 / 93.13 / 96.39 |

**Generation** · Exact counts compare canonical isomeric SMILES. Morgan uses radius-2, 2,048-bit fingerprints and scores invalid predictions as zero. M7-2 single uses clean Beam-16. Dual pools Beam-10 from clean M7 and M6-1B. The three-signal grid control selected zero consensus at B16. “Locked” marks validation winners within each milestone and track.

| Stage | Method | Split | Exact ↑ | Morgan ↑ | FCD ↓ |
|:--|:--|:--|--:|--:|--:|
| M3A | MLP v1 | Val | 36 (1.10%) | 0.3091 | 2.6310 |
| M5-1 | MLP v2 | Val | 64 (1.95%) | 0.3134 | 2.6349 |
| M3A | MLP v1 | Test | 45 (1.37%) | 0.3069 | 2.8177 |
| M3B | Flow ×1 | Test | 113 (3.45%) | 0.3236 | 3.8455 |
| M3B | Flow ×8 · latent cosine | Test | 100 (3.06%) | 0.3185 | 3.8610 |
| M4-A | Flow ×8 · decoded cosine + MBR | Test | 166 (5.07%) | 0.3808 | 2.8450 |
| M4-B | Hybrid · greedy | Test | 430 (13.14%) | 0.5378 | 0.8750 |
| M4-B | Hybrid · Beam=8 | Test | 479 (14.63%) | 0.5851 | 0.6035 |
| M4-B | Beam=8 · v1 reranking | Test | 504 (15.40%) | 0.5953 | 0.5737 |
| M5-1 | M4-B Beam=8 · v2 reranking | Test | 526 (16.07%) | 0.5994 | 0.5712 |
| M5-2 | Hybrid v2 · greedy | Test | 725 (22.15%) | 0.6039 | 0.7229 |
| M5-2 | Beam=10 · raw (also top-8 raw) | Test | 765 (23.37%) | 0.6453 | 0.5242 |
| M5-2 | Top-8 prefix · v2 reranking | Test | 811 (24.78%) | 0.6592 | 0.4860 |
| M5-2 | Beam=10 · v2 reranking | Test | 809 (24.72%) | 0.6591 | 0.4836 |
| M6-1B | Hybrid v3 · greedy | Test | 791 (24.17%) | 0.6221 | 0.6657 |
| M6-1B | Beam=10 · raw | Test | 837 (25.57%) | 0.6587 | 0.4907 |
| M6-1B | **Three signals · locked** | Test | **882 (26.95%)** | **0.6738** | **0.4384** |
| M6-2 | + SMILES-only verifier | Test | 888 (27.13%) | 0.6758 | 0.4168 |
| M6-2 | + RDKit neuro-symbolic verifier | Test | 911 (27.83%) | 0.6787 | 0.4086 |
| M7-2 | Single · greedy | Test | 1035 (31.62%) | 0.6921 | 0.4766 |
| M7-2 | Single · raw B16 | Test | 1070 (32.69%) | 0.7125 | 0.3942 |
| M7-2 | Single · control | Test | 1093 (33.39%) | 0.7261 | 0.3516 |
| M7-2 | Single · SMILES | Test | 1104 (33.73%) | 0.7280 | 0.3531 |
| M7-2 | Single · RDKit (locked) | Test | 1126 (34.40%) | 0.7278 | 0.3291 |
| M7-2 | Dual · no verifier | Test | 1123 (34.31%) | 0.7324 | 0.3311 |
| M7-2 | Dual · SMILES (locked) | Test | 1117 (34.13%) | 0.7324 | 0.3455 |
| M7-2 | Dual · RDKit | Test | 1145 (34.98%) | 0.7349 | 0.3186 |

> **Scope.** Val = `val_len256` (3,274); Test = `test_len256` (3,273). The full `test_rdkit` denominator counts 26 overlength rows and one failed conversion as empty predictions. Test was previously seen across stages. [Full progression, ablations and selection rules →](docs/RESULTS.md)

In M6-2, Beam=10 generated the exact graph for **1,573** eligible test prompts (48.06%). Against SMILES alone, RDKit corrected 68 selections and lost 45: **+0.70 percentage points** (10,000 paired bootstrap draws, 95% CI +0.06 to +1.34; nominal exact McNemar *p* = .038). This single-seed comparison did not change the validation decision.

M7-2 covered **1,886** references in B16 and **1,932** in the pooled bank. Single RDKit gained 33 hits over the single grid control (p = .0090). At identical coefficients, RDKit gained 26 hits over SMILES (p = .052). These are paired, two-sided exact McNemar tests on one training seed. See [all contrasts](docs/RESULTS.md#paired-inference).

### Literature compatibility panel

InChI equality can differ from strict SMILES identity. Sparse count Morgan averages **valid pairs only**, so the 27 empty predictions lower strict scores but do not enter this similarity mean. These are alternate metrics on the same predictions, not additional runs.

| Rule | Strict exact / 3,300 | Strict Morgan / 3,300 | InChI exact / 3,273 | InChI exact / 3,300 | Sparse Morgan |
|:--|--:|--:|--:|--:|--:|
| Three signals · locked | 882 (26.73%) | 0.6683 | 890 (27.19%) | 890 (26.97%) | 0.6980 |
| + SMILES only | 888 (26.91%) | 0.6703 | 896 (27.38%) | 896 (27.15%) | 0.6998 |
| + RDKit | 911 (27.61%) | 0.6732 | 919 (28.08%) | 919 (27.85%) | 0.7023 |
| M7-2 Single · control | 1093 (33.12%) | 0.7202 | 1102 (33.67%) | 1102 (33.39%) | 0.7451 |
| M7-2 Single · SMILES | 1104 (33.45%) | 0.7221 | 1112 (33.97%) | 1112 (33.70%) | 0.7471 |
| M7-2 Single · RDKit (locked) | 1126 (34.12%) | 0.7218 | 1135 (34.68%) | 1135 (34.39%) | 0.7474 |
| M7-2 Dual · no verifier | 1123 (34.03%) | 0.7264 | 1133 (34.62%) | 1133 (34.33%) | 0.7513 |
| M7-2 Dual · SMILES (locked) | 1117 (33.85%) | 0.7264 | 1129 (34.49%) | 1129 (34.21%) | 0.7516 |
| M7-2 Dual · RDKit | 1145 (34.70%) | 0.7289 | 1158 (35.38%) | 1158 (35.09%) | 0.7542 |

### M6-1B · How many answers are already in the beam?

Archived T4 results on the first **512** eligible validation prompts. The three-signal rule uses 0.25 × length-normalized log probability + cosine after re-encoding + 0.10 × mean Morgan similarity to the other beams. The oracle counts prompts with at least one exact structure; it needs the reference and cannot select predictions in production.

| Candidate bank | Raw exact | Three-signal exact | Morgan | Oracle exact | Available but missed |
|:--|--:|--:|--:|--:|--:|
| Prefix-8 of Beam=10 | 146 | 154 | 0.6895 | 252 | 98 |
| Beam=10 | 146 | 154 | 0.6883 | 257 | 103 |
| Independent Beam=16 | 146 | 153 | 0.6890 | 266 | 113 |

### M6-2 · Why the control stayed locked

The A800 regenerated both searches on the same 512 prompts. Each verifier used the RDKit arm’s validation-selected coefficients at that width. The width-16 control selected **zero** consensus weight, unlike the archived T4 row above.

| Width | Control · exact / Morgan | SMILES only | RDKit | RDKit gain vs control |
|:--|--:|--:|--:|--:|
| 10 | 154 / 0.6882 | 156 / 0.6921 | 157 / 0.6951 | +3 |
| 16 | 153 / 0.6877 | 155 / 0.6982 | 157 / 0.7006 | +4 |

Neither gain reached five hits. The [evaluator](scripts/eval_m6_2.py) locked Beam=10 with weights **0.25 / 1 / 0.10 / 0** for LM, cosine, consensus and verifier respectively. Both diagnostic arms used **0.025** for the verifier. Shuffling the verifier prompts reduced RDKit fusion from 157 to 155 hits; removing them reduced it to 146. The generator and cosine scorer still used the original descriptions.

## PCDes · External Zero-Shot Benchmark

We used the [official KV-PLM test indices](https://github.com/thunlp/KV-PLM/blob/83f6292f559fef4a17e179c9611c8e84a9d31905/Ret/sci_preprocess.py#L32-L41), with one released paragraph per structure. From 3,000 rows, **583** passed the length, vocabulary, structure and deduplication checks with no InChIKey overlap against PubChemSTM or any ChEBI split. Removing 13 structures seen in unlabeled Stage-1 training left **570**. All 583 keys were excluded from M7 training. Neither identity audit can certify the original language-model pretraining corpora.

| Method | Exact / 583 | Morgan | Exact / 570 | Morgan |
|:--|--:|--:|--:|--:|
| M4-B · Beam=8 | 3 | 0.2392 | 3 | 0.2394 |
| M5-2 · Beam=10 | 10 | 0.2709 | 10 | 0.2714 |
| **M6-1B · locked** | **22** | **0.3336** | **21** | **0.3326** |
| M6-2 · SMILES only | 20 | 0.3287 | 19 | 0.3277 |
| M6-2 · RDKit | 22 | 0.3286 | 21 | 0.3276 |
| M6-1B · Oracle@10 | 55 | 0.4443 | 54 | 0.4448 |
| M7-2 Single · greedy | 28 | 0.3683 | 28 | 0.3695 |
| M7-2 Single · control | 33 | 0.4310 | 33 | 0.4290 |
| M7-2 Single · SMILES | 32 | 0.4394 | 32 | 0.4375 |
| M7-2 Single · RDKit (locked) | 31 | 0.4183 | 31 | 0.4161 |
| M7-2 Dual · no verifier | 30 | 0.4326 | 30 | 0.4315 |
| M7-2 Dual · SMILES (locked) | 32 | 0.4256 | 31 | 0.4245 |
| M7-2 Dual · RDKit | 31 | 0.4224 | 30 | 0.4209 |
| M7-2 single · Oracle@16 | 81 | 0.5550 | 81 | 0.5544 |
| M7-2 dual · Oracle@20 or fewer | 88 | 0.5671 | 87 | 0.5666 |

The same 583 predictions supply both denominators. There was no PCDes training or retuning. On 570 prompts the single control selected 33 exact structures; single SMILES gave the strongest Morgan (.4375), BLEU-4 (.5493) and FCD (3.9267). The RDKit single improved ChEBI exact but did not improve these transfer metrics over the single control. Oracle exact and Morgan maximize each outcome independently.

| Retrieval · R@1/5/10 (%) | Text → molecule | Molecule → text |
|:--|--:|--:|
| 583 · SciBERT v2 (M6) | 26.42 / 49.91 / 60.72 | 29.85 / 51.80 / 61.58 |
| 583 · BiomedBERT v4 | 37.22 / 65.01 / 73.93 | 40.48 / 65.01 / 74.44 |
| 570 · SciBERT v2 (M6) | 26.84 / 50.00 / 60.88 | 30.00 / 51.93 / 61.75 |
| 570 · BiomedBERT v4 | 37.37 / 65.44 / 74.74 | 41.05 / 64.91 / 74.56 |

## Zero-Shot Molecule Showcase

On the [eight original descriptions](docs/M3_RESULTS.md#eight-hand-written-probes), exact recovery went from M3 **0/8** to M4-B **3/8**, M5-2 **2/8**, M6-2 **4/8**, then M7-2 **6/8 single** and **5/8 dual**. The targets are not certified training-disjoint. The single recovered L-serine and palmitic acid. Both banks contained caffeine, but neither selected it; neither produced β-lactam.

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

¹ Reference appeared in the single / dual candidate bank. ✓ marks a strict match.

## Live Monitoring Dashboard

```powershell
# Windows PowerShell：若仪表盘已运行，直接打开网址，不要重复启动。
cd E:\project\T2S-Text2Smiles
python scripts/dashboard_server.py --port 8765 --poll-interval 15 --remote-host a800 --write-snapshot
# 浏览器打开 http://127.0.0.1:8765，查看训练曲线、检索召回率和重排结果。
# 只保留一个 SSH 轮询进程。A800 快照：E:\t2s_artifacts\live_a800.json。
# Colab 请省略 --remote-host a800；仅查看本地存档时，改用 --no-remote。
```

## Repository Structure

```text
T2S-Text2Smiles/
├── configs/           default_t4.yaml · smoke_cpu.yaml · M5/M6 overlays · m7_1.yaml · verifier_v2.yaml
├── src/t2s/
│   ├── models/        ChemVAE · alignment · flow_prior · hybrid_decoder · verifier
│   ├── data/          SMILES and SELFIES tokenizers
│   └── utils/         RDKit descriptors and metrics · checkpointing · AMP configuration
├── scripts/
│   ├── colab_job.sh · a800_job.sh   Source sync · tmux · verified transfers
│   ├── dashboard_server.py
│   ├── prepare_pubchemstm.py · m5_negatives.py · m5_beams.py
│   ├── train_align_v2.py · cache_latents_v2.py · train_mlp_baseline.py · eval_m5.py
│   ├── train_hybrid_v2.py · eval_hybrid_v2.py · eval_pcdes_zeroshot.py
│   ├── m6_1_run.sh · train_hybrid_v3.py · eval_m6_1_val.py
│   ├── m6_verifier_data.py · train_verifier.py · eval_m6_2.py
│   ├── train_hybrid_v4_clean.py · m7_deep_oof.py · m7_groups.py
│   ├── train_verifier_v2.py · m7_fusion.py · eval_m7_2.py · pull_m7_2.sh
│   ├── train_m8_grpo.py · eval_m8_1.py · pull_m8_1.sh
│   ├── prepare_m8_2_enum.py · train_m8_2.py · m8_2_oof_pairs.py · train_m8_2_rpo.py
│   └── m8_2_run.sh · eval_m8_2.py · pull_m8_2.sh
├── dashboard/         Simplified Chinese monitoring UI
├── docs/              Design · stage reports · RESULTS.md
├── tests/             Offline smoke tests and regression checks
└── AGENTS.md          T4, storage and evaluation rules
```

## Reproducing Each Stage

Run only the next unfinished step. Each `colab_job.sh` launch syncs local sources, starts a detached tmux job and returns **before** it finishes. Check `[tmux] exit=0` in the dashboard before the next launch. See [AGENTS.md](AGENTS.md) for storage and precision requirements.

<a name="reproduce-m7"></a>

<details><summary><strong>M7 · A800 validation, Deep-stage mining, matched verifiers and one locked evaluation</strong></summary>

Start from the [M7-1 corpus, model and cache seals](docs/M7_1_RUN.md) and the original M6-1B and M6-2 archives on the A800. The six compact exports alone cannot rebuild training. Use a fresh M7-2 output namespace, not an already evaluated workspace. First run the [offline Windows checks](#m0-from-a-clean-checkout). In WSL, run one job at a time and inspect its log under `$WORK_ROOT/logs` for `[tmux] exit=0` before continuing. Never sync changed scoring code across a lock.

```bash
cd /mnt/e/project/T2S-Text2Smiles
export COLAB_SSH=a800 COLAB_REMOTE_DIR=/root/autodl-tmp/T2S-Text2Smiles
export WORK_ROOT=/root/autodl-tmp/t2s_work
bash scripts/sync_to_colab.sh
job() { bash scripts/run_remote_tmux.sh "m7_2_$1" "source scripts/a800_env.sh; ulimit -n 65536; $2"; }

job dropped 'python scripts/eval_m7_1_val.py --prior-dropped'
job clean 'python scripts/train_hybrid_v4_clean.py --auto-resume && python scripts/train_hybrid_v4_clean.py --preview'
bash scripts/pull_m7_2.sh clean
job oof 'python scripts/m7_deep_oof.py --auto-resume && python scripts/m7_groups.py --workers 48'
bash scripts/pull_m7_2.sh clean --prune-folds
job verifier 'python scripts/train_verifier_v2.py --auto-resume'
bash scripts/pull_m7_2.sh checkpoints
job lock 'python scripts/eval_m7_2.py --validation-only'
# Inspect validation.json and weights.json before authorizing the frozen final.
sha=$(ssh a800 "cat $WORK_ROOT/runs/stage7_verifier_v2/weights.lock.sha256")
job eval "python scripts/eval_m7_2.py --final $sha"
bash scripts/pull_m7_2.sh all --prune-latest
(cd /mnt/e/t2s_artifacts/m7_2 && sha256sum -c SHA256SUMS)
```

Resume interrupted training with `--auto-resume`. Only the validation command may write the selection lock. The final command checks that digest, reuses sealed traces after interruptions and refuses a second completed evaluation. Pruning verifies the Deep bank and matching local inference exports before removing the named optimizer files. No dataset, latent cache or candidate bank is pulled.

</details>

<a name="m0-from-a-clean-checkout"></a>

<details><summary><strong>M0 · Setup, data preparation and evaluation protocol</strong></summary>

- **Source of truth**: Keep only lightweight source code locally (e.g. `E:\project\T2S-Text2Smiles`, accessed in WSL as `/mnt/e/project/T2S-Text2Smiles`). **Never** download large datasets or checkpoints onto `C:\` or WSL `~/` (WSL2 `ext4.vhdx` consumes `C:\`).
- **Colab workspace**: `/content/t2s_work` on the ephemeral SSD by default. `scripts/colab_env.sh` sets cache paths and only falls back to Drive when MyDrive exists and the SSD workspace does not. An explicit `WORK_ROOT` takes precedence. Runtime termination loses SSD data; tmux protects against SSH disconnects only.
- **T4 precision**: use FP16 autocast, loss scaling and gradient clipping at 1.0. Keep `HF_HOME` and `TORCH_HOME` under `$WORK_ROOT`. Only allowlisted backups belong under `E:\t2s_artifacts`.

Run zero-download CPU tests in Windows PowerShell **before syncing**. The example uses a project-local SELFIES install. Keep temporary test files inside the checkout.

```powershell
$env:PYTHONPATH="$pwd\.venv\m0;$pwd\src"
E:\anaconda3\python.exe -m pytest -q tests/test_smoke.py --basetemp="$pwd\.pytest_tmp"
E:\anaconda3\python.exe -m pytest -v --basetemp="$pwd\.pytest_tmp"
```

In WSL, use the SSH alias `colab` by default. On a **fresh runtime** sync and bootstrap first, since tmux may not be installed. These one-time operations and the M0 metadata transfer use the same lock as the dashboard.

```bash
cd /mnt/e/project/T2S-Text2Smiles
mountpoint -q /mnt/e && mkdir -p /mnt/e/t2s_artifacts
flock -w 30 /mnt/e/t2s_artifacts/.ssh.lock bash scripts/sync_to_colab.sh
flock -w 30 /mnt/e/t2s_artifacts/.ssh.lock ssh colab 'cd /content/T2S-Text2Smiles && bash scripts/colab_bootstrap.sh'
bash scripts/colab_job.sh m0 'python scripts/prepare_data.py'
# Wait for [tmux] exit=0, then back up metadata only to E:\t2s_artifacts\m0
flock -w 30 /mnt/e/t2s_artifacts/.ssh.lock bash scripts/pull_artifacts.sh m0
```

The wrapper calls `scripts/run_remote_tmux.sh` and appends to `$WORK_ROOT/logs/<job>.log`. For later runs, `./scripts/pull_artifacts.sh runs` includes only metrics, manifests and best checkpoints. Prefer the narrower `colab_job.sh pull` targets below.

The bootstrap uses the native Colab stack and installs only missing requirements. With
RDKit and SELFIES installed, `python scripts/prepare_data.py --smoke-test` runs a
synthetic overlap case without retaining files. No real data is needed for tests.

**ChEBI-20 contract**

Under `$WORK_ROOT/data/chebi20`, each JSONL row has `cid`, canonical `smiles`,
`inchikey`, `selfies` and `description`. Inputs are SHA256-checked at a fixed
MolT5 commit. Use **train_no_leak.jsonl** for training, novelty and fitting
the M0 vocabularies. The unpruned `train.jsonl` is for auditing. No held-out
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

**Evaluation on Colab**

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

</details>

<a name="m1-v2-canonical-selfies-reconstruction"></a>

<details><summary><strong>M1-v2 · Canonical SELFIES reconstruction</strong></summary>

See [the M1-v1 vs M1-v2 comparison](docs/M1_V2_RESULTS.md) for full validation,
length buckets, the latent scale miss and the measured T4 runtime.

After M0, run `python scripts/train_chem_vae.py --smoke-test` and the local
pytest suite. In WSL, wait for each tmux job to log `[tmux] exit=0` before
starting the next one:

```bash
bash scripts/colab_job.sh stage1_views 'pytest -v && python scripts/prepare_views.py'
# For comparison when the original v1 checkpoint and report are available:
bash scripts/colab_job.sh stage1_diag 'python scripts/diagnose_stage1.py'
bash scripts/colab_job.sh unlabeled_v2 'python scripts/prepare_unlabeled_smiles.py'
flock -w 30 /mnt/e/t2s_artifacts/.ssh.lock bash scripts/pull_artifacts.sh runs m1_v2 metadata
bash scripts/colab_job.sh stage1_vae_v2 'pytest -v && python scripts/train_chem_vae.py --auto-resume'
# Transfer metadata, v1 comparison, full metrics and best EMA to E:\t2s_artifacts\m1_v2:
flock -w 30 /mnt/e/t2s_artifacts/.ssh.lock bash scripts/pull_artifacts.sh runs m1_v2
```

The two `m1_v2` pulls also request `v1_diag.json`; use them only if you have the v1 comparison. The v2 training job itself does not require that diagnostic.

`--auto-resume` continues from the last complete epoch in
`$WORK_ROOT/checkpoints/stage1_vae_v2/latest.pt` (or use `--resume PATH` with
that training state). Preserve `best_a.pt` and `best.pt` alongside it: these
are **EMA inference** checkpoints, not optimizer state. Each phase ranks
checkpoints by greedy canonical exact match and then Morgan on a fixed 512
eligible validation rows. Re-running after Phase B repeats final evaluation.

Phase A uses 60k PubChemSTM + 50k ZINC (120k if only one source is available)
and twice the eligible ChEBI training set. The unlabeled supplement shares no
InChIKeys with the three ChEBI splits. Within source, prioritize lengths 60–254, sampling the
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

</details>

<a name="m2-scibert-alignment-and-frozen-feature-export"></a>

<details><summary><strong>M2 · SciBERT alignment and frozen feature export</strong></summary>

Start [one dashboard writer](#live-monitoring-dashboard) if it is not already running.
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
uses a seed-42 permutation and 51 full disjoint batches, excluding 10 validation rows
from that diagnostic only. Selection maximizes mean bidirectional R@10,
then text-to-molecule R@1. Results and five fixed-seed examples are in
`runs/stage2_align/metrics.json`. See the [M2 report](docs/M2_RESULTS.md) for the full validation comparison.

M3 must consume only the shards listed in the completed
`latent_cache/manifest.json`. Use `z_norm` for training and reranking;
restore `z_norm.float() * z_std + z_mean` before decoding. Mask out
`True` positions in `text_pad_mask`. Token states are cut/padded to 160
**after** the 224-token encoder pass so `e_text` matches retrieval.
Test shards are export-only until final M3 evaluation. No shards leave Colab.

</details>

<a name="m3-cached-priors-and-one-locked-evaluation"></a>

<details><summary><strong>M3 · Cached chemical priors and locked evaluation</strong></summary>

Use the original verified M2 workspace and vocabulary. On Windows with the
existing project-local SELFIES package, set `$env:PYTHONPATH="$pwd\.venv\m0;$pwd\src"`.
Run `python -m pytest -q tests/test_smoke.py --basetemp="$pwd\.pytest_tmp"`
and `python -m pytest -v --basetemp="$pwd\.pytest_tmp"`. No Hugging Face
downloads are needed for the synthetic CPU tests. Production evaluation
requires diffusers on Colab. The MLP fallback uses the same parameter names
as timm. Leave Colab's native PyTorch and transformers unchanged.

The `DirectMLPProjector` predicts one standardized latent from pooled text. The `ConditionalRectifiedFlow` prior uses straight-path flow matching with AdaLN, cross-attention and classifier-free guidance (CFG). Sample with 40 ODE steps, decode through frozen Stage 1, then optionally select the best of N using Stage 2. Neither encoder runs on the GPU during prior optimization.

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

</details>

<a name="m4-re-encoded-consensus-and-dual-memory-decoding"></a>

<details><summary><strong>M4 · Decoded consensus and dual-memory generation</strong></summary>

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

**M4-A** replays Heun (40 steps, CFG 3). Choose α on seeds 42000–42007,
then evaluate the same rule on prefixes of 1, 8 and 16 including eight
additional seeds. Only eight candidates are generated per test prompt
(73000–73007). If the old held-out trace is missing, regenerate the
three M3 columns together and verify their aggregate scores before
reuse. This is not proof of byte-identical lost predictions.

**M4-B** uses 32 MLP slots, up to 224 SciBERT tokens and canonical SELFIES
targets. Dropping the chemical slots at inference reduced greedy validation
matches from 78 to 63 of 512. The ranking tower and MLP stay frozen. The hybrid fine-tunes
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

The validation sweep selected **0.75 × cosine + 0.25 × MBR** for Flow. Increasing the bank from 8 to 16 raised the number of validation prompts containing an exact candidate from 51 to 65, yet both selectors found 20 matches. Morgan rose from 0.3910 to 0.3994 and FCD fell from 4.5730 to 4.2671. Beam=8 used **0.25 × logp / length^0.6 + 1 × cosine + 0.5 × MBR**.

In a separate [decoder sensitivity check](docs/RESULTS.md#the-continuous-latent-precision-cliff), increasing standardized Gaussian noise from RMS 0.20 to 0.66 reduced exact reconstruction from 233 to 101 of 256 validation molecules. MLP and Flow predictions had RMSE 0.678 and 0.834 respectively; their errors are structured, not equivalent to Gaussian perturbations.

</details>

<a name="m5-1-pubchemstm-alignment-structural-negatives-and-a-pooled-mlp"></a>

<details><summary><strong>M5-1 · PubChemSTM alignment, hard negatives and paired reranking</strong></summary>

Use the **intact M4 workspace**, including its hybrid report, checkpoint,
and verified M2 shards. Run both local pytest commands in M0 first.
Use one dashboard writer only. In WSL, wait for each job to exit 0 before
starting the next. Source sync, environment and logs follow M4.

**Preflight.** Run `python scripts/eval_m5.py --smoke-test` and `python -m pytest -q tests/test_eval_m5.py` locally. The historical comparison requires the exact M4 report hash pinned in `scripts/m5_beams.py`.

```bash
bash scripts/colab_job.sh m5_tests 'CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 pytest -v --basetemp="$WORK_ROOT/.pytest_tmp"'
bash scripts/colab_job.sh m5_prep 'python scripts/prepare_views.py && python scripts/prepare_pubchemstm.py'
bash scripts/colab_job.sh m5_banks 'python scripts/m5_beams.py --split val_len256 && python scripts/m5_beams.py --split test_len256'
bash scripts/colab_job.sh m5_negatives 'python scripts/train_align_v2.py --prepare-only'
bash scripts/colab_job.sh stage5_align_v2 'export OMP_NUM_THREADS=2; python scripts/train_align_v2.py --auto-resume && python scripts/cache_latents_v2.py && python scripts/train_mlp_baseline.py --v2 --auto-resume'
# If training, export and MLP validation already completed, start here (once only):
bash scripts/colab_job.sh stage5_eval_m5 'export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1; python scripts/eval_m5.py'
bash scripts/colab_job.sh pull m5_align
```

The [authors' HF release](https://huggingface.co/datasets/chao1224/MoleculeSTM)
contains structures but not the paired descriptions. Join the pinned CID
table to [PubChem Record Descriptions](https://github.com/chao1224/MoleculeSTM/tree/main/preprocessing/PubChemSTM)
by CID. This reconstructs a **current** corpus, not the original text
snapshot. Downloads resume by validated page (`--fetch-only` stops there).
The manifest fingerprints the ordered source pages, clean JSONL and FP16
means, and records drops, length bins and full-split overlaps. The ChEBI
exclusion includes overlength rows and the failed test SELFIES conversion.
It does not imply the frozen M1 never saw these unlabeled structures.

Training overlays [m5_align.yaml](configs/m5_align.yaml) without changing
sealed M1–M4 configs or statistics. The first five epochs combine PubChemSTM
with two copies of the ChEBI training split. The next 20 use ChEBI only,
restarting the optimizer from the best broad **weights**.
The two additional logits per prompt use a different-key nearest train
neighbor and an edited, round-trip-checked molecule. The latter must be
absent from all three ChEBI splits. The nearest-neighbor search covers the
26,015 M1-encodable training rows. Latest checkpoints include both phase
leaders and optimizer state. Resume requires the same inputs and the
saved phase winners; do not delete caches mid-run.

Checkpoint selection adds mean bidirectional validation R@1 to the mean of validation
Beam=8 exact and Morgan using the original M4 weights. Only then sweep the
three-signal weights on validation. The final report separates a direct
aligner swap from this retuned arm. The original decoder and MLP prior
never change. MLP v2 reads pooled FP16 text features and the same normalized
M2 targets from shards listed by `latent_cache_v2/manifest.json`. It defers
decoding until optimization finishes. Do not use these features for the M3
Flow checkpoint.

**Replay.** The evaluator reuses the exported text vectors and the chemistry
path of `train_align.features()`, including batch and autocast boundaries.
Recall values and row counts must match the archived exports exactly; only
cosine means allow reduction noise. If a later step fails, restart at that
step, not at the export of an already verified cache. Final evaluation refuses a second test.
The allowlisted pull verifies both checkpoint hashes and writes only
`best.pt`, `mlp_v2_best.pt`, and `metrics.json` under `E:\t2s_artifacts\m5_align`.

</details>

<details><summary><strong>M5-2 · Hybrid v2, paired Beam=10 and external PCDes transfer</strong></summary>

Use the original M5-1 workspace, including its four compact shards, the M4-B
test bank and the matching reports. The trainer checks the archived
[M5-1 report digest](docs/RESULTS.md#stage-3a--pooled-mlp-validation);
a different scientific run is not a replay of these weights. The
[overlay](configs/m5_hybrid.yaml) does not edit earlier configs.

Run the Windows smoke and full suites above before syncing. In WSL, check
the dashboard after each command. Keep **one** SSH poller. The preflight
should show the existing T4, a healthy SSD workspace and no other GPU job.

```bash
bash scripts/colab_job.sh m52_preflight 'df -h /content; uptime; nvidia-smi; ls -lh "$WORK_ROOT/latent_cache_v2"'
bash scripts/colab_job.sh m52_tests 'OMP_NUM_THREADS=2 pytest -v --basetemp="$WORK_ROOT/.pytest_tmp"'
bash scripts/colab_job.sh m52_pcdes_prepare 'python scripts/eval_pcdes_zeroshot.py --prepare-stage1 --workers 2'
bash scripts/colab_job.sh stage5_hybrid_v2 'export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1; python scripts/train_hybrid_v2.py --auto-resume && python scripts/eval_hybrid_v2.py && python scripts/eval_pcdes_zeroshot.py'
bash scripts/colab_job.sh pull m5_hybrid
```

Preparation stages the two [KV-PLM source files](https://github.com/thunlp/KV-PLM/tree/83f6292f559fef4a17e179c9611c8e84a9d31905/Ret)
on Colab. If the M1 unlabeled corpus is missing, it reconstructs the exclusion
set under `data/pcdes` and requires the original SHA-256 before use. No
PCDes scores enter training or weight selection.

Resume from the last complete epoch with `--auto-resume`. Keep both phase
leaders and `latest.pt` on Colab. Deep training starts with the broad EMA
but fresh optimizer, loss scaler, schedule and EMA. The evaluator locks
separate 8- and 10-candidate rules in `runs/stage5_hybrid_v2/weights.json`
before opening ChEBI test prompts. Both widths use one Beam=10 search.
PCDes reuses the M4-B Beam=8 and M5-2 Beam=10 validation rules. If only
PCDes needs resuming, run just `python scripts/eval_pcdes_zeroshot.py`
via `colab_job.sh`; both evaluations refuse to replace completed results.
The verified pull publishes only `hybrid_v2_best.pt`, `metrics.json` and
`pcdes_zeroshot.json` under `E:\t2s_artifacts\m5_hybrid`.

</details>

<a name="reproduce-m6"></a>

<details><summary><strong>M6 · Hybrid v3 on T4, matched verifiers and a locked evaluation on A800</strong></summary>

**Starting point.** Follow the [M6-1B T4 handoff](docs/M6_1_RUN.md#reproduction-verification-and-handoff)
for the completed `m5_v2` lineage. The earlier interrupted alignment experiment
is a separate run. Use the Broad-3 Fold D bank sealed **before** those rows
entered hybrid training, never a replacement produced by the final decoder.
The frozen M5-1 aligner had already seen D and the retention panel; these
are holdouts for hybrid updates, not for every upstream component.

On the A800, provision the following under `/root/autodl-tmp/t2s_work` **before** starting.
The repository contains source, not the datasets or checkpoints.

- `data/chebi20/` including the archived training views; `data/pubchemstm/`
  with the clean JSONL and manifest; `data/pcdes/` with the pinned sources
  and original selected-index manifest. [Source locks](scripts/m6_splits.py)
  cover the reference files used for exclusion.
- `data/stage1_unlabeled/` vocabulary and manifest, `latent_cache/latent_stats.pt`,
  both Stage-1 v2 checkpoints, and `best.pt` from `stage5_align_v2`,
  `stage3a_mlp_v2`, `stage5_hybrid_v2` and `stage6_hybrid_v3`. The Hybrid v3
  checkpoint SHA-256 starts with `96c9048f`.
- `runs/stage5_align_v2/metrics.json`, `runs/stage5_hybrid_v2/pcdes_zeroshot.json`,
  `runs/stage6_m6_1/metrics.json` (`88e8db1d…`) and
  `runs/stage6_hybrid_v3/fold_d_beams.pt` (`6db535c6…`).

**Offline gate.** In PowerShell, use the local environment from M0. Keep all temporary files on E:.

```powershell
cd E:\project\T2S-Text2Smiles
$env:PYTHONPATH="$pwd\.venv\m0;$pwd\src"
python -m pytest -q tests/test_smoke.py --basetemp="$pwd\.pytest_tmp"
python -m pytest -v --basetemp="$pwd\.pytest_tmp"
python scripts/m6_verifier_data.py --smoke-test
python scripts/train_verifier.py --smoke-test
python scripts/eval_m6_2.py --smoke-test
```

**Remote jobs.** WSL needs the `a800` SSH alias and rsync. The remote
environment uses `/root/miniconda3/bin/python`, tmux and the installed
PyTorch, Transformers, RDKit, SELFIES and FCD packages.
[`a800_env.sh`](scripts/a800_env.sh) sets `HF_ENDPOINT=https://hf-mirror.com`
and places caches under `WORK_ROOT`. Check free space on both mounts and
keep total workspace usage under 18 GB. Sync is one-way to
`/root/autodl-tmp/T2S-Text2Smiles`; unlike the Colab wrapper it is explicit.

Each `run` returns **before** completion. Execute one line at a time and
repeat `status NAME` until the last line is **0** before advancing.
The complete logs are in `$WORK_ROOT/logs/<name>.log`.

```bash
cd /mnt/e/project/T2S-Text2Smiles
ssh a800 'df -h / /root/autodl-tmp; du -sh /root/autodl-tmp/t2s_work; nvidia-smi'
bash scripts/a800_job.sh sync
bash scripts/a800_job.sh run sci 'bash scripts/a800_scibert.sh'
bash scripts/a800_job.sh status sci
bash scripts/a800_job.sh run groups 'ulimit -n 65536 && python scripts/m6_verifier_data.py --workers 40'
bash scripts/a800_job.sh status groups
bash scripts/a800_job.sh run train 'python scripts/train_verifier.py --arm smiles_only --auto-resume && python scripts/train_verifier.py --arm neuro_symbolic --auto-resume'
bash scripts/a800_job.sh status train
bash scripts/a800_job.sh run suite 'CUDA_VISIBLE_DEVICES= pytest -v --basetemp="$WORK_ROOT/tmp/pytest_m62"'
bash scripts/a800_job.sh status suite
# Fresh workspace only. Never replay a completed evaluation.
bash scripts/a800_job.sh run eval 'python scripts/eval_m6_2.py'
bash scripts/a800_job.sh status eval
bash scripts/a800_job.sh pull
```

**Training audit.** Group assembly replays the M6 partition and checks the
split hash (`6d2bcf74…`). The historic PubChem latent digest is provenance;
the verifier does not regenerate or read those latents. Inspect
`data/m6/verifier_groups.json` for counts, exclusions and overlap checks.
Of 3,072 Fold D positives, 48 exceeded the joint length limit. Replacing
them with 39 other ChEBI and nine other PubChemSTM prompts gave **3,024
Fold D + 5,159 ChEBI + 4,105 PubChemSTM** groups (98,304 pairs). No candidate
key overlapped the ChEBI validation/test, PCDes 583 or retention blocklists.
The two arms use the same groups and candidate permutations, fresh SciBERT
weights with embeddings and layers 0–3 frozen, and the same listwise
loss plus 0.20 × pairwise hinge loss. [Training](configs/m6_2.yaml) uses
8 groups × 8 candidates × 2 accumulation steps per update on A800,
BF16 with TF32 enabled and gradient clipping at 1.0. The T4 fallback
uses scaled FP16 and smaller microbatches.

On an intact workspace `--auto-resume` restores `latest.pt` at a whole
optimizer step. Each arm's `best.pt` is the fixed third epoch, not a
validation winner. Check that the initial model and order hashes agree.

**Lock once.** On `val_len256[:512]`, compare independent width-10 and
width-16 searches. The ranker uses
`0.25 × LM + cosine + b × consensus + d × verifier`,
with `b ∈ {0, .10, .25}` and `d ∈ {0, .025, .05, .10, .15}`.
The positive-weight arm must add at least five exact hits, improve
exact rate + Morgan and lose no more than .002 Morgan. The wider search
also needs to pass the latency gate. Check `runs/stage6_verifier/weights.json`
and `weights.lock.sha256`; do not tune on ChEBI test, probes or PCDes.

**Backup.** The pull verifies SHA-256 for exactly five files under
`E:\t2s_artifacts\m6_2`: `verifier_smiles_best.pt`, `verifier_neuro_best.pt`,
`weights.json`, `metrics.json` and `pcdes_zeroshot.json`. The inference
exports cannot resume training. Datasets, candidate banks and optimizer
states stay on the remote data volume.

</details>
