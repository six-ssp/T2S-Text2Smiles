# Architecture

[Overview](../README.md) · [Benchmarks](BENCHMARKS.md) · [Reproduction](REPRODUCIBILITY.md)

T2S separates three questions: can a molecule be reconstructed, can its description retrieve it, and can the description generate it without access to the reference? The first two stages learn representations. The third proposes structures. The fourth changes their order, never their chemical graphs.

| Component | Parameters | Interface |
|:--|--:|:--|
| PerceiverChemVAE-XL | 107,067,894 | SELFIES ↔ 64 × 32 continuous coordinates |
| BiomedBERT-large | 335,141,888 | WordPieces → 1,024-wide contextual states |
| Bidirectional aligner, including text | 341,446,657 | Text and molecular means → two unit vectors of width 512 |
| DualSpaceChemGenerator-Large, including text | 403,911,638 | Text + spelling mode → autoregressive SELFIES |
| Text-to-molecule bridge, included above | 13,194,272 | Sequence of projected text states → 64 × 32 standardized means |
| Cross-encoder, per arm | 335,390,721 | Prompt + candidate → one scalar |

Counts include frozen parameters but exclude external teachers. They are **not additive**. The generator count adds 68,769,750 non-text parameters to the encoder. Each verifier removes the 1,049,600-parameter pooler, adds 1,267 × 1,024 chemical embeddings and a 1,025-parameter output head. Counts refer to the 950-token molecular vocabulary and the pinned large backbone.

## 1 · Continuous molecular autoencoder

[Corpus and representation recipe](../configs/mainline/corpus_and_vae.yaml) · [Molecular model](../src/t2s/models/chem_vae.py)

The shared pool contains 595,000 natural-language pairs and 480,000 systematic-name pairs. The molecular pool retains one canonical graph per full InChIKey. A three-way exclusion check precedes vocabulary fitting; [the audit](BENCHMARKS.md#identity-audit) defines the protected panels and the narrower scope of supervised refinement.

The encoder reads SELFIES with learned positions. Sixty-four learned queries attend to the encoded tokens through two Perceiver blocks. Separate linear heads predict a mean and log variance for each of 32 coordinates per slot. The decoder attends to up-projected latent slots with learned slot positions. Training may change the input spelling, but reconstruction targets the canonical spelling.

| Quantity | Value |
|:--|:--|
| Molecular positions | 384 including start and end; padding ID 0 |
| Encoder / decoder / bottleneck blocks | 8 / 8 / 2 |
| Model / feed-forward width; heads | 640 / 2,560; 8 |
| Dropout; log-variance clamp; free bits | 0.05; [−12, 0]; 0 |
| Alternate input probability; paired fraction | 0.40; 0.25 |
| Sampling weight | ChEBI ×3, length >200 ×2, multiplicative |
| Training | 10 epochs, 1,108,435 weighted examples/epoch, 43,300 updates |
| Effective batch; AdamW decay; clipping | 256; 0.01; 1.0 |
| Peak → minimum learning rate; warmup | 4.5e−4 → 2.5e−5; 500 updates |
| Exponential moving average (EMA) | 0.999; assess epochs 2, 4, 6, 8, 10 |

The objective is token cross-entropy plus KL divergence and a paired-view cosine distance between flattened posterior means. The three terms normalize by nonpadding tokens, molecules and valid pairs respectively. KL and invariance coefficients are `1e−5 × r` and `0.05 × r`, where `r = clip((epoch − 2) / 4, 0, 1)`.

Select the EMA by validation Exact at 384 positions, then Morgan similarity. Epoch 10 won. Population moments use each canonical training graph once, not the weighted sample sequence. All 2,048 mean coordinates had variance above 0.01. Subsequent stages freeze this molecular encoder.

## 2 · Bidirectional text–molecule alignment

[Projection heads](../src/t2s/models/alignment.py) · [Alignment command](../pipelines/train_align.py)

The sole pretrained text model is [BiomedBERT-large](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-large-uncased-abstract/tree/f18ff5ec008285849e7c467b2618262b0def6238), trained on biomedical abstracts. No caption-to-structure teacher supplies weights, targets or rewards. Fine-tune all 24 layers. Sum the masked mean of token states and the pooler output. Project the resulting 1,024-vector and the standardized, flattened 2,048-vector of molecular means through separate residual heads (hidden width 1,024, dropout 0.15). Normalize both 512-dimensional outputs.

The symmetric multi-positive contrastive loss averages the two retrieval directions. Identical full keys are positives; ambiguous caption matches and same-connectivity nonpositives are masked. The learned inverse temperature starts at 1/0.07 and is capped at 100. During refinement, add admissible prompt-local rivals to the text-to-molecule denominator. Average this extended loss with the symmetric loss and add 0.25 times a margin-0.10 hinge on the cosine gap.

| Phase | Epochs | Batch | Text LR, peak → floor | Projection LR, peak → floor | Validation epochs |
|:--|--:|--:|:--|:--|:--|
| Broad | 6 | 512 | 3e−5 → 8e−6 | 4e−4 → 4e−5 | 1, 2, 4, 6 |
| ChEBI hard negatives | 20 | 512 | 1.5e−5 → 1e−6 | 2e−4 → 5e−6 | Even epochs |
| PCDes adaptation | 15 | 256 | 1.5e−5 → 1e−6 | 1.5e−4 → 5e−6 | 1, 3, 6, 9, 12, 15 |

All phases use 5% warmup, weight decay 0.02, norm clipping 1.0, view probability 0.50 and Gaussian latent noise σ = 0.05. A contrastive batch is not split into smaller independent losses. Text limits are 224 for the shared aligner and 384 for PCDes. Refinement replays 15% external rows. The broad winner mines rivals from 422,416 natural-description identities, covering 20,456 of 20,457 ChEBI anchors.

Select by mean validation Recall@1 across directions, without rounding. The shared winner is refinement epoch 20; PCDes adapts it and selects epoch 6. **The retrieval scorer stays frozen during generation.** The generator owns a separately trainable copy of the text encoder. The optional representation export stores pooled and projected text features in half precision; it does not replace live token states.

## 3 · Dual-space conditional generation

[Generator recipe](../configs/mainline/generator_chebi20.yaml) · [Bridge and decoder](../src/t2s/models/dual_space_generator.py)

The generator copies the molecular decoder, including all 384 positions. It projects the live text states to width 640. Two pre-normalized transformer decoder blocks (eight heads, feed-forward width 2,560, dropout 0.10) update 64 learned queries by self-attention and masked text cross-attention. A linear readout predicts 32 standardized coordinates per slot.

For each sample, decoder memory concatenates **one mode token, 64 chemical slots and all unpooled text states**. The chemical slots come from the predicted means after reversing standardization. During training a learned null memory replaces them with probability 0.10. Neither a reference molecule nor a reference embedding enters inference.

The loss is autoregressive cross-entropy plus 0.20 times a latent anchor loss. The anchor is smooth L1 (β = 0.5) on standardized means plus half the cosine distance between slot averages. It always uses the **canonical** frozen posterior, even when the sampled decoder target is enumerated. Ineligible anchors are masked, not truncated.

### Curriculum and selection

| Phase | Epochs | Text LR, peak → floor | Decoder and bridge LR, peak → floor | Export |
|:--|:--|:--|:--|:--|
| Shared broad | 1–4 | 2.5e−5 → 6e−6 | 2.5e−4 → 4e−5 | Epoch 4 |
| ChEBI-20 | 1–42 | 1.5e−5 → 1e−6 | 1.5e−4 → 5e−6 | Epoch 42 |
| PCDes | 1–45 | 1.5e−5 → 1e−6 | 1.5e−4 → 5e−6 | Fixed epoch 45 |

Both refinements start separately from the **broad EMA**. Effective batch 128, 5% warmup, cosine decay, AdamW weight decay 0.01, gradient clipping 1.0 and EMA 0.999. The PCDes fit uses two microbatches of 64 with gradient checkpointing. Seed 42 applies throughout the mainline.

| Training interval | ChEBI epochs | PCDes epochs | Enumerated target | Shuffle text | Label smoothing |
|:--|:--|:--|--:|--:|--:|
| Shared broad | 1–4 | Shared | 0.40 | 0 | 0.030 |
| Refinement | 1–30 | 1–33 | 0.60 | 0.25 | 0.030 |
| Reduced augmentation | 31–34 | 34–37 | 0.15 | 0 | 0.015 |
| Unsmoothed | 35–36 | 38–39 | 0.15 | 0 | 0 |
| Final | 37–42 | 40–45 | 0.05 | 0 | 0 |

Enumeration samples up to 12 verified noncanonical SMILES spellings per supervised row, then converts them to SELFIES. This is not a twelvefold increase in unique molecules. ChEBI has 309,244 alternatives across 26,155 rows; PCDes has 105,043 across 9,108. The first sentence stays fixed during permutation. Rotating natural-language replay adds 4,616 and 1,607 rows per full epoch respectively.

For broad and ChEBI checkpoints, rank eligible EMAs on the first 256 validation prompts by greedy strict hits, validity-weighted bit Morgan, then earlier epoch. Both retention panels must remain within +0.15 token NLL of broad epoch 1 (broad selection) or the selected broad EMA (refinement). ChEBI eligibility is restricted to epochs 10, 20, 30, 38 and 42. PCDes uses only the final EMA and the 512-row retention panel at 384 text positions: 0.335355 passed the 0.31231409 + 0.15 bound. The guard is not a guarantee of unchanged Exact.

## 4 · Out-of-fold verification

[Verifier recipe](../configs/mainline/verifier.yaml) · [Cross-encoder](../src/t2s/models/verifier.py) · [Symbolic fields](../src/t2s/utils/symbolic.py)

Split supervised training by the hash of the full InChIKey. For each held half, train a generator on the complement starting from the broad EMA. Only supervised refinement is out of fold. Decode canonical beam 16 with length exponent 0.6. Every training group contains the gold structure and seven admissible negatives. Mined groups use up to four beam negatives; typed molecular edits and training neighbors supply additional contrasts. Reject protected identities and edits matching known paired positives.

| Quantity | ChEBI-20 | PCDes |
|:--|--:|--:|
| Complement epochs; reduced/final augmentation begins | 20; 17 / 19 | 22; 18 / 20 |
| Mined lists per fold | 4,096 | 3,072 |
| Typed lists per fold | 4,096 | 3,072 |
| Lists / pairs per epoch | 16,384 / 131,072 | 12,288 / 98,304 |
| Text limit including boundaries | 224 | 384 |
| Optimizer steps per arm | 3,072 | 2,304 |

ChEBI uses distinct anchors across lists. PCDes uses each eligible anchor twice, once per list type. Both verifier arms start from the same fresh large encoder, with matched initialization and group order. WordPiece embeddings and the bottom four layers are frozen. Chemical tokens use a separate, trainable case-sensitive vocabulary; the first contextual state feeds a scalar head.

### Candidate-only features

The SMILES-only arm receives the prompt and canonical isomeric SMILES. The neuro-symbolic arm also receives the **V2** sequence computed by reparsing the candidate, without the reference, beam index, generator score or prompt-derived tags.

| Field family | Serialized information |
|:--|:--|
| Composition | Isotope-aware formula, heavy atoms, element counts including hydrogens |
| Topology | Longest non-ring aliphatic carbon chain, ring and aromatic ring counts, aromatic atoms |
| Charge and components | Total formal charge, fragment count |
| Stereochemistry | Tetrahedral count, R/S/unknown and E/Z/unknown counts, indexed sites and bonds |

Both arms apply the same joint 512-token budget. If a list cannot be scored jointly, its verifier contribution is zero for the entire prompt. No descriptor truncation or prompt deletion is used.

| Optimization | Setting |
|:--|:--|
| Listwise objective | Eight-way softmax cross-entropy + 0.20 × mean pairwise hinge, margin 0.50 |
| Batch | 8 groups × 2 accumulation steps = 16 groups (128 pairs) |
| Epochs; dropout | Fixed final epoch 3; 0.10 |
| Backbone LR; added weights LR | 2e−5 → 2e−6; 2e−4 → 2e−5 |
| Warmup; decay; clipping | 5%; 0.01; 1.0; gradient checkpointing enabled |

### Validation-selected ranking

The [shared alternative](UNIFIED_BACKBONE.md) preserves this grid as a control. Its prompt-conditioned variant uses a 32,932-parameter gate instead. Both share one frozen encoder across proposal, alignment and verification, reducing the text subsystem from 1,011,979,266 parameters to 357,687,298 or 357,720,230 respectively.

| Official panel | Independent neuro | U-Grid | U-Gate |
| :-- | --: | --: | --: |
| ChEBI-20 3300 | 1791 (54.27%) | 1770 (53.64%) | 1750 (53.03%) |
| PCDes 3000 | 934 (31.13%) | 956 (31.87%) | 972 (32.40%) |

Grid minus independent (95% paired cluster interval, percentage points): ChEBI-20 −0.636 [−1.424, +0.152], PCDes +0.733 [−0.033, +1.503]. Neither establishes non-inferiority. Gate minus grid: −0.606 [−1.030, −0.182] on ChEBI-20 and +0.533 [−0.067, +1.136] on PCDes. The learned policy did not consistently improve ranking.

For a candidate, compute `a × LM + cosine + b × consensus + d × verifier`. LM is sequence log probability divided by decoded length to the power 0.6. Cosine comes from frozen text and re-encoded molecule projections. Consensus averages radius-2 bit Morgan similarity over the other 15 draws. Verifier scores are standardized per prompt with a standard-deviation floor of 0.25 and clipped to ±3.

The grid uses `a ∈ {0.125, 0.25, 0.5, 1}`, `b ∈ {0, 0.10, 0.25}` and `d ∈ {0.05, 0.10, 0.15, 0.25, 0.35}` for verifier arms; alignment alone fixes `d = 0`. Select on 512 validation prompts by strict hits, bit Morgan, then grid order.

| Rule | ChEBI (a, b, d) | PCDes (a, b, d) |
|:--|:--|:--|
| Alignment | (0.5, 0, 0) | (0.125, 0, 0) |
| SMILES-only | (0.5, 0.25, 0.05) | (0.5, 0.1, 0.05) |
| RDKit | (0.5, 0.1, 0.1) | (0.125, 0, 0.15) |

The pure generator is selected separately. ChEBI considers greedy, canonical B10/B16, enumerated B16 and two-root B10; PCDes limits selection to canonical B10/B16 and two-root B10. The winners were canonical B16 and two-root B10 respectively. The latter sums raw spelling probabilities by canonical isomer under equal mode priors. It does not use the fusion score.
