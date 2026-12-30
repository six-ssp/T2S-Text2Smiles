# M7-1 · Validation results on A800

This is a validation comparison, not a locked test result. ChEBI RDKit test and PCDes were used only for deny membership. See [protocol, corpus audit and recovery](M7_1_RUN.md) for revisions and all training inputs.

**Fixed Beam-10: 135/512 (26.37%), versus 154/512 for M6-1B and 135/512 for M5-2.** The new VAE reconstructs 232 more validation molecules than M1-v2. Both retrieval directions improve. For generation, the strongest M7-1 exact result is instead **greedy with the prior dropped: 149/512 (29.10%)**. It still trails M6-1B fixed B10 by five hits.

Using learned null slots instead of the frozen MLP gains 24 exact matches and 0.0161 Morgan under greedy decoding. This is an inference ablation of one model, not a separately trained text-only model. All M7-1 beam searches retain the MLP. Width 16 covers nine more exact targets than width 10, but picks no more at fixed weights. At b=.25 it selects 136 of 269 possible hits, leaving 133 unselected. No reranking coefficient tested here recovers the greedy null-slot result.

**M7-2 decision:** compare independent no-prior vs prior-conditioned validation banks before committing to verifier mining. Retain M6-1B as a control. Do not infer transfer, significance, or a 35–42% test result from this validation grid.

## Training and selection

12 VAE epochs, 8+25 alignment epochs, 80 MLP epochs and 10+40 hybrid epochs. Wall times below come from the pipeline timestamps, including process startup, validation and checkpointing. Peak = PyTorch allocated memory, not reserved memory. MLP peak is for optimization alone; VAE decoding is deferred. No optimizer updates were skipped.

| Stage | Selected epoch | Steps | Epoch time (min) | Wall (min) | Peak GiB |
|:--|--:|--:|--:|--:|--:|
| VAE | 12 | 22416 | 45.34 | 47.82 | 33.80 |
| BiomedBERT v4 | Hard 22 | 6467 | 19.13 | 27.37 | 45.35 |
| MLP v4 | 80 | 4080 | 0.27 | 1.98 | 0.32 |
| Hybrid v4 | Broad 8 → Deep 40 | 33510 | 58.70 | 64.30 | 24.06 |

### Chemical reconstruction · 3,274 eligible validation molecules

| EMA | Hits | Exact | Morgan | MACCS | RDK | FCD ↓ | Validity | Active |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| M1-v2 · 32×24, 384×6 | 2902 | 88.64% | 0.9492 | 0.9843 | 0.9706 | — | 100.00% | 768 |
| M7 · 48×32, 512×8 | 3134 | 95.72% | 0.9841 | 0.9951 | 0.9894 | 0.0194 | 100.00% | 1536 |

Stage 1 validation uniqueness 99.79%, novelty vs training union 99.39%. Selection hits at epochs 3 / 6 / 9 / 12: 481 / 492 / 494 / 497 out of 512. The full validation set includes all six OOV rows.

For the historical M1-v2 Phase A run, summed training epochs took 47.31 min and peak allocated memory was 7.85 GiB. Both runs selected epoch 12; they used different hardware and data.

### Full-pool retrieval and direct prior

| Model | T→M @1 | @5 | @10 | M→T @1 | @5 | @10 |
|:--|--:|--:|--:|--:|--:|--:|
| M5-1 v2 · SciBERT B128 | 64.69% | 91.48% | 94.72% | 65.27% | 90.90% | 94.69% |
| M7 v4 · BiomedBERT B512 | 71.87% | 92.91% | 95.42% | 72.97% | 93.16% | 95.75% |

BiomedBERT training and validation: 21.44 min; chemical preparation: 78.3 s; export: 152.8 s. The broader wall interval includes loading and tokenization. M5-1 training epochs alone took 70.48 min, peak 10.29 GiB on T4.

3,274/3,274 bit-exact pooled replay; 237,735,400 pooled shard bytes on disk. Hard mining screened 26,015 anchors and admitted 38,369 variants (3,706 chain, 14,714 stereo, 9,734 position, 10,215 element), zero blocked keys. A nearest real and a rotating typed edit were used where available; 2,749 anchors had no admissible synthetic edit and used real-neighbor fallback. Ambiguous and uncued stereo negatives were masked.

MLP v4: validation MSE 0.4216 on 3,274, Morgan 0.3545 and 10/512 exact on 512. M5-1 v2: 0.4196 and 0.3106. Different per-coordinate latent bases limit the interpretation of the MSE difference.

## Generation · first 512 eligible validation prompts

Use the archived T4 runs for the paired history. Each cell is hits / 512; fixed weights are 0.25 LM + 1 cosine + 0.10 consensus. B8 is a rescored B10 prefix; B16 is independent. A dash means not measured. No historical models were re-run.

| Decode | M5-2 | M6-1B | M7-1 |
|:--|--:|--:|--:|
| Greedy + prior | 122 | 139 | 125 |
| Greedy, dropped | 117 | 125 | 149 |
| prefix8 · raw | 126 | 146 | 122 |
| prefix8 · weighted | 134 | 154 | 135 |
| prefix8 · oracle | 245 | 252 | 254 |
| prefix8 · scorable oracle | — | 252 | 254 |
| beam10 · raw | 126 | 146 | 122 |
| beam10 · weighted | 135 | 154 | 135 |
| beam10 · oracle | 246 | 257 | 260 |
| beam10 · scorable oracle | — | 257 | 260 |
| beam16 · raw | — | 146 | 122 |
| beam16 · weighted | — | 153 | 135 |
| beam16 · oracle | — | 266 | 269 |
| beam16 · scorable oracle | — | 266 | 269 |

### M7 sweep and compatibility

Exact and InChI are counts, each out of 512. Morgan = 2,048-bit radius 2; sparse = count Morgan on valid pairs. Oracle columns maximize each outcome separately over all prompts and are not a single deployable prediction. Scorable excludes candidates without a legal in-vocab, in-length re-encoding.

| Rule | Exact | InChI | Morgan | Sparse | MACCS | RDK | FCD ↓ | Valid | Unique | Novel¹ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Greedy + prior | 125 | 126 | 0.6448 | 0.6659 | 0.8481 | 0.7367 | 1.9936 | 1.0000 | 0.9941 | 0.6876 |
| Greedy, dropped | 149 | 150 | 0.6609 | 0.6812 | 0.8546 | 0.7508 | 1.8943 | 1.0000 | 0.9961 | 0.6961 |
| prefix8 raw | 122 | 123 | 0.6566 | 0.6781 | 0.8554 | 0.7459 | 1.8581 | 1.0000 | 0.9961 | 0.6667 |
| prefix8 b=0.0 | 132 | 134 | 0.6646 | 0.6893 | 0.8636 | 0.7587 | 1.8212 | 1.0000 | 0.9980 | 0.6810 |
| prefix8 b=0.1 | 135 | 136 | 0.6683 | 0.6931 | 0.8653 | 0.7591 | 1.8247 | 1.0000 | 0.9980 | 0.6849 |
| prefix8 b=0.25 | 136 | 137 | 0.6672 | 0.6915 | 0.8642 | 0.7577 | 1.8061 | 1.0000 | 1.0000 | 0.6875 |
| prefix8 oracle | 254 | 255 | 0.7629 | 0.7787 | 0.9160 | — | — | — | — | — |
| prefix8 scorable oracle | 254 | 255 | 0.7629 | 0.7786 | 0.9160 | — | — | — | — | — |
| beam10 raw | 122 | 123 | 0.6566 | 0.6781 | 0.8554 | 0.7459 | 1.8581 | 1.0000 | 0.9961 | 0.6667 |
| beam10 b=0.0 | 132 | 134 | 0.6650 | 0.6894 | 0.8638 | 0.7593 | 1.8240 | 1.0000 | 0.9980 | 0.6810 |
| beam10 b=0.1 | 135 | 136 | 0.6680 | 0.6923 | 0.8649 | 0.7589 | 1.8175 | 1.0000 | 0.9980 | 0.6849 |
| beam10 b=0.25 | 135 | 136 | 0.6685 | 0.6925 | 0.8645 | 0.7594 | 1.8117 | 1.0000 | 0.9980 | 0.6869 |
| beam10 oracle | 260 | 261 | 0.7725 | 0.7871 | 0.9204 | — | — | — | — | — |
| beam10 scorable oracle | 260 | 261 | 0.7725 | 0.7871 | 0.9204 | — | — | — | — | — |
| beam16 raw | 122 | 123 | 0.6564 | 0.6778 | 0.8549 | 0.7460 | 1.8733 | 1.0000 | 0.9961 | 0.6647 |
| beam16 b=0.0 | 134 | 136 | 0.6668 | 0.6908 | 0.8649 | 0.7586 | 1.7953 | 1.0000 | 0.9980 | 0.6791 |
| beam16 b=0.1 | 135 | 136 | 0.6663 | 0.6911 | 0.8651 | 0.7555 | 1.8026 | 1.0000 | 0.9980 | 0.6849 |
| beam16 b=0.25 | 136 | 137 | 0.6680 | 0.6924 | 0.8650 | 0.7560 | 1.8061 | 1.0000 | 0.9980 | 0.6869 |
| beam16 oracle | 269 | 270 | 0.7815 | 0.7951 | 0.9268 | — | — | — | — | — |
| beam16 scorable oracle | 269 | 270 | 0.7815 | 0.7951 | 0.9268 | — | — | — | — | — |

¹ Novelty among distinct valid molecules vs ChEBI training plus external pairs. The full JSON also records novelty vs ChEBI alone. No test setting is locked by this comparison.

For InChI and sparse compatibility the original M5-2 and M6-1B T4 tables lack those fields. The **separate archived A800 regeneration** of M6-1B used its historical FP16 inference, not M7 BF16; batch layout can change counts. The comparator below is always the legacy b=.10 control, never a verifier.

| Rule | M6 hits | M7 hits | M6 InChI | M7 InChI | M6 sparse | M7 sparse |
|:--|--:|--:|--:|--:|--:|--:|
| greedy | 139 | 125 | 140 | 126 | 0.6692 | 0.6659 |
| prior_dropped | 126 | 149 | 126 | 150 | 0.6520 | 0.6812 |
| prefix8 | 154 | 135 | 154 | 136 | 0.7136 | 0.6931 |
| beam10 | 154 | 135 | 154 | 136 | 0.7134 | 0.6923 |
| beam16 | 152 | 135 | 152 | 136 | 0.7137 | 0.6911 |

M7 evaluation took 116.0 s. Independent beam decodes took 25.7 s (B10) and 37.1 s (B16). Eligible candidates: 4,093/4,096 in Prefix-8, 5,111/5,120 in B10 and 8,162/8,192 in B16. Every exact hit was scorable. All three grids maximize exact rate plus bit Morgan at b=.25.

## Hybrid trajectory

Each broad epoch: 280,000 external + 26,015 ChEBI. Each deep epoch: 26,015 + 4,591 distinct rotating external rows. Deep starts at the validation-selected broad epoch 8 with reset optimizer, schedule and EMA. The drop in training loss at Deep 35 coincides with removal of smoothing; compare unsmoothed NLL, not that discontinuity. Dashes are intentionally unevaluated epochs.

| Phase | Loss | Smooth | Hits | NLL | Morgan | MACCS | Valid | Len ratio | R hits | R NLL | R Morgan |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| broad 1 | 1.0315 | 0.03 | — | — | — | — | — | — | — | — | — |
| broad 2 | 0.8554 | 0.03 | 11 | 0.3578 | 0.4676 | 0.7547 | 1.0000 | 1.0042 | — | — | — |
| broad 3 | 0.7813 | 0.03 | — | — | — | — | — | — | — | — | — |
| broad 4 | 0.7285 | 0.03 | — | — | — | — | — | — | — | — | — |
| broad 5 | 0.6877 | 0.03 | 21 | 0.3126 | 0.5237 | 0.7912 | 1.0000 | 0.9884 | 13 | 0.3228 | 0.3649 |
| broad 6 | 0.6519 | 0.03 | — | — | — | — | — | — | — | — | — |
| broad 7 | 0.6226 | 0.03 | — | — | — | — | — | — | — | — | — |
| broad 8 | 0.5988 | 0.03 | 28 | 0.3049 | 0.5620 | 0.8136 | 1.0000 | 0.9934 | — | — | — |
| broad 9 | 0.5806 | 0.03 | — | — | — | — | — | — | — | — | — |
| broad 10 | 0.5684 | 0.03 | 26 | 0.3089 | 0.5645 | 0.8099 | 1.0000 | 0.9837 | 25 | 0.2821 | 0.4252 |
| deep 1 | 0.4743 | 0.03 | 27 | 0.3059 | 0.5565 | 0.8072 | 1.0000 | 0.9942 | — | — | — |
| deep 2 | 0.4823 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 3 | 0.4851 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 4 | 0.4730 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 5 | 0.4647 | 0.03 | 29 | 0.3053 | 0.5517 | 0.8032 | 1.0000 | 0.9895 | — | — | — |
| deep 6 | 0.4618 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 7 | 0.4538 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 8 | 0.4502 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 9 | 0.4453 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 10 | 0.4426 | 0.03 | 34 | 0.3162 | 0.5834 | 0.8175 | 1.0000 | 1.0004 | 18 | 0.3061 | 0.3962 |
| deep 11 | 0.4399 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 12 | 0.4360 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 13 | 0.4340 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 14 | 0.4305 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 15 | 0.4288 | 0.03 | 37 | 0.3305 | 0.5814 | 0.8174 | 1.0000 | 1.0010 | — | — | — |
| deep 16 | 0.4266 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 17 | 0.4243 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 18 | 0.4235 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 19 | 0.4216 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 20 | 0.4177 | 0.03 | 46 | 0.3387 | 0.6054 | 0.8275 | 1.0000 | 1.0016 | 17 | 0.3107 | 0.3830 |
| deep 21 | 0.4161 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 22 | 0.4141 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 23 | 0.4121 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 24 | 0.4103 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 25 | 0.4092 | 0.03 | 47 | 0.3454 | 0.6174 | 0.8251 | 1.0000 | 0.9945 | — | — | — |
| deep 26 | 0.4089 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 27 | 0.4069 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 28 | 0.4059 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 29 | 0.4057 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 30 | 0.4033 | 0.03 | 49 | 0.3537 | 0.6199 | 0.8317 | 1.0000 | 0.9909 | 20 | 0.3068 | 0.3888 |
| deep 31 | 0.4039 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 32 | 0.4019 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 33 | 0.4018 | 0.03 | — | — | — | — | — | — | — | — | — |
| deep 34 | 0.4003 | 0.03 | 52 | 0.3573 | 0.6141 | 0.8250 | 1.0000 | 0.9839 | 19 | 0.3052 | 0.3860 |
| deep 35 | 0.0721 | 0.0 | — | — | — | — | — | — | — | — | — |
| deep 36 | 0.0680 | 0.0 | — | — | — | — | — | — | — | — | — |
| deep 37 | 0.0663 | 0.0 | 55 | 0.3503 | 0.6286 | 0.8333 | 1.0000 | 0.9878 | — | — | — |
| deep 38 | 0.0658 | 0.0 | — | — | — | — | — | — | — | — | — |
| deep 39 | 0.0658 | 0.0 | — | — | — | — | — | — | — | — | — |
| deep 40 | 0.0646 | 0.0 | 56 | 0.3598 | 0.6304 | 0.8371 | 1.0000 | 0.9939 | 18 | 0.2810 | 0.3796 |

Both panels use 256 rows. Selected Deep 40 retained 18/256 (NLL 0.2810, Morgan 0.3796), versus M6-1B 20/256 (0.3936, 0.3370). Lower average token loss does not imply more fully correct structures. The M6 frozen v2 aligner had earlier exposure to R, while M7 excludes R throughout. This is not a controlled forgetting experiment.

## Reproducibility

Training implementation f49f311; dashboard and hardened seal 8ffa10f. Windows and A800: 199 tests passed on each. The compact archive is at `E:\t2s_artifacts\m7_1` with SHA256SUMS. The A800 retains the raw inputs, training union, two phase winners, final selected weights, statistics, FP16 caches and both reference-free validation banks.

Combined metrics SHA-256: `dbf107ff271cd390aba25359678d27da7868051e7cb0b9e982d64e6f2c0595b2`. All four rolling optimizer checkpoints were pruned only after the matching verified local backups.

Validation bank SHA-256:

- beam10: `b8b1825e2686f3abd230c89a6188a2d46baa0fb056f242d8438efb8de2316828`
- beam16: `b54c0f309b85e1b1b6b0777b74c60c9a0fdc5467aba8e501096191abf52f66b3`

The broad checkpoint includes every ChEBI training pair. A later two-fold deep fine-tune from that checkpoint would be held out from **deep updates only**, not strict end-to-end out-of-fold evaluation. This limitation must travel with any M7-2 verifier training bank.
