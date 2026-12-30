# M6-1 · T4 run record — 2026-12-30

## M6-1B · Locked M5-1 priors on the replacement T4

**Complete — validation only.** D30 won the cooldown tiebreak. On 512 validation prompts, Beam-10 recovered 154 exact graphs with the three-signal rule, up from 135 in M5-2. Beam-16 had the highest oracle (266) but recovered 153. Both validation banks are available for verifier work. The [interrupted v3/Flow comparison](#alignment-and-matched-priors) below is a separate experiment.

### What was held out

This was a new Hybrid v3 fit, not a continuation of the interrupted experiment below. No v3 alignment, MLP or Flow training ran on this VM. The decoder starts from M1 Phase A. Embeddings and all 12 SciBERT blocks start from **`stage5_align_v2/best.pt`** and are trainable; the unused pooler is frozen. The separate locked text features feed **`stage3a_mlp_v2/best.pt`** (frozen, 32 × 24 predicted slots). No gold posterior enters the hybrid. Reranking uses the frozen v2 chemical projection.

| Rows | Hybrid B1–3 | Hybrid B4–8 | Hybrid D1–30 |
|---|---:|---:|---:|
| ChEBI (eligible train_no_leak) | 23,967 | 26,015 | 26,015 |
| PubChemSTM | 118,720 | 119,744 | 4,591 rotating |
| Fold D (included in the counts above when admitted) | 0 | 3,072 | 2,048 ChEBI + eligible PubChem replay |
| Retention R | 0 | 0 | 0 |

**D and R are holdouts for hybrid updates, not the entire pipeline.** Neither the decoder nor its trainable text copy received D before the B3 bank was sealed, or R at any epoch. Upstream, the locked aligner used the full paired training pool including D and R. MLP v2 fit all 26,015 eligible ChEBI training examples including ChEBI D, using this aligner; it did not fit directly on PubChem. This matters when interpreting both diagnostics.

The pinned paired sources had **zero full InChIKey overlap** with the validation, ChEBI test and PCDes 583 deny union (therefore also its 570 subset). The early pool had no key or normalized-caption overlap with D/R. This does not certify historical M5 synthetic negatives against PCDes or imply scaffold disjointness. The historical unpaired M1 overlap of 13 is unchanged. M6 negatives were verified, not fitted. **No ChEBI test or PCDes inference or scoring** in M6-1B.

### Pooled export and precision check

Only FP16 `e_text[256]` was written: 26,015 train, 3,274 validation and 120,000 PubChem rows, **76,440,974 bytes** total in three shards, 224.63 s. Each shard passed byte replay from disk; all 3,274 validation rows also matched repeat online inference byte for byte. No test shard or token-sequence cache.

| Full validation retrieval | Text → molecule R@1/5/10 (%) | Molecule → text R@1/5/10 (%) |
|---|---|---|
| Archived M5-1, reproduced with its original generator | 64.69 / 91.48 / 94.72 | 65.27 / 90.90 / 94.69 |
| **Uniform per-batch FP16 used by M6-1B** | 64.60 / 91.48 / 94.72 | 65.30 / 90.90 / 94.69 |

The [M5 precision issue](RESULTS.md) matters: the old generator crossed an autocast boundary at yield. Its validation-only replay matched all six archived recalls exactly. The new cache changed R@1 by −3 and +1 hits respectively; R@5/10 were unchanged. Byte equality refers to the **new** path, not to unarchived M5 tensors. The original MLP v2 MSE 0.419554 was measured on 3,274 rows, not the 512 used in the interrupted v3 prior comparison.

### Training protocol

[Schedule](../configs/m6_1.yaml): batch 64 × 2, FP16 AMP, gradient norm cap 1, EMA .999, chemical dropout .15. Broad uses one 9,040-update schedule (text 3.5e−5 → 1e−5; decoder 3e−4 → 5e−5). Only B4/6/8 can win. Deep loads the winning Broad EMA and resets optimizer, scaler, scheduler and EMA once (7,200 updates; text 2.5e−5 → 1e−6; decoder 2e−4 → 5e−6). Each schedule uses 5% warmup then cosine decay. D26–30 switch label smoothing from .03 to zero without restarting the schedule. Compare clean NLL, **not** training loss, across that boundary. The schedule is a combined intervention, not a causal replay or cooldown ablation.

### Fold D · Sealed before Broad 4

The B3 EMA generated **3,072 × 10** candidates without reference-based pruning. Every prompt had a valid graph; 2,847 had at least eight distinct valid graphs. **30,704 valid, 30,386 scorable**, 24,238 distinct graphs overall, 9.368 distinct valid graphs per prompt. Natural hits: **758/3,072 (24.67%)**. This is not validation Oracle@10. Decode took 326.00 s, no OOM retries. The 18,695,317-byte bank was SHA-verified on E: immediately after sealing, while Broad continued.

### Completed trajectory · first 256 eligible validation rows

**B8 → D30**. The cooldown won selection: D28 and D30 tied at **69/256 (26.95%)**, one hit above D25. D30 won the Morgan tiebreak (.63335 vs .63227). D10 had the lowest clean NLL (.30858); the exact-match winner did not minimize NLL. Compared with the earlier run, B8 and D1 were lower by one and two exact hits, respectively. The interrupted run cannot supply a matched D30 comparison.

All 16,240 updates completed with **zero AMP skips**, no activation-checkpoint fallback and 10,876.58 MiB peak allocated (14,306 MiB reserved). Hybrid elapsed **9,606.33 s** (2 h 40 min 6 s), including sealing and checkpoint I/O; summed epoch times 8,857.01 s. Each Deep epoch added 4,591 unique rows from a seeded cyclic permutation of 119,744 eligible PubChem rows (15.0003% of examples; 137,730 exposures in total). Token shares and replay index hashes are in the JSON.

All scheduled validation and retention checks had 100% validity. Dashes mark unscheduled checks. Length is the ratio of generated to reference SELFIES token totals, excluding BOS/EOS and padding.

| Epoch | Step | Train loss | Clean NLL | Exact / 256 | Morgan | MACCS | Length | Epoch s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 1115 | 1.00633 | 0.44138 | 4 | 0.3779 | 0.7050 | 0.971 | 546.9 |
| B2 | 2230 | 0.86379 | — | — | — | — | — | 552.1 |
| B3 | 3345 | 0.79978 | 0.38019 | 18 | 0.4576 | 0.7600 | 0.983 | 548.1 |
| B4 | 4484 | 0.75093 | 0.36322 | 24 | 0.4701 | 0.7622 | 0.971 | 562.3 |
| B5 | 5623 | 0.71115 | — | — | — | — | — | 566.0 |
| B6 | 6762 | 0.67927 | 0.34226 | 25 | 0.5059 | 0.7844 | 0.979 | 567.3 |
| B7 | 7901 | 0.65576 | — | — | — | — | — | 564.1 |
| B8 | 9040 | 0.63981 | 0.33559 | 35 | 0.5197 | 0.7849 | 0.985 | 574.8 |
| D1 | 9280 | 0.53783 | 0.33506 | 35 | 0.5224 | 0.7882 | 0.981 | 145.9 |
| D2 | 9520 | 0.54689 | — | — | — | — | — | 145.9 |
| D3 | 9760 | 0.53825 | — | — | — | — | — | 145.4 |
| D4 | 10000 | 0.52561 | — | — | — | — | — | 145.6 |
| D5 | 10240 | 0.51545 | 0.31943 | 43 | 0.5535 | 0.7961 | 0.983 | 145.4 |
| D6 | 10480 | 0.50452 | — | — | — | — | — | 145.7 |
| D7 | 10720 | 0.49761 | — | — | — | — | — | 145.1 |
| D8 | 10960 | 0.48901 | — | — | — | — | — | 146.1 |
| D9 | 11200 | 0.48073 | — | — | — | — | — | 145.7 |
| D10 | 11440 | 0.47376 | 0.30858 | 53 | 0.5883 | 0.8275 | 0.979 | 145.7 |
| D11 | 11680 | 0.46989 | — | — | — | — | — | 146.1 |
| D12 | 11920 | 0.46426 | — | — | — | — | — | 145.6 |
| D13 | 12160 | 0.45864 | — | — | — | — | — | 145.8 |
| D14 | 12400 | 0.45241 | — | — | — | — | — | 146.2 |
| D15 | 12640 | 0.44855 | 0.31259 | 57 | 0.6037 | 0.8320 | 0.992 | 145.7 |
| D16 | 12880 | 0.44436 | — | — | — | — | — | 146.1 |
| D17 | 13120 | 0.44037 | — | — | — | — | — | 145.6 |
| D18 | 13360 | 0.43673 | — | — | — | — | — | 146.1 |
| D19 | 13600 | 0.43496 | — | — | — | — | — | 145.8 |
| D20 | 13840 | 0.42879 | 0.32241 | 62 | 0.6160 | 0.8346 | 0.987 | 146.1 |
| D21 | 14080 | 0.42731 | — | — | — | — | — | 146.3 |
| D22 | 14320 | 0.42590 | — | — | — | — | — | 146.1 |
| D23 | 14560 | 0.42125 | — | — | — | — | — | 146.0 |
| D24 | 14800 | 0.42225 | — | — | — | — | — | 145.8 |
| D25 | 15040 | 0.42179 | 0.32965 | 68 | 0.6278 | 0.8373 | 0.983 | 145.9 |
| D26 | 15280 | 0.11054 | — | — | — | — | — | 146.1 |
| D27 | 15520 | 0.10342 | — | — | — | — | — | 146.1 |
| D28 | 15760 | 0.10036 | 0.32303 | 69 | 0.6323 | 0.8379 | 0.981 | 145.5 |
| D29 | 16000 | 0.09867 | — | — | — | — | — | 146.2 |
| D30 | 16240 | 0.09835 | 0.32740 | 69 | 0.6334 | 0.8363 | 0.982 | 145.9 |

### Retention R · 256 PubChem prompts

| EMA | Exact / 256 | Morgan | MACCS | Clean NLL |
|---|---:|---:|---:|---:|
| B3 | 4 | 0.2725 | 0.6417 | 0.48326 |
| B8 | 16 | 0.3448 | 0.7156 | 0.39526 |
| D10 | 16 | 0.3330 | 0.6996 | 0.40996 |
| D20 | 19 | 0.3376 | 0.7076 | 0.41399 |
| D25 | 21 | 0.3440 | 0.7063 | 0.41281 |
| D30 (selected) | 20 | 0.3370 | 0.7013 | 0.39359 |

R was never a selection input. The selected D30 had four more hits than B8 but lower Morgan and MACCS; D25 had the most exact hits on R.

### Validation only · first 512 eligible rows

**Beam-10 improved both availability and selection.** Against the archived M5-2 run on the same 512 prompts, raw went from 126 to 146 hits, the fixed three-signal rule from **135 to 154** (+19, +3.71 percentage points) and Oracle@10 from **246 to 257** (+11, +2.15 points). Weighted Morgan rose from .6722 to .6883, but FCD rose from 1.6499 to 1.7389 (worse). With the same selected EMA, dropping the 32 predicted slots cost 14 greedy hits.

| Method | Exact / 512 | Morgan | MACCS | RDK | FCD ↓ | Valid | Unique | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy + prior | 139 (27.15%) | 0.6451 | 0.8472 | 0.7320 | 1.9741 | 100.00% | 99.22% | 77.56% |
| Greedy, prior dropped | 125 (24.41%) | 0.6286 | 0.8397 | 0.7230 | 2.0397 | 100.00% | 99.22% | 78.35% |
| Prefix-8 raw | 146 (28.52%) | 0.6706 | 0.8633 | 0.7568 | 1.7959 | 100.00% | 99.02% | 73.18% |
| Prefix-8 weighted | 154 (30.08%) | 0.6895 | 0.8747 | 0.7726 | 1.7264 | 100.00% | 99.61% | 72.55% |
| Beam-10 raw | 146 (28.52%) | 0.6706 | 0.8633 | 0.7568 | 1.7959 | 100.00% | 99.02% | 73.18% |
| Beam-10 weighted | 154 (30.08%) | 0.6883 | 0.8747 | 0.7726 | 1.7389 | 100.00% | 99.61% | 72.75% |
| Beam-16 raw | 146 (28.52%) | 0.6705 | 0.8626 | 0.7559 | 1.8044 | 100.00% | 99.02% | 72.78% |
| Beam-16 weighted | 153 (29.88%) | 0.6890 | 0.8764 | 0.7737 | 1.7170 | 100.00% | 99.61% | 72.55% |

Weighted = .25 × length-normalized LM + frozen v2 cosine + b × Morgan consensus. The M5 value **b = .10** won each validation sweep by exact fraction + Morgan (tie: exact). Thus the best three-signal control and the fixed weights coincide. Invalid outputs contribute zero to fingerprint scores. Novelty uses ChEBI train_no_leak only. The grid was checked here, not on a second independent split.

| Search | b = 0: hits / Morgan | b = .10 | b = .25 | Rescued / lost vs raw at .10 |
|---|---:|---:|---:|---:|
| Prefix-8 | 153 / 0.6859 | 154 / 0.6895 | 150 / 0.6860 | 13 / 5 |
| Beam-10 | 153 / 0.6865 | 154 / 0.6883 | 148 / 0.6858 | 13 / 5 |
| Beam-16 | 153 / 0.6876 | 153 / 0.6890 | 150 / 0.6904 | 13 / 6 |

| Bank | Oracle exact / 512 | Morgan | MACCS | Scorable exact / 512 | Morgan | MACCS |
|---|---:|---:|---:|---:|---:|---:|
| Prefix-8 | 252 (49.22%) | 0.7731 | 0.9244 | 252 (49.22%) | 0.7726 | 0.9226 |
| Beam-10 | 257 (50.20%) | 0.7779 | 0.9274 | 257 (50.20%) | 0.7774 | 0.9256 |
| Beam-16 | 266 (51.95%) | 0.7924 | 0.9342 | 266 (51.95%) | 0.7919 | 0.9325 |

Oracle columns are separate reference-aware maxima, not scores of a deployable selector. Scorable means a valid graph can also be re-encoded without unknown tokens or truncation. Beam-16 added **nine net oracle hits** over Beam-10, but the fixed rule recovered one fewer. There were 113 prompts with an available exact graph missed by Beam-16's weighted selection (103 for Beam-10). The wider search was not a nested extension of Beam-10.

| Bank | Valid / total | Scorable | Distinct valid graphs / prompt | Decode s |
|---|---:|---:|---:|---:|
| Prefix-8 | 4095 / 4096 | 4051 | 7.627 | 41.17 (shared) |
| Beam-10 | 5119 / 5120 | 5064 | 9.463 | 41.17 |
| Beam-16 | 8189 / 8192 | 8090 | 14.887 | 54.42 |

Both independent searches used incremental KV caching and α = .6, with zero OOM retries. Prefix-8 reused the top eight sorted Beam-10 candidates and recomputed consensus over those eight only. Greedy decode took 5.80 s with and 6.21 s without the prior. Decode times include canonicalization and eligibility checks, not subsequent reranking and scoring. Evaluation elapsed 270.17 s. Full per-weight metrics and rank histograms: `metrics.json → val_512.banks`.

### Reproduction, verification and handoff

On the **prepared** replacement VM, from WSL after the local smoke gate:

```bash
bash scripts/colab_job.sh restore m6_1b
bash scripts/colab_job.sh m6_1b 'bash scripts/m6_1_run.sh m5_v2'
# From the live_colab.json milestones, in order:
bash scripts/colab_job.sh pull m6_fold  # after fold_d_seal
bash scripts/colab_job.sh pull m6_1b    # after evaluation
```

The same launch auto-resumes on an intact SSD. A compact backup is **not** a training-resume checkpoint. Windows: 26 smoke tests, 120/120 full (87.94 s). T4 VM: 120/120 (108.15 s, CPU tests), `m6_1b` exit 0. Export started 06:37:50 UTC and evaluation finished by 09:26:49 UTC, **2 h 48 min 59 s** including process setup, before the final tests.

Verified **`E:\t2s_artifacts\m6_1\`** against remote SHA-256. The first EMA transfer disconnected; rsync resumed the partial transfer and all three hashes matched before publication. The local check reopened the EMA and Fold-D tensors, checked finiteness of floating model tensors, verified bank identity and counts, and checked the 38-row replay, smoothing and selection record against the schedule.

| Local backup | SHA-256 |
|---|---|
| `hybrid_v3_best.pt` | `96c9048f03e776a2f6be6cb844ad440bef884ae2228fe92bb1ee7c54356becc0` |
| `fold_d_beams.pt` | `6db535c6e08b35036c8905ef990af5e0d2d1a6c351de944aaaca5086fe87c73f` |
| `metrics.json` | `88e8db1daf8cdcc6d1c2d9d1b407090f3601505c67c4262904eb0fdfff8f52d0` |

On Colab the selected EMA is `checkpoints/stage6_hybrid_v3/best.pt` and the training bank is `runs/stage6_hybrid_v3/fold_d_beams.pt`. Both validation banks remain on the SSD, not in the local backup. Paths below are relative to `/content/t2s_work`.

| Source / retained file | SHA-256 |
|---|---|
| `checkpoints/stage5_align_v2/best.pt` | `d0ff70e9f7ec740453ad27cfbbde3481b028fcee5a0ef7bd09a3d45adcd7fe32` |
| `checkpoints/stage3a_mlp_v2/best.pt` | `06c9d3f851766e25979131daf17634440992842e3ac58c73e533502e7495c66d` |
| `runs/stage5_align_v2/metrics.json` | `f164aa9b4293f0d1fa8d63c92d347cb81de377f5f4d79d9beeb8ede9ab20277e` |
| `latent_cache/m6_pooled_v2/manifest.json` | `d48c51412a571cc346c432a693e05612c2f93cebcf9b3465ca9e1cbd8ae45c5c` |
| `data/m6/splits.json` | `6d2bcf74069cac98a45261e3a2965a3b75a4e6943bc100a3354b2fa667280fdc` |
| `data/m6/m6_negatives.json` | `b8db9bb9e18781503330c568fc10c878315b062e6562b28ee43e610d08dfebcd` |
| `checkpoints/stage6_hybrid_v3/broad_ep3_ema.pt` | `5e62e02de9b9c1949c1359071cf20f499eb210b181f8cdac7319279b025a0852` |
| `runs/stage6_m6_1/val_512_beams.pt` | `23010c5183cfeeb609465ba1f8d8ba76b44446a5a19a70c3bbcbe76765f21b29` |
| `runs/stage6_m6_1/val_512_beams16.pt` | `ab0e41d0ad925fa3758aa68e60855a3fd528b3147b4d7d43be27e23fbc61c4a3` |

At 09:33:42 UTC the handoff check rehashed the two priors, both validation banks, Fold D, selected EMA, metrics and both M6 manifests in place. Tesla T4: 0/15,360 MiB in use; `/content`: 246.89 GB (229.93 GiB) free. Uptime 3 h 21 min 16 s implies about 8 h 39 min remaining **if** the session lasts 12 h; no guaranteed expiry time was available. Both test temporary directories were cleaned. M6-2 was not launched.

## Earlier M6-1 · Interrupted v3/Flow ablation on the first T4

**Interrupted; not a release or authorization for M6-2.** The last confirmed update was Deep 2/30, global step 9,520, at 14:03:41 UTC+8. The dashboard lost SSH after that update. Colab subsequently reported no active assignment; the last logged checkpoint listing is not proof of a surviving SSD. There was no observed pipeline exit, final hybrid selection, or verified five-file backup.

The experiment used [the M6-1 overlay](../configs/m6_1.yaml) on the previous [M5-2 tree](https://github.com/six-ssp/T2S-Text2Smiles/tree/32460319f989198d8c724f69cfdb5ea02529eb72) plus the M6-1 changes. Measurements below come from the dashboard's live log excerpts and epoch rows, **not** a completed `runs/stage6_m6_1/metrics.json`. All comparisons are single-run observations.

## Preparation and seal

`m61_prepare` exited 0. The uploaded Phase A and B reports and checkpoint digests selected the pinned Phase A EMA. The 120,000 PubChemSTM rows were encoded from the existing archive without a crawl. Only source digests, molecule identities and IDs were used for the held-out deny audit; no ChEBI test or PCDes prompts were scored.

| Source | Before | Eligible | Early paired pool | Fold D | Retention R |
|---|---:|---:|---:|---:|---:|
| ChEBI train_no_leak | 26,252 | 26,015 | 23,967 | 2,048 | 0 |
| PubChemSTM | 120,000 | 120,000 | 118,720 | 1,024 | 256 |
| Total | 146,252 | 146,015 | 142,687 | 3,072 | 256 |

- Validation: 3,301 rows before filtering; 3,274 eligible. The deny union had 7,167 distinct full InChIKeys. Training vs deny: 0; ChEBI vs PubChem training: 0 keys and 0 CIDs. Early paired pool vs D/R: 0 keys and 0 normalized captions. No claim of scaffold disjointness: 3,236 connectivity prefixes were shared with the deny union. The recorded historical unpaired M1/PCDes overlap was 13.
- Accepted negatives: chain 3,411, stereo 13,966, position 8,970, element 9,224. Total 35,571 FP16 latents (32 × 24), 35,145 distinct mutant keys; zero blocklist overlap. Anchors with 0/1/2 variants: 2,392 / 7,579 / 13,996.

## Alignment and matched priors

Full 3,274-way validation retrieval, percentages. Epoch seconds are summed from the histories in both runs, not full process wall times. M5-1 source: archived `m5_align/metrics.json` and [M5 results](RESULTS.md).

| Aligner | Text → molecule R@1/5/10 | Molecule → text R@1/5/10 | Epoch seconds | Peak MiB | AMP skips |
|---|---|---|---:|---:|---:|
| M5-1 v2 | 64.69 / 91.48 / 94.72 | 65.27 / 90.90 / 94.69 | 4,228.74 | 10,539.12 | 0 |
| M6-1 v3 | 64.14 / 90.93 / 94.44 | 65.24 / 90.78 / 94.47 | 4,411.43 | 10,512.64 | 0 |

V3 selected Hard 22 (overall epoch 28), reported elapsed 4,632.12 s and finished with 11,920 updates. No recall improved over v2. The v3 training pool excluded D/R; this is not an isolated test of negative mining.

Both prior arms trained on cached features from the same M1 EMA and v3 encoder. Values below are from the same first 512 validation rows, not the different checkpoint-selection subsets. Novelty is against ChEBI train_no_leak, not the paired union.

| Prior (epoch) | MSE | Exact / 512 | Morgan | MACCS | RDK | Valid | Unique | Novel | FCD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP (40) | 0.431650 | 6 (1.17%) | 0.3035 | 0.6386 | 0.4264 | 100% | 99.22% | 88.39% | 4.7003 |
| Flow (30) | 0.736772 | 3 (0.59%) | 0.2567 | 0.5875 | 0.3589 | 100% | 99.80% | 94.72% | 6.2859 |

MLP had lower MSE and FCD and higher exact and fingerprint scores. Flow had more unique and novel outputs. Both prior jobs exited 0.

## Hybrid v3 through the last confirmed update

Greedy EMA results below use the first **256** validation rows. A dash means no evaluation was scheduled, not zero. Validity was 100% at all observed validation and retention checks.

| Epoch | Global step | Train loss | Epoch s | Exact / 256 | Morgan | MACCS |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 1,115 | 1.00430 | 609.2 | 5 | 0.3802 | 0.6907 |
| B2 | 2,230 | 0.86145 | 606.1 | — | — | — |
| B3 | 3,345 | 0.79753 | 609.1 | 15 | 0.4569 | 0.7605 |
| B4 | 4,484 | 0.75017 | 624.7 | 21 | 0.4862 | 0.7773 |
| B5 | 5,623 | 0.71015 | 630.6 | — | — | — |
| B6 | 6,762 | 0.67818 | 631.0 | 28 | 0.5225 | 0.7948 |
| B7 | 7,901 | 0.65446 | 683.6 | — | — | — |
| B8 | 9,040 | 0.63884 | 767.1 | 36 | 0.5348 | 0.8032 |
| D1 | 9,280 | 0.54012 | 163.8 | 37 | 0.5392 | 0.8029 |
| D2 | 9,520 | 0.54875 | 163.3 | — | — | — |

The Broad-3 EMA decoded Fold D **before** its admission at Broad 4. The teacher had not trained on those pairs; this does not exclude prior unpaired M1 exposure. All 3,072 prompts had a valid candidate; 2,863 had at least eight distinct valid graphs. At width 10, 30,713/30,720 candidates were valid, 30,375 scorable, with 24,196 distinct graphs and 9.382 distinct graphs per prompt. The reference appeared naturally for 584/3,072 (19.01%). Decoding took 368.23 s with no OOM retries. These are training-bank statistics, **not** validation Oracle@10.

Retention R (256 withheld PubChem rows) went from **3** exact, Morgan 0.2642, MACCS 0.6437 at B3 to **17** exact, Morgan 0.3569, MACCS 0.7228 at B8. No D10/20/25/30 measurements were observed. Each observed Deep epoch used 4,591 unique replay rows in 30,606 examples. Ten logged epochs totaled 5,488.42 training seconds, with a maximum reported per-epoch allocation of 10,876.58 MiB and 0 AMP skips. This is not a final hybrid runtime or peak.

**Unmeasured:** Deep 3–30, including the zero-smoothing cooldown; hybrid greedy ±prior, raw/weighted Beam-10, Oracle@8 and Oracle@10 on val_512. No comparison to [M5-2's 246/512](M6_RESEARCH.md) can be made from Fold D or greedy val_256.

## Provenance for recovery

Reported hashes identify the interrupted experiment; they do not verify any local checkpoint.

| Object | SHA-256 |
|---|---|
| Stage-1 best_a.pt | `aac3254279c3180ac43f95a2c2c49630e37ac4d04026ea32e15c49ffb8aa69fe` |
| splits.json | `6d2bcf74069cac98a45261e3a2965a3b75a4e6943bc100a3354b2fa667280fdc` |
| m6_negatives.json | `4a9024750b4b2fd5e958652bc18e50264853757a6a7b318aee5dde8b60fe1239` |
| PubChem z_norm.pt | `51df75c4abefc863b1e59f6ae39af1a6a68bb28e62e63a50d63ca6ed0dad8ff7` |
| v3 aligner | `8f2e368065b85f0e68426be80826db9fb8d6778feb5d513a979d62bd90ad749b` |
| v3 MLP | `93dd79aea00060d93c0dfafd4d51b884c9db1498114bb8f473e3152f2d1734f4` |
| B3 teacher | `110bda003cb4b8642ef95ef459aa1001d74341275510511b6f6939af9b7c7a5b` |
| Fold-D bank | `8e644dd6671e1371a4cdeb1d7310d2bef0aef543bb5fee4873e4c0836e3d9137` |
| Last local dashboard snapshot | `3f2cc83ecfdb32a46375447cec946442c027debf22513347f28887debd677d6d` |

## Recovery and verification

The dashboard proxy subsequently obtained a **different** High-RAM T4 assignment. The new workspace had no M6 logs, checkpoints or tmux sessions. The old `latest.pt` and Fold-D bank were on the first VM's ephemeral disk, not in a local backup. Auto-resume cannot restore them on a replacement VM.

Windows: 26 smoke tests passed and the full suite passed 113/113 (79.38 s, including smoke). The replacement Colab passed 113/113 (102.19 s, `m61_verify`, exit 0). These are software checks, not evidence of completed training.

After bootstrap, `bash scripts/colab_job.sh restore m6_1` checked the pre-existing archive and verified all nine transferred inputs by SHA-256. This cold-start operation refuses an existing M6 data directory or alignment checkpoint directory. It does not recover M6 weights. After regenerating ChEBI and its views, the preparation job verified the two M1 reports against both checkpoint hashes, restored `frozen.json` using the original validation winner rule, and ran `m6_splits.py` and `m6_negatives.py` again. No PubChem re-crawl.

The second `m61_prepare` exited 0. The split and PubChem feature digests matched the first run. All four negative counts and zero overlap reproduced. The new negatives manifest digest was `b8db9bb9e18781503330c568fc10c878315b062e6562b28ee43e610d08dfebcd`; the cache and manifest include build timing, so do not treat them as bit-identical.

No final five-file transfer was possible from the interrupted run. A new run must complete validation and pass the backup checks before M6-2. Do not merge results from different teachers or score the sealed test sets to fill gaps.
