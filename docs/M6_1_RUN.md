# M6-1 · T4 run record — 2026-12-30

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
