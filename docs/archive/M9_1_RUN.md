# M9-1 · Native-384 molecular representations and text alignment

This stage fits two encoders. It does **not** train or evaluate a text-to-SMILES
generator. Reconstruction conditions on a molecule; retrieval ranks every
candidate in a named panel. Neither metric is a generation result.

## Reproduction on the A800

Use the existing, SHA-pinned ChEBI-20, PCDes, PubChemSTM and M7 archives
on the data volume. Do not copy the corpus to the client. The remote work
root is `/root/autodl-tmp/t2s_work`. The A800 has a 50 GiB data partition.
Before the first download, require 32 GiB free. Maintain a 12 GiB floor
including temporary checkpoint writes. The initial audit measured 22.09 GiB
free. Both M7 hybrid rolling files were already absent. After verifying the
four completed M8 winners locally and separately archiving the abandoned
300-step pilot winner, the five corresponding rolling states were removed
under their training locks. This left **33.12 GiB** free. No winner, broad
winner or report was pruned. The pilot is not an initialization.

After offline Windows tests, from WSL at the repository root:

```bash
bash scripts/a800_job.sh sync
# Only needed once on an A800 without PyArrow:
bash scripts/a800_job.sh run m9_arrow 'python -m pip install --no-cache-dir --no-deps --only-binary=:all: --target "$WORK_ROOT/cache/m9_packages" -i https://mirrors.huaweicloud.com/repository/pypi/simple pyarrow==18.1.0'
bash scripts/a800_job.sh status m9_arrow
# Require exit 0 before proceeding. The following can run concurrently:
bash scripts/a800_job.sh run m9_sources 'python scripts/m9_sources.py'
bash scripts/a800_job.sh run m9_backbone 'python scripts/m9_backbone.py'
# After both have exited successfully:
bash scripts/a800_job.sh run m9_1 'bash scripts/m9_1_run.sh all'
bash scripts/a800_job.sh status m9_1
```

For the split launch used here, run `python scripts/prepare_m9_corpus.py`
as `m9_corpus` and `HF_HUB_OFFLINE=1 python -m pytest -q` as `m9_pytest`
through the same launcher. Use `m9_1_run.sh prepared` after both exit 0.
The model download can overlap corpus construction and VAE fitting but must
finish before alignment. Restart a partial transfer with the same command.
Range progress is journaled outside the snapshot. The loader verifies the
LFS SHA-256 and metadata blob IDs, then performs an offline forward pass.
Only mirror unavailability permits the pinned full-text base fallback;
a digest mismatch is a hard error. A completed suite is idempotent.

## Experimental controls

* **Identity firewall.** The M0 archive contains 3,301 validation rows
  (3,294 distinct full keys) and 3,300 RDKit test rows. The deny-list covers
  every row, including overlength molecules and the failed test SELFIES
  conversion. It also covers all 3,000 official KV-PLM test lines, zero-based
  12000–14999, not just the evaluation subset. Line 12072 is blocked using
  an unsanitized RDKit parse of perchloryl fluoride. Lines 13119 and 13717
  contain only `*` and have no chemical identity; the input indices are
  recorded and wildcard graphs are forbidden. The KV-PLM files supply no
  CID column. Only numeric source CIDs are used; archive row IDs are not CIDs.
  Exact keys, the 14-character connectivity blocks and known CIDs all veto
  training admission.
* **Retention.** Preserve the 256-row M7 panel in its original order. For the
  new panel, rank the M7 external candidates by SHA-256 of
  `M9:42:<InChIKey>`; require unique captions, novel connectivity relative
  to ChEBI training and the deny-list, and 512 different blocks. This is a
  fresh holdout for M9, not an unseen sample for M7. Both panels are denied.
* **Data.** Use only `train_no_leak.jsonl` as the ChEBI training input.
  Reuse sealed canonical M7 data, then recover additional captions from the
  pinned PubChemSTM, PubChemSFT and Mol-Instructions training archives and
  the [L+M-24 training split](https://huggingface.co/datasets/language-plus-molecules/LPM-24_train).
  The [PubChem shard](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC)
  supplies systematic names and additional structures. Pin the actual bytes
  rather than executing dataset code. Normalize captions with NFKC, case
  folding and whitespace collapse for deduplication only. Keep distinct
  descriptions per full key; a key occurs only once in the VAE pool.
  Retain at most 595,000 natural pairs and 480,000 systematic pairs; exclude
  repeated captions of held retention rows. Preserve every paired key and
  long structure before capping unpaired extras. Length includes BOS/EOS.
  Fit the SELFIES vocabulary exclusively on the resulting training pool.
  The 99.9% coverage check is per token; also report row coverage without
  filtering evaluation rows for unknowns.
* **Selection.** The native 384-position XL VAE uses 64 × 32 posterior
  coordinates. ChEBI examples have weight 3, lengths above 200 have weight 2,
  and the weights multiply. Token-budget microbatches preserve separately
  normalized reconstruction, KL and invariance losses. Select the EMA by
  validation-384 Exact, then Morgan; compute population moments on one copy
  of each canonical training molecule. Active coordinates have variance
  above 0.01. The [BiomedBERT-large backbone](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-large-uncased-abstract)
  uses PubMed abstracts, not a supervised molecule generation task. Fine-tune
  all layers. The broad phase keeps multiple positive captions for a key;
  mask ambiguous caption and connectivity collisions. The broad winner
  mines natural-description rivals from training only. Hard refinement
  replays 15% external examples. Select on mean bidirectional validation-384
  R@1. Do not use test, PCDes, retention or validation-256 for selection.
* **Comparability.** M7-2 v4 used a different training firewall and encoder.
  Only ChEBI test-256 and the two unchanged PCDes panels allow matched-panel
  comparisons. ChEBI and PCDes have been scored in earlier research stages;
  they are not blind benchmarks. The 583- and 570-way scores are separate
  rankings, not a single accuracy with two denominators.

## Corpus run · 31 December 2026

The pinned archive prefilter excludes 3,090 PubChem rows whose supplied
SELFIES already exceed the context, before the expensive InChI pass.
An initial attempt stalled on CID 170652618 (904 tokens); a bounded
reproduction isolated the row. All surviving raw graphs are independently
canonicalized, length-checked and round-tripped. The corrected implementation
passed all 300 tests on both Windows and A800. No ChEBI, PCDes or retention
tokens were added to repair unknowns.

| Origin | Pairs | First contribution to unique VAE pool |
|:--|--:|--:|
| ChEBI-20 | 20,457 | 20,262 |
| PubChemSTM | 116,881 | 80,858 |
| PubChemSFT | 236,434 | 134,204 |
| Mol-Instructions | 105,976 | 100,739 |
| L+M-24 split_train | 115,252 | 112,657 |
| PubChem IUPAC shard | 480,000 | 484,622 |
| Additional M7 unlabeled | — | 115,676 |
| Additional CID2SMILES | — | 1,357 |
| **Total** | **1,075,000** | **1,050,375** |

The right column counts identities, not captions. The pool budget of
1,050,000 is soft: mandatory paired keys and long structures take priority.
Of 26,252 ChEBI candidates, 78 exceeded the context, 1,468 matched full
keys and 4,249 more shared connectivity. Rejecting the latter includes
stereoisomers that would have passed a full-key-only filter.

The deny-list contains 9,999 distinct full keys, 9,251 connectivity blocks
and 7,078 numeric CIDs. Both pools had zero matches by all three checks.
The compressed outputs occupy 272,817,512 bytes. The 950-token vocabulary
covered 99.99639% of validation and 99.99634% of test tokens at 384.
Six rows in each split have one unknown token, giving **99.818%**
whole-row coverage rather than 99.9%. Their scores remain in the denominator.

| Seal | SHA-256 |
|:--|:--|
| Corpus manifest | `4b23cbb51b2edb0746357dd5e6c6fd5885bc8b84d4a1fec03c2b4719a8b12711` |
| Deny-list | `c510b51e46f0324d63be36c6a09cd64c5510eb8689a91f26789f3a013da7fc04` |
| Vocabulary | `37a10d2f6af124881f6e8b7b0c6bcd089f30b78eaafaa0ca54831144033cbdf0` |
| BiomedBERT-large weights | `2d7a3e00619bab3b5c9a9d04dc173c6197becd5a53a253999ded7ed742ba2419` |

The A800 retrieved revision `f18ff5ec008285849e7c467b2618262b0def6238`
through the mirror. The offline encoder forward pass verified 24 layers,
1,024 hidden units and 335,141,888 encoder parameters. The base fallback
was not used.

## Training and recovery · 31 December 2026–1 January 2027

The A800 run used revision `b380e86` and the pinned large encoder. The
107,067,894-parameter VAE saw 1,108,435 weighted examples per epoch.
It completed 43,300 updates in ten epochs without a skipped AMP step.
The EMA improved at every scheduled validation. Validation-384 Exact rose
from 82.15% at epoch 2 to 96.72% at epoch 10, which selected the final EMA.
All 2,048 posterior coordinates were active on the unweighted training pool.
The validation-256 and validation-384 Morgan scores were 0.9902 and 0.9885,
respectively. Both Exact thresholds (96.5% and 96.0%) and the Morgan
threshold (0.986) were met. Neither panel reached 100% validity: one
reconstruction in each panel was invalid.

The planned shutdown occurred during the second broad epoch. The last log
line was batch 1,350 (step 3,450); the most recent atomic checkpoint was
batch **900** (step **3,000**). The 500-step save interval matters here:
450 logged batches had to be replayed. The checkpoint contained one finished
epoch, its broad leader, the running loss totals, optimizer, scheduler,
scaler and random states. The original suite log was archived before restart.

```bash
bash scripts/a800_job.sh run m9_1 'bash scripts/m9_1_run.sh prepared'
bash scripts/a800_job.sh status m9_1
```

The prepared path requires successful corpus and test markers. It rechecked
the VAE source, configuration, EMA and latent statistics without training
another epoch. Alignment rebuilds the frozen molecule features and token
batches before checking provenance and restoring the cursor. These preparation
messages do not indicate a restart of broad training.

The first resumed progress report was step 3,050. Across the nine
overlapping 50-batch reports through step 3,450, the largest absolute
difference in cumulative epoch loss was about 0.000022. Replay was not
bit-identical. Epoch 2 ended at step 4,200 as planned.

The 341,446,657-parameter aligner completed six broad epochs (12,600
updates) and twenty refinement epochs (960 updates) without a skipped AMP
step. It used in-batch contrastive learning with a nominal batch of 512,
not independent losses on accumulated microbatches. Gradient checkpointing
was active after restart. The broad winner at epoch 6 mined rivals from
422,416 external natural-description identities for 20,456 of 20,457
ChEBI anchors. Each refinement epoch included 3,610 external replay rows
alongside the ChEBI rows.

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

These are selected training observations. The selection criterion was
computed before rounding. The winning checkpoint (global epoch 26) improved
the validation-384 mean by 9.62 percentage points over the broad winner.
On the 512-row M9 retention panel, text-to-molecule R@1 moved from 77.73%
to 78.13%, while molecule-to-text R@1 fell from 80.86% to 76.17%.

## Locked evaluation

The evaluator checked the selected EMA, latent statistics, fine-tuned
encoder, training reports and corpus before opening the test panels.
It reproduced both validation retrieval rankings at R@1/5/10 and the
validation-384 reconstruction rate. It did not retune either model.
The table gives **counts**, not percentages. Each retrieval column counts
rank-one hits. The PCDes panels are nested and must not be added together.

| Panel | Rows | Exact reconstruction | Text → molecule | Molecule → text |
|:--|--:|--:|--:|--:|
| ChEBI validation ≤256 | 3,274 | 3,180 | 2,604 | 2,547 |
| ChEBI validation ≤384 | 3,289 | 3,181 | 2,611 | 2,557 |
| ChEBI test ≤256 | 3,273 | 3,190 | 2,584 | 2,548 |
| ChEBI test ≤384 | 3,290 | 3,190 | 2,598 | 2,561 |
| PCDes 583 | 583 | Not evaluated | 266 | 268 |
| PCDes 570 | 570 | 548 | 262 | 265 |

See [reconstruction, full retrieval and matched v4 comparisons](RESULTS.md#m9-1--representation-learning)
for rates and limitations. The sealed scores before cache export have SHA-256
`8d1a096eb140c0487bbcef887de537282dd8e5c804b2b61f7e59d929107d2434`.

## Artifacts and recovery

The suite records JSON summaries under `runs/stage9_{corpus,vae_xl,align_v5}`
and the sealed assessment under `runs/stage9_m9_1/eval_m9_1.json`.
The `latent_cache/m9_v5` index binds FP16 shards to their row indices, order
hashes and selected weights. It never exports test or PCDes states. An
interruption during export resumes from verified shards and sealed scores.
VAE training resumes at epoch boundaries. Alignment also stores an intra-epoch
cursor, negative bank and random state. Use the same launcher with
`--auto-resume` (already in the suite). Never edit the remote sources.

After successful evaluation, use **WSL** `bash scripts/pull_m9_1.sh --prune-latest`.
Alternatively, `bash scripts/watch_m9_1.sh --prune-latest` waits for a
successful `m9_1` exit and then invokes the same export.
This verifies the eight requested files on E: against two inventories, checks
the local `SHA256SUMS`, and compares the remote hashes again under the training
locks before removing only the two M9 rolling checkpoints. Omit the flag to
retain resumability. The selected checkpoints and reports remain available
on the A800; a rolling optimizer state cannot be reconstructed from a winner.

### M9-2 cache

The export contains pooled 1,024-dimensional text states and projected
512-dimensional embeddings, both in FP16. After the suite exited 0, a
second read verified every shard's size and SHA-256 against the cache
manifest. The 134 shards contain 1,078,801 rows and occupy 3,335,873,186
bytes. All 3,289 projected validation vectors matched online inference
bit for bit. The cache stays on the A800.

| Cache partition | Rows | Shards |
|:--|--:|--:|
| ChEBI training | 20,457 | 3 |
| External training | 1,054,543 | 129 |
| ChEBI validation ≤384 | 3,289 | 1 |
| M9 retention | 512 | 1 |

| Artifact | SHA-256 |
|:--|:--|
| Selected XL EMA | `262ef6af65616a2c71b4875c2b4b3071e6ec94c1506d1c40169eaa95383ab7e2` |
| Latent statistics | `a95cdb63028472e57023fdc3240562580fec324783b029a0f903c237057b847a` |
| Selected v5 model | `24b90b5b35f1af0b32e192eb8449f51691c3755705b46a5e6a828377a561d1de` |
| Final evaluation | `1c68d2757fc3fa765fad952c77a13d89322dcc55647fd306eade71e82926d9ac` |
| FP16 cache manifest | `6ac3473b952039e0d02fc32470c8cf55370d2404558e5c103fb522e8a1b8d3e1` |

### Verification and disk use

The suite and evaluation each exited 0. The WSL watcher then ran
`bash scripts/pull_m9_1.sh --prune-latest`. All eight files in
`E:\t2s_artifacts\m9_1\SHA256SUMS` also passed an independent Windows
rehash. Only the two M9-1 rolling checkpoints were removed (5.41 GiB
combined). Both selected weights and the broad winner remained on the
A800 and their hashes were rechecked. Across 4,387 disk samples during
the resumed run, the minimum observed free space was 16.36 GiB. After
pruning, 24.76 GiB remained available with the new alignment winner and
text cache in place.

The full offline suite passed **301 tests on Windows and 301 on the A800**.
Windows used `--basetemp="E:\project\T2S-Text2Smiles\.pytest_tmp"`; the
temporary directory was removed after testing. The Simplified Chinese
dashboard was checked in Edge using a separate loopback port with SSH
disabled, leaving the existing service on port 8765 untouched. To inspect
the archive without opening a port, run
`python scripts/dashboard_server.py --no-remote --once`. The dashboard
reads held-out aggregates only from the local, hash-checked archive, not
from live training logs.
