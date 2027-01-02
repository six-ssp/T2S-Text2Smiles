# M9-3 · Supervised PCDes protocol and run record

This branch adapts the M9-2 **Broad** generator to the KV-PLM paragraphs.
The ChEBI Deep checkpoint is neither an initializer nor an OOF teacher.
The ChEBI-20 numbers remain those of [M9-2](M9_2_METRICS.md). The two
benchmarks use different fine-tuning data. [Table 2](M9_3_METRICS.md)
reports the supervised branch separately.

## Immutable inputs

The run began at `3884a34392685e238379e9d2ab8dbf0d4dcdc261` on main.
Source files were edited on E:, synced one way, and executed on a single
80 GB A800 PCIe with the existing offline model cache. Logs refer to that
parent revision; the data manifest, training records and lock bind the
actual source bytes. Reproduce earlier code seals from the corresponding
Git revision rather than replacing old seals.

| Parent | SHA-256 |
|---|---|
| M9-1 corpus manifest | `4b23cbb51b2edb0746357dd5e6c6fd5885bc8b84d4a1fec03c2b4719a8b12711` |
| M9-1 deny list | `c510b51e46f0324d63be36c6a09cd64c5510eb8689a91f26789f3a013da7fc04` |
| XL VAE | `262ef6af65616a2c71b4875c2b4b3071e6ec94c1506d1c40169eaa95383ab7e2` |
| Align v5 | `24b90b5b35f1af0b32e192eb8449f51691c3755705b46a5e6a828377a561d1de` |
| M9-2 Broad, epoch 4 | `870f19a680f844ca94532170c32dda200d094f10dd11a445d2e7cb4a6f5ffb7c` |
| PCDes training manifest | `9e1e72dbb525e29dfd5480fb4b6e3bbc651795ef1fc6c3305bb7a48897014058` |
| Verified alternate views | `ad5231cbde5fb2a5074af72f31e256ab22e802d15c53db9f07d905ffc47beae8` |

### Definition of disjointness

The two KV-PLM files at revision `83f6292f559fef4a17e179c9611c8e84a9d31905`
are checked against `SOURCE_SHA256` in `scripts/eval_pcdes_zeroshot.py`.
Use zero-based physical lines, without dropping blanks. Training reads
descriptions only through 11999. The pre-lock test pass is an identity
audit, not a prompt or performance analysis. The matched 570 indices come
from the pinned M5 manifest.

The rerun checked **1,075,000 pairs** and **1,050,375 VAE molecules**.
Neither intersected the M9-1 deny union by full InChIKey, connectivity
block or available numeric CID. The PCDes files have **no CID column**;
membership of each defined test graph was verified by key and connectivity.
This does not establish independent CID coverage for PCDes, exclusion from
general language pretraining, or a globally unseen benchmark. Earlier
experiments used the 570 subset. Line 12072 requires the M9-1 nonsanitized
identity fallback; it is still blocked. Lines 13119 and 13717 are wildcards.

| Official lines | Input | Used | Rule |
|---|---:|---:|---|
| Train 0–10499 | 10,500 | 9,108 | 1,330 held keys, 45 long, 12 OOV, 3 invalid, 2 failed SELFIES |
| Validation 10500–11999 | 1,500 | 1,483 | Native eligible, nonempty, test-disjoint for selection |
| Test 12000–14999 | 3,000 | 3,000 | No dropped lines; all panels index the same predictions |

Five keys were shared between validation and test. They were not used to
select a model. The supervised deny union includes the official PCDes
validation and test keys **and** the existing ChEBI validation/test and
retention protections. The 1,330 are exclusions by that union, not a
claim of 1,330 PCDes train/test duplicates. No overlap was found for
train vs validation, train vs test, replay vs held or replay vs train.
Earlier Broad and XL training did not exclude PCDes validation as a panel;
the validation lock records upstream exposure counts.

### Training and selection

* The immutable 950-token vocabulary includes start/end in the 384 budget.
  The seeded RDKit enumeration produced 105,043 distinct verified alternative
  spellings across rows, up to 12 per row. 8,532 rows had all 12; 109 had
  none and retained canonical mode. An 85,000-row reserve of M9 natural
  descriptions supplies 1,607 rotating rows per full epoch (15% of 10,715).
  No IUPAC replay or PCDes training identities enter the reserve.
* Text length is 384 for both alignment comparators, the generator and the
  verifiers. Contrastive refinement uses frozen XL posterior means,
  a 512-D shared projection, 0.50 view probability, symmetric multi-positive
  contrastive loss and a 0.10 margin with weight 0.25. Peak preflight
  78,474 MiB activated text checkpointing; the contrastive batch stayed
  256. Select the best evaluation model (not a smoothed score) at epochs
  1, 3, 6, 9, 12 and 15 by mean bidirectional R@1. Step zero is descriptive.
* Supervised generation starts again from Broad. The 128-example preflight
  projected 77,232 MiB; 64 projected 20,987 MiB with checkpointing. Use
  two microbatches, clipping at 1.0 and EMA 0.999. Text and decoder/projection
  peak rates are 1.5e−5 and 1.5e−4, with 5% warmup and cosine decay to
  1e−6 and 5e−6. Anchor weight 0.20; chemical memory dropout 0.10.
  The first sentence stays fixed during secondary-sentence permutation.

| Epochs | Noncanonical target | Text shuffle | Label smoothing |
|---|---:|---:|---:|
| 1–33 | .60 | .25 | .030 |
| 34–37 | .15 | 0 | .015 |
| 38–39 | .15 | 0 | 0 |
| 40–45 | .05 | 0 | 0 |

The 256-prompt checks at 1, 5, 10, 15, 20, 25, 30, 35, 40 and 45 are
diagnostics. Only epoch 45 EMA may be exported. Compare retention NLL at
15, 30 and 45 against Broad at the **same** text length. The final guard
is 0.31231409 + 0.15; no substitution of an earlier epoch is permitted.

* OOF assignments hash the full key. The 22-epoch complements use the same
  Broad parent, with cooldown starting at 18 and sharp mode at 20. Only
  supervised updates are OOF. For each held half, select up to 3,072
  singleton, typed-edit-eligible anchors before decoding. Each supplies a
  canon Beam-16 list and a separate typed single-edit list. Both have
  eight positions; complete both with training-only neighbors. All eight
  identities, including edits and beam negatives, are subject to the deny
  union. Raw bank hits are not counts of admissible training negatives.
* Both three-epoch cross-encoders start from fresh pinned BiomedBERT-large.
  Identical grouped permutations use the M9-2 listwise + 0.20 pairwise loss.
  Text uses up to 382 content pieces plus boundary tokens. Both arms enforce
  the same joint limit of 512, with whole-list abstention at evaluation.
  Only the neuro-symbolic layout sees the V2 composition, chain, rings,
  charge and stereo sequence. No SMARTS tags.
* The first 512 eligible validation prompts determine the pure decoder and
  three B16 fusion policies by strict Exact, then bit Morgan, then grid
  order. Production compares canon B10/B16 and equal-prior two-root B10
  marginalization. Greedy and aug B16 are validation diagnostics. Only
  B16 and the locked winner's required roots are decoded on test.
  No bridge or descriptor intervention selects
  a rule. Only a matching validation hash and weights digest allow test
  prompt access. Beam cursor shards and the prediction trace are
  content-addressed. Re-entry verifies or resumes that trace, not another
  policy search.

## Reproduction and recovery

Use the shared workspace `/root/autodl-tmp/t2s_work` and the existing
`scripts/a800_env.sh`. Do not download models, install a second CUDA
stack, or move datasets to Windows. From WSL in the repository, after
local CPU tests:

```bash
bash scripts/a800_job.sh sync
bash scripts/a800_job.sh run m93_pytest 'export HF_HUB_OFFLINE=1; CUDA_VISIBLE_DEVICES= python -m pytest -q -rs'
bash scripts/a800_job.sh status m93_pytest
# Proceed only after a successful test exit. Use a fresh session name if occupied.
bash scripts/a800_job.sh run m93_suite 'bash scripts/m9_3_run.sh'
bash scripts/a800_job.sh status m93_suite
bash scripts/watch_m9_3.sh --prune-latest
```

The staged launch used `m93_prepare`, `m93_align`, `m93_gen` (the
`sft` option), then `m93_suite` (`after-sft`). A nonblocking lock
rejected the first concurrent continuation before any OOF work. The
continuation was queued behind generator exit; the launcher now waits
before acquiring that lock. All fit entry points accept `--auto-resume`.
The restart unit is an epoch boundary for alignment and generation and a
saved accumulation window for verifier training. Seeded epoch sampling
makes replay deterministic. Only verified OOF banks, groups and seals
permit removal of the corresponding OOF restart.

Data-volume checks reserve at least 12 GiB. Alignment, generator and
neuro-symbolic optimizer states use the separate A800 system volume
through the M9-2 rolling helper. OOF and control-arm restarts use
`/dev/shm/t2s_m93`; these withstand SSH loss but not a VM reset. Verifier
winners are persistent files on the A800 system SSD under
`/root/t2s_m93_winners`, linked into the checkpoint tree. No historical
winner needs deletion. `pull_m9_3.sh --prefetch` can transfer finished
winners early. It cannot prune. The final `--prune-latest` pass checks
both remote inventories, local SHA256SUMS, lock, final report, trace,
OOF seals, and exact restart destinations. It excludes datasets, raw
predictions and beam shards. The archive root is
`E:\t2s_artifacts\m9_3`.

For source rollback, use a separate worktree at `3884a34`. Never restore
a ChEBI Deep file into the Broad slot. Verified exports are inference
weights, not optimizer resumes. To restore one, verify SHA256SUMS and
copy the named winner back to the corresponding empty run location;
restore the verifier link target rather than replacing its link.

## 2027-01-02 execution ledger

All times below are Beijing time. The A800 logged UTC. The run used
the original offline BiomedBERT-large model revision, not a text-to-SMILES
checkpoint. The final fit, validation and locked jobs all exited 0.

| Job | Observed completion or audit |
|---|---|
| Alignment | 630 updates; epoch 6 selected, mean R@1 79.06% vs step-zero 75.39% |
| Generator | 11:44:35; 3,780 updates; epoch 45 NLL on retention 0.335355 |
| OOF A | 12:09:00; 4,403 eligible, 3,072 anchors; 1,590 natural Beam-16 hits |
| OOF B | 12:34:08; 4,279 eligible, 3,072 anchors; 1,646 natural Beam-16 hits |
| RDKit verifier | 13:01:19; 2,304 updates; epoch-3 mean training rank 4.5103 / 8 |
| SMILES-only verifier | 13:22:31; 2,304 updates; epoch-3 mean training rank 2.9824 / 8 |
| Validation | 13:34:45; 512 prompts, 7 decoders, 4 interventions |
| Locked test | 14:11:26; 3,000 prompts, canon B10/B16 and aug B10; one trace |

The audits cover 6,144 mined lists plus 6,144 typed lists, or 98,304
candidate positions. Only the two verified fold restarts were pruned
during training. The last verifier restart was on volatile storage.
When the final pull found its target already absent, the guard stopped
before deleting any other restart. The recovery path only accepts that
specific dangling link after matching its literal and resolved targets
and rechecking the winner inventory. The four inference weights are
independent of this temporary file. The final verified pull exited 0:
three restart files and the stale link were removed, no M9-3 latest
paths remained, and the data SSD had **15.388 GiB free**. A separate
remote SHA-256 pass after cleanup matched all four winners, the policy
lock and metrics. No older run was pruned.

| Export or record | SHA-256 |
|---|---|
| `align_pcdes_best.pt` | `76f829fdccc376d1b1c8cc74af840a4e96aeb9223b307207ef36cc6bb0fdcc17` |
| `dualspace_pcdes_best.pt` | `91770885561bda21d28299573065e55bf37fb7f25dfef325b78eb3f6ff1a762b` |
| `verifier_pcdes_neuro_best.pt` | `b2323727a35aa66b4db65a6506d986f28d9114130d8628f1c8a7c84f4487ba87` |
| `verifier_pcdes_smiles_best.pt` | `a8bd921e7717cc7f248f9d2ce341d415dc8cd45913376f2172a8a03802af59d3` |
| Validation | `5196716f6ced47347071d075dce385150b68542f47cc702339cbb9aff13c32a5` |
| Policy lock | `1738e3274eaf6b159a8f6a9ed11fb622202ae35cc0494375d490d9336f98226d` |
| Held-out trace (remote only) | `0bfdf930cfcfb6937bbd1d69c621e97490a9e3d59b0a8d459469da693b855f64` |
| Metrics | `4be7e37ea979bf42a426f19bbd106862ef91e8db0db7a112e441b7a514a222f1` |
| SHA256SUMS | `a2db40a412a6e3732592b227459340ddb0aae659ba3f0f3a685c7c120bbdabc4` |

Windows independently hashed 36 files (5,666,026,415 bytes). Each Exact
and InChI count, paired win/loss difference, panel length and bootstrap
count was checked against the archived metrics. The local dashboard
loader returned both M9-3 completion and the M9-2 ChEBI result without
binding or restarting port 8765.

Final test commands and outcomes:

* Windows: `python -m pytest -q --basetemp="E:\project\T2S-Text2Smiles\.pytest_tmp"`
  — 337 passed, 118.19 s. Temporary directory removed in the runner's
  finally block. No downloads.
* A800: `CUDA_VISIBLE_DEVICES= python -m pytest -q -rs` — 337 passed,
  98.56 s. An initial run skipped a Node-dependent rendering test;
  exposing the existing Node 24.18.1 binary in the job PATH resolved it.
  The tests ran on CPU while training used the GPU.
