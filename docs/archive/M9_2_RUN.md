# M9-2 · Large generation study

**Preregistration (before the first optimizer update).** Rank Broad EMA epochs
1–4 by canonical greedy val_256 Exact, then validity-weighted bit Morgan,
then earlier epoch. Require mean teacher-forced token NLL on **each** of
retention_m7 (256) and retention_m9 (512) to be at most its Broad epoch 1
value + 0.15. Restart Deep from that Broad winner. Apply the same rule against
the selected Broad NLLs at Deep epochs 10, 20, 30, 38 and 42. The other five
validation points are descriptive only. Fail closed if none qualify. OOF
teachers use final epoch 20, not a held-out winner. Never tune on a test
panel. `test_previously_seen: true` refers to prior milestones.

## Population and provenance

M9-1 manifest SHA-256 `4b23cbb51b2edb0746357dd5e6c6fd5885bc8b84d4a1fec03c2b4719a8b12711`.
Reuse 1,075,000 pairs (595,000 natural including 20,457 ChEBI; 480,000
systematic) and the existing 1,048,908-view cache. Broad retains the full
3,000-line PCDes firewall. Deep is **not** a valid initialization for a
subsequent benchmark requiring that firewall. Its target population is the
external 583 and nested 570, not all 3,000.

A800 audit, 2027-01-01: all 26,252 M0 train_no_leak rows had zero full
canonical InChIKey overlap with each of ChEBI val 3,301, test_rdkit 3,300,
PCDes 583 and 570, retention 256 and 512. No scoring or held-out caption
selection. Exclude 78 overlength/missing and 19 vocabulary failures, leaving
**26,155** Deep rows, 5,698 more than Broad ChEBI. No UNK substitution.
Enumerated 309,244 distinct within-row alternatives (25,522 rows with all
12; 114 canonical-only), NPZ SHA-256
`1a787b2b70cc1ff3d58673dba35d4c66f066f83071cf6eb7d77074cad62346d7`.
Rotate 4,616 of 574,543 external natural pairs per full Deep epoch.
Folds use SHA-256 parity of full keys; only Deep is out of fold, not the
shared VAE, aligner or Broad generator.

The polymorphic M8 decoder already takes every dimension from the teacher
and text configuration. M9 binds those arguments in `train_m9_2.generator`
and checks an identical 384-row table. The M8 source stays byte-identical
because M8 checkpoints verify its source digest at load time.

On this A800, two atomic copies of the FP32 optimizer/model/EMA bundle plus
the winners cannot fit in the 12.76 GiB discretionary space. Only rolling
states use the separate remote system SSD at `/root/t2s_m9_2_rolling` via
stable `latest.pt` links. Save by atomic replacement on that same device;
keep winners, banks, caches, reports and all data under WORK_ROOT. Check
both devices before saves. No system-drive writes on the Windows client.

## Execution

Use the pinned M9-1 A800 snapshot, no online model resolution. The
production entry point is `bash scripts/a800_job.sh run m92_suite 'bash
scripts/m9_2_run.sh all'` from WSL after local tests and
`bash scripts/a800_job.sh sync`. The split launch used here was:

```bash
bash scripts/a800_job.sh run m92_enum 'export HF_HUB_OFFLINE=1; python scripts/prepare_m9_2_enum.py'
bash scripts/a800_job.sh run m92_sft 'export HF_HUB_OFFLINE=1; python scripts/train_m9_2.py --auto-resume'
bash scripts/a800_job.sh run m92_pytest 'export HF_HUB_OFFLINE=1; export CUDA_VISIBLE_DEVICES=; python -m pytest -q && python scripts/m9_2_verifier.py --audit-inputs'
bash scripts/a800_job.sh run m92_suite 'export HF_HUB_OFFLINE=1; bash scripts/m9_2_run.sh after-sft'
tmux new-session -d -s m92_pull 'bash scripts/watch_m9_2.sh --prune-latest >>.venv/m92_watch.log 2>&1'
```

The A800 suite checks prerequisite exit files before fold A. Every command
is logged to `$WORK_ROOT/logs/m92_*.log` with sibling `.exit` files. Use
`bash scripts/a800_job.sh status m92_sft` and `... status m92_suite`.
After a disconnect repeat the interrupted stage with the same code and
auto-resume, not a different seed. Never delete the weights lock for a
retry. Each search has a hashed chunk cursor. The script reloads the
same lock and reuses published prediction traces.

The preflight used 128 × 1, projected 55,945.50 MiB including optimizer
moments, below the 68 GiB checkpointing trigger. Effective batch is 128
except the final partial update. The FP32 restart bundle includes AdamW,
EMA, scaler, scheduler, RNG, phase and exact next batch. Data and replay
order are reconstructed deterministically. An interrupted synthetic run
matched uninterrupted model and EMA tensors exactly. Frozen canonical
anchors are evaluated with the selected XL EMA, never a random view.

The verifier uses fixed epoch 3, 16 lists per update, frozen embeddings and
four bottom encoder layers. It inherits M7-2's unscaled eight-way softmax
loss plus 0.20 times the mean margin-0.50 hinge. Both arms use the same
Large pretraining, group hashes, initialization and shuffled orders. The
v2 suffix inside the collator denotes the tag-free descriptor *layout*,
not a reused checkpoint. Group negatives are checked against both retention
panels and the ChEBI/PCDes full-key deny union. OOF restart deletion is
conditional on rereading the mined bank and group digests.

The WSL watcher exports only after suite exit 0. To retry manually run
`bash scripts/pull_m9_2.sh --prune-latest`. Compare local and remote
inventories twice and verify `SHA256SUMS` on E: before pruning rolling
states under the training locks. Keep Broad and final winners on the A800.
No datasets, prompt banks, group lists or optimizer states are exported.
For rollback, use the original checkout at `b1ad6b6` in a separate E:
worktree; it requires no changes to historical checkpoints or to port 8765.

## Observed training and eligibility

The run used seed 42, BF16 autocast, TF32 and gradient clipping at 1.0 on
the A800. No text gradient checkpointing was necessary for the generator.
Peak allocated memory was 60,909.78 MiB. Training completed 43,718 updates
(33,596 Broad; 10,122 Deep), covering 5,592,382 examples. All had canonical
posterior targets. The bridge used a 0.20 anchor weight and 0.10 training
drop probability. The EMA decay was 0.999. No preference optimization was
performed.

| Phase | Epochs | Spelling probability | Text probability | Label smoothing |
| --- | ---: | ---: | ---: | ---: |
| Broad | 1–4 | 0.40 | 0 | 0.030 |
| Deep | 1–30 | 0.60 | 0.25 | 0.030 |
| Deep | 31–34 | 0.15 | 0 | 0.015 |
| Deep | 35–36 | 0.15 | 0 | 0 |
| Deep | 37–42 | 0.05 | 0 | 0 |

The decoder actually received 1,717,606 alternative spellings in Broad and
588,711 in Deep. There were 97,052 changed captions (secondary sentence
permutations) and no changes during cooldown. The anchor always used the
original spelling. Canonical greedy validation follows; dashes mean no
retention assessment was scheduled.

| Phase | Epoch | Exact / 256 | Bit Morgan | M7 NLL | M9 NLL | Eligible |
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

Both selected EMAs passed both constraints. Final Deep val_256 Exact
increased by seven hits from epoch 30 to epoch 42, but the schedule had
no matched no-cooldown arm. The NLL guard is not a guarantee of unchanged
retention Exact. In particular, M9 retention Exact decreased from 75 to
61 of 512 between the Broad and Deep winners.

### Deep-only OOF and verifier

The fold populations were 13,173 (A) and 12,982 (B); 12,504 and 12,359
respectively survived the verifier anchor eligibility checks. Each teacher
trained on the opposite half for 20 epochs, with cooldown at 17–20. The
canonical B16 banks contained the correct structure for 2,759/4,096 and
2,830/4,096 training prompts. These are **not** independent test results.
Gold was included in every eight-way training list even when absent from
the beam. Of 8,192 OOF groups, 8,135 accepted four beam negatives; 13
accepted none and used other admissible negatives. An additional 8,192
lists used the typed RDKit edits and real-neighbor sampler without beams.
Both group audits found zero denied keys, retention keys or edits matching
known paired positives. All 16,384 anchors were distinct by key and
encoded prompt.

The two v3 checkpoints have the same initialization digest and all three
epoch-order digests match. Both used the pinned Large backbone, BF16 and
gradient checkpointing, 131,072 pairs per epoch and 3,072 optimizer updates
in total per arm. Recorded training times were 35.0 min (neuro-symbolic)
and 26.3 min (SMILES). Final mean train ranks were 2.926 and 3.425. No
test-dependent fallback to base or to a previous verifier took place.

### Seals and handoff

The validation lock was written before the held-out invocation, which
exited 0. Each fold's bank and lists were verified before deleting its
restart. The following digests identify the inputs and outputs;
the local artifact inventory is separate from Git.

| Object | SHA-256 |
| --- | --- |
| Deep enumeration manifest | `6ffe004c5ce03d2eb919cfd67ba184baec3743f86814b680dfa46395b5240ab7` |
| Broad EMA, epoch 4 | `870f19a680f844ca94532170c32dda200d094f10dd11a445d2e7cb4a6f5ffb7c` |
| Deep EMA, epoch 42 | `e0c7952d89e100ebe67bc161f8b35a2362dfe3eb67028fff6808b0002a2d8e7e` |
| OOF A bank | `a5b36e1871163cbe1e457e03a5e4112c9d3d50b5b1f75bb6f30cfdd426988f8a` |
| OOF A lists | `d35d47677c693ae4ce11f8a29143d6b93d441fb58fb53b8084383d8ba05b3455` |
| OOF B bank | `d9dd5407833f7180a81f85afeb04728a2c90a3a51669d196e29e8b3d810ff6a8` |
| OOF B lists | `023b4f885b03f2e2ff14485b56fe4b276a21915cab9160b295a1fb9af537e932` |
| Verifier v3, RDKit | `9aeaad9a668a956a2b4a617eba2527499e11dfd5155805298ff3d4f022e83cfb` |
| Verifier v3, SMILES | `a6634a7bf0916c5cc3d2a4fc7bf37d51d8cbf45abe30c64d438bd9d52b5e7516` |
| Validation report | `d65a37c3aec5af8493ef1705be8572b392e78eb82c6bb87200455ceace4bf6dd` |
| Weights lock | `3174cd67a335dd69bfa1a932add88a575eed005abafaabf7a0d1dd1a6a144253` |
| Held-out metrics | `8c067ca32d7e6db697c9ea9affbc406707c4bb98df6ab742db49ca6bfa6bf6e2` |
| Local SHA256SUMS | `176efc8f19395771114d06f0a6e5e86fff4c4aa54c2def480b21b09ad7e1eb05` |

The WSL transfer verified **49 files** under `E:\t2s_artifacts\m9_2\`.
An independent Windows rehash matched all entries. The three weight
exports were reopened with CPU, weights-only, memory-mapped loading:
`dualspace_large_best.pt` (epoch 42), `verifier_v3_neuro_best.pt` and
`verifier_v3_smiles_best.pt` (both epoch 3). The generator's saved query,
position and vocabulary tensors have shapes (1, 64, 640), (384, 640) and
(950, 640). The current evaluation source digest matched the weights lock.
The dashboard archive loader accepted all six M9-2 panels without errors.
The pull reported 18.602 GiB free on the A800 data volume after pruning.
The three winners and the separate Broad EMA remain remote. To resume
inference use the verified winners, not the deleted optimizer states.

## Release checks

The generator run was launched at `e2a9e85`, the two later training arms
and locked evaluation at `c135ce3`. Both original 310-test suites passed.
The dashboard update at `5005c1b` added 19 tests while training was in
progress. The expanded Linux suite exposed a completion estimate of
100.00000000000001%; `6b4ecf8` returns exactly 100% for completed jobs.
The initial A800 PATH lacked Node; the last run used the existing
VS Code Server Node v24.18.1 for the dashboard JS tests (no installation).

| Final check | Invocation | Result |
| --- | --- | --- |
| Windows | `python -m pytest -q --basetemp="E:\project\T2S-Text2Smiles\.pytest_tmp"` | 329 passed, 115.51 s, exit 0; basetemp removed |
| A800 | `m92_release_node` via `a800_job.sh run`, offline `python -m pytest -q -rs` | 329 passed, 86.53 s, exit 0 |
| A800 job records | `m92_enum`, `m92_sft`, `m92_oof_A`, `m92_oof_B`, both verifier arms, `m92_val`, `m92_locked`, `m92_suite` | all exited 0 |

After the final suite, the data partition had 19,970,408,448 bytes free.
No dashboard process was restarted. See [locked metrics](M9_2_METRICS.md)
for the validation grid winners, held-out comparisons and probe outcomes.
