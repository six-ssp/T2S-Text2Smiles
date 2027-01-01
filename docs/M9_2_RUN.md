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
