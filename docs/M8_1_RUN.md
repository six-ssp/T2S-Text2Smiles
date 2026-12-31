# M8-1 · Matched GRPO on the A800

The intervention is the reward used to update **one** null-prior generator.
A raw result uses the first decoded hypothesis without a validity filter,
retriever, verifier, consensus vote or second generator. The separate space
reranker is not evidence for internalization. The 35% target applies to pure
decoding, not the oracle or the space reranker.

## Frozen inputs and firewall

The original M7 loaders verify each digest against its training report and
check the phase, model configuration, corpus manifest, tokenizer and text
shard order. Both policy and reference start at the same Deep-35 EMA.

| Role | Checkpoint under `$WORK_ROOT/checkpoints` | SHA-256 |
|:--|:--|:--|
| Initial policy and fixed reference | `stage7_hybrid_v4_clean/best.pt` | `b6ded8aed60bb78dbfac68567b5a9850265f072461be1b4a5cfb14e3d799e2fa` |
| Posterior mean | `stage7_vae_large/best.pt` | `45b23956ce6133df542aecf5f02306b17cfedac9978468721c22993be29fd77d` |
| Frozen projection and pooled text | `stage7_align_v4/best.pt` | `84cb7df0f9530865e48b376691732b5429aba452a9f63f283c1e4be98d4d4902` |

The M7 corpus manifest (`b009e79d3a02d3d3fc06ca845a55a495135049c425eae3921aa140a1783b635c`)
binds the existing union of 7,423 excluded full InChIKeys. It includes validation,
ChEBI test, all 583 PCDes identities and Retention R. Training rechecks the
exclusion list without loading any test prompts, test outcomes or probe targets.
The 280,000-row external shard is **not** the replay pool. Only the 82,764
records with final caption origin `pubchemstm` are eligible. At each epoch,
shuffle 26,015 eligible `train_no_leak` prompts with the next 4,591 indices
from a cyclic permutation of those records. The stream spans epoch boundaries
without dropping the tail. The seed, replay windows and full 48,000-prompt
order are bound to both reports. The upstream SFT saw a broader mix in M7;
the exclusion and source restriction here refer to the M8 updates.

## Optimization and selection

- [Configuration](../configs/m8_1_grpo.yaml) · [trainer](../scripts/train_m8_grpo.py) ·
  [reward components](../src/t2s/utils/rl_rewards.py). Use BF16 autocast and
  TF32 on A800, not on T4. The cached text vectors are independent of the
  trainable policy. After deduplication, encode canonical SELFIES once per
  rollout batch; an overlength or OOV graph has no cosine, not a truncated graph.
- Each step draws 8 samples for each of 32 prompts at temperature 0.85 and
  top-p 0.95. The raw policy probabilities in the clipped surrogate are
  teacher-forced, not renormalized after nucleus sampling. Dropout is off;
  gradients still propagate to the text encoder. Each inner epoch accumulates
  four 8-prompt micro-batches and takes one AdamW update. Thus 1,500 steps
  mean **3,000 optimizer updates** and **384,000 sampled sequences** per arm.
  LR warmup/decay advances per rollout; EMA warmup advances per optimizer update.
- Tiered weights are 0.20 for clipped alignment cosine, 0.25 for bit Morgan,
  0.20 for composition, 0.10 for stereo and 0.25 for strict Exact. Invalid
  candidates score zero. The control computes the same diagnostics but only
  weights Exact. Groups with population SD below 0.0001 get zero advantage;
  otherwise divide by SD floored at 0.05 and clip to ±4. Token reductions
  exclude padding, include EOS and give each sequence equal weight. KL is
  the sampled-token k3 estimate, **not** full-vocabulary KL.
- Step 0 is the SFT validation baseline, not a sampled reward. Every 25 steps
  publish window means; every 150 steps evaluate EMA and save full state.
  Maximize strict greedy Exact on the first 256 validation rows, breaking ties
  by bit Morgan then earlier step. Require R token NLL ≤ baseline + 0.15.
  Step 0 remains eligible. Verify pending EMA hashes on recovery.
- Audit the tiered trajectory at 0, 150 and 300. Treat sustained KL explosion
  (>0.5) or a >3 percentage point loss of validation Exact at 300 as
  instability. Do not change the training design based on held-out scores.

### Validation-only restart

The initial tiered attempt at `71922c2` crossed the prespecified 3-point
threshold at step 300. This was a **validation** stop, not a KL explosion.
Rows below report the EMA; reward and sampled KL average the last 25 steps.

| Step | Greedy Exact / 256 | Bit Morgan | R NLL | Reward | k3 |
|---:|---:|---:|---:|---:|---:|
| 0 | 77 | .67673 | .29062 | — | — |
| 150 | 76 | .67531 | .30332 | .84908 | .00478 |
| 300 | 68 | .66096 | .31268 | .82724 | .00465 |

The 9-hit decline (−3.516 pp) motivated a fivefold reduction in **both**
peak LRs, preserving their ratio: text 3e−6 → 6e−7, decoder 1.5e−5 → 3e−6.
β remains .04. The fresh comparison starts from Deep-35, not from the
interrupted policy, optimizer or sampler. Both arms have the same revised
schedule. This is a matched training comparison, not a symmetric search
over hyperparameters: only the tiered pilot informed the LR change.
The A800 archive `stage8_pilot01_tiered` is excluded from selection.
Its metrics SHA-256 is
`7f14e4933d7d40c0f6badd760277ec2ec1e04be257f64f68bef0283b96960e43`.

### Matched runs at `ed3e2ef`

Windows and A800 each passed 249 tests for the revised configuration
(`01c757d2f0d68df26a5db7acac9fe34ad1bb2203b31a747bf594c6cb699249d7`).
Both arms saw 40,773 ChEBI and 7,227 replay prompts including the partial
second epoch. The shared ordered-index digest was
`e1ac90af668e360842505571d95520dbea759c99fe08a0d718bb84a2bf0b9224`.
The training reports differ in mode and weights, not seed, schedule, data
or model provenance. Timings below exclude evaluation and checkpoint I/O
for step throughput. Validation and retention entries are at the selected EMA.

| Quantity | Exact-only | Tiered |
|:--|--:|--:|
| Rollout steps / AdamW updates | 1,500 / 3,000 | 1,500 / 3,000 |
| Mean s/step · peak allocated GiB | 1.857 · 8.86 | 1.870 · 8.86 |
| Mean active groups | 17.49% | 31.90% |
| Mean k3 · token entropy (nats) | .000493 · .07090 | .000835 · .07067 |
| Mean sampled Exact | .77168 | .77263 |
| Mean reward, first → last 150 steps | .77432 → .77961 | .84690 → .84945 |
| Selected step | 900 | 1,500 |
| Validation hits / 256 · bit Morgan | 80 · .67877 | 79 · .68808 |
| Validation NLL · validity | .29223 · 100% | .29648 · 100% |
| R hits / 256 · bit Morgan · NLL | 20 · .38648 · .29474 | 22 · .39201 · .30235 |

Raw rewards have different scales and must not be compared between arms.
At the revised rates, tiered hit 77 → 76 → 74 on steps 0 → 150 → 300;
the 1.17-point decrease did not trigger a restart. Step 300 averaged
2.126 s/step, active fraction .325 and k3 .00050. R NLL was .29494.
The best tiered checkpoints by hit count (450, 1,350 and 1,500) tied
at 79; step 1,500 won on bit Morgan. The controls were not shortened to
match the selected step.

## Execution

On Windows use the repository's offline SELFIES installation in
`.venv\m0` on `PYTHONPATH` alongside `src` and `scripts`. Run
`python scripts/train_m8_grpo.py --smoke-test` and
`python scripts/eval_m8_1.py --smoke-test`. Use
`python -m pytest -q --basetemp="E:\project\T2S-Text2Smiles\.pytest_tmp"`
and remove that dedicated test directory immediately afterwards.

From Ubuntu-20.04 in `/mnt/e/project/T2S-Text2Smiles`, run **one stage at a
time**. Each launch returns before the job finishes. Check
`bash scripts/a800_job.sh status NAME` and require exit 0 before proceeding.
The A800 workspace is `/root/autodl-tmp/t2s_work`. Allow space for atomic
replacements; M7's inherited startup guard also requires 28 GiB free.

```bash
bash scripts/a800_job.sh sync
bash scripts/a800_job.sh run m81_check 'export HF_HUB_OFFLINE=1; python -m pytest -q --basetemp="$WORK_ROOT/tmp/m81pytest" && python scripts/train_m8_grpo.py --gpu-smoke'
bash scripts/a800_job.sh run stage8_grpo_tiered 'export HF_HUB_OFFLINE=1; python scripts/train_m8_grpo.py --mode tiered --auto-resume'
bash scripts/a800_job.sh run stage8_grpo_exact_only 'export HF_HUB_OFFLINE=1; python scripts/train_m8_grpo.py --mode exact_only --auto-resume'
bash scripts/a800_job.sh run stage8_m8_1_lock 'export HF_HUB_OFFLINE=1; python scripts/eval_m8_1.py --validation-only'
```

The [evaluator](../scripts/eval_m8_1.py) searches independent widths 1, 5,
10 and 16 on the same first 512 validation rows. It also sweeps the Beam-16
score `a × length-normalized LM + b × v4 cosine` with `b=1` and
`a ∈ {0.0625, 0.125, 0.25, 0.5, 1}`. The optional validation-only
`--verifier-ceiling` reuses frozen M7 coefficients and cannot participate in
selection. SFT is a comparator, not an M8 candidate. Maximize strict Exact
then bit Morgan; prefer pure decoding, narrower beams and then the control
on ties. Freeze the winner, pure alternative, candidate grid, ablations and
source digests **before** launching the held-out command.

```bash
dir=/root/autodl-tmp/t2s_work/runs/stage8_m8_1
seal=$(ssh -4 a800 "cd $dir && cat weights.lock.sha256")
[[ $seal =~ ^[0-9a-f]{64}$ ]] && ssh -4 a800 "cd $dir && echo '$seal  weights.json' | sha256sum -c -" &&
  bash scripts/a800_job.sh run stage8_m8_1_final "export HF_HUB_OFFLINE=1; python scripts/eval_m8_1.py --final $seal"
# Only after final exits successfully:
bash scripts/pull_m8_1.sh --prune-latest
```

One sealed prediction trace per corpus serves both denominators. Both RL
arms' pure decoders are prespecified ablations, not an opportunity to reselect.
The 27 excluded ChEBI rows contribute empty predictions on the 3,300-row
denominator. The headline match is canonical isomeric SMILES; InChI agreement
is a separate compatibility check. Sparse-count Morgan uses valid pairs.
Comparisons use archived, order-verified M7 predictions (including the
non-selected dual **RDKit**, not dual SMILES), two-sided exact McNemar and
10,000 paired normalized-caption cluster bootstrap replicates. Intervals are
pointwise and do not measure between-seed variance. `test_previously_seen: true`
applies because earlier milestones used these benchmarks.

Use the same command and seal to recover an interrupted final run. Completed
traces are reused; completed evaluation cannot be repeated. The pull verifies
seven files and writes `SHA256SUMS` in `E:\t2s_artifacts\m8_1`. Only those
two M8 rolling checkpoints are eligible for pruning, after re-verification
and only if free space is below 15 GiB. Revert the implementation commit in
a clean worktree to undo source changes; upstream M7 checkpoints are read-only.

## Completed run audit

Both training jobs, the validation lock and the final evaluation exited 0.
The lock binds validation SHA-256
`b6de01d339935aae3d0ae0d2195213a9c671552f83effadd3c39d540279d7cf4`.
The final scoring loop took 1,593 s excluding startup. All seven [artifact
digests](M8_1_METRICS.md#verified-files) matched on the A800 and E:.
After the final regression suite the A800 data volume had 29.92 GiB free;
neither rolling checkpoint was pruned. The local dashboard loader recovered
61 points per arm plus the locked results with no integrity errors.

Final regressions: 249 passed on Windows (153.37 s) and 249 on A800
(73.25 s). An independent SciPy binomial check of all 98 exact McNemar
values agreed within 1e−12, and every difference in hit counts matched
the corresponding number of rescues minus regressions.
