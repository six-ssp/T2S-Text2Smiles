# M8-2 · Unified dual-space generator on A800

**Question.** Does an explicitly supervised, jointly learned molecular memory
help a text-conditioned decoder? Does preference learning on errors from
Deep-stage cross-fitting improve that decoder? These are distinct questions.
Dropping the bridge at validation measures *reliance* on the trained slots,
not the causal effect of training with the anchor. Comparing outputs in the
two spelling modes is not a training-without-enumeration control. M8-2 vs
M7-2 also changes length, supervision, curriculum and checkpoint selection.

## Fixed inputs and populations

- [Generator](../src/t2s/models/dual_space_generator.py) ·
  [schedule](../configs/m8_2.yaml) · [enumeration](../scripts/prepare_m8_2_enum.py).
  Stage 1 remains the **256-position**, 48 × 32 M7 VAE. Its frozen posterior
  statistics are from 26,015 training molecules, not from the enlarged set.
  Stage 2 supplies two disjoint instances: all twelve BiomedBERT-fulltext
  layers and embeddings are updated in the policy; the original alignment
  tower and projection never receive policy gradients. No MLP is loaded.
- The M7 corpus manifest SHA-256 is
  `b009e79d3a02d3d3fc06ca845a55a495135049c425eae3921aa140a1783b635c`.
  The ordered 765-token vocabulary is unchanged. Preparation reads protected
  inputs only to check digests, deny keys and establish source-index/length
  maps. Neither test captions nor outcomes enter training or selection.
  The union of 7,423 excluded full InChIKeys includes every validation, test,
  PCDes-583 and retention identity. For **both** training pools all four
  intersections are empty, checked **before** length filtering.
- The audited external shard is not exclusively PubChemSTM. Broad uses all
  280,000 rows: 100,792 PubChem SFT, 96,444 Mol-Instructions and 82,764
  PubChemSTM by final caption origin. Only the latter are eligible for replay.
  A seeded cyclic permutation advances by round(0.15/0.85 × primary rows)
  each epoch. A row means a ChEBI prompt during Deep and a pair during RPO.
- RDKit 2026.9.2 and SELFIES 2.2.0 produced **309,252** ChEBI alternatives
  and **837,340** external alternatives. A SHA-256-derived molecular seed
  starts RDKit's random traversal stream. Reject unknown tokens, overflows
  (including BOS and EOS), duplicate sequences and non-identical canonical
  isomeric round trips. 25,522 ChEBI molecules reached 12 alternatives;
  278,928 external molecules reached three. Canonical-only rows (132 and
  586 respectively) stay in mode 0. Enumeration changes spellings, not the
  number of distinct chemical graphs.
- Compact uint16 arrays and nested offsets live only under
  `$WORK_ROOT/cache/m8_2_enum`. The digest-bound manifest contains the
  complete zero-based index maps, including both PCDes populations. The
  validation panels are the first 256 and 512 entries of **val_len256**,
  not prefixes of the enlarged validation set.

| Source | Before length screen | ≤256 | ≤384 |
|:--|--:|--:|--:|
| ChEBI train_no_leak | 26,252 | 26,015 | 26,174 |
| ChEBI validation | 3,301 | 3,274 | 3,289 |
| ChEBI test_rdkit | 3,300 | 3,273 | 3,290 |

The screen requires an available SELFIES string. It recovers 159 training
and 17 test references. **384 does not cover every reference.** The final
decoder receives all 3,300 prompts without a reference-length filter. The
3,273 paired rows are a subset of that same trace; only the archived models
have blank predictions inserted at the other 27 original positions.

| Frozen dependency | SHA-256 |
|:--|:--|
| VAE | `45b23956ce6133df542aecf5f02306b17cfedac9978468721c22993be29fd77d` |
| Posterior statistics | `1ad05fe5d899a324f28ac5b0b19e677b3b42aaf9ee695db1f350e8b7f4e27eac` |
| v4 alignment | `84cb7df0f9530865e48b376691732b5429aba452a9f63f283c1e4be98d4d4902` |

## Training and checkpoint selection

1. [SFT](../scripts/train_m8_2.py) copies the VAE decoder, extends learned
   positions with a sinusoidal tail scaled like the last 16 VAE positions and
   prepends a spelling token to 48 chemical slots and live text states. Two
   pre-norm query blocks predict standardized posterior means. Chemical memory
   is dropped on 10% of training rows. The decoder sees the chosen spelling;
   the frozen teacher sees **only canonical** sequences of at most 256 tokens.
   Training minimizes token CE plus 0.20 × (Smooth L1 with β=.5 + half the
   pooled cosine distance). Longer rows contribute CE only.
2. Broad: 10 epochs × 306,174 rows; batch 128; augmentation probability .50,
   smoothing .03. Deep starts from the validation-winning Broad EMA with a
   new optimizer, schedule and EMA. For the first 34 of 40 epochs use .65
   augmentation, then .25 with no smoothing. Within a phase, seeded uniform
   offsets implement fractional, cycling spelling choices. Broad and Deep
   checkpoints maximize greedy canonical val_256 Exact then bit Morgan;
   Retention R is monitored. The selected EMAs are `broad_best.pt` and
   `best.pt`; the final EMA is also in `latest.pt` under `ema`.
3. [OOF mining](../scripts/m8_2_oof_pairs.py) hashes the full InChIKey
   to two folds. Teachers start from the same Broad winner, train on the
   complementary half for 18 epochs (cooldown 16–18), and use the fixed
   last EMA. **Only Deep is out of fold**: the shared Broad model already
   saw every eligible training pair. Each training prompt has a single
   canonical Beam-16 search. Admit up to two distinct valid, wrong,
   non-protected graphs in LM order, retaining their actual model spellings.
   When fewer are available, attempt one deterministic halogen, chain-length
   or stereocenter edit. No unfinished sequences or non-round-tripping gold
   receive preference labels. A protected candidate is never a negative.
   Use the original [M8-1 tiered reward](../src/t2s/utils/rl_rewards.py),
   including the separate frozen v4 cosine. No truncated posterior is scored.
4. [RPO](../scripts/train_m8_2_rpo.py) initializes the policy and fixed
   reference from the same selected SFT. The stochastic layers are off
   while gradients remain enabled for the policy. Average log probability
   per sequence over emitted tokens through EOS. Let u be the policy-minus-
   reference log ratio on the positive minus that on the negative, and
   Δ = max(.05, reward(gold) − reward(negative)). Minimize
   −(.5 + Δ) log σ(2u) + .30 × positive NLL + .10 × anchor. The optional
   margin shift is zero. Replay batches use standard CE plus .10 × anchor.
   Train three epochs with warm-started EMA capped at .995. Evaluate step
   zero and each half epoch. Maximize val_256 Exact then bit Morgan subject
   to R token NLL ≤ step-zero NLL + .15. Earlier ties, including step zero,
   remain eligible. The resumable RPO checkpoint counts *half epochs*;
   the history gives fractional epochs and optimizer steps.

## Validation and held-out contract

[Evaluation](../scripts/eval_m8_2.py) caches prompt-only search shards and
checks source, ordering, code, weight and cursor hashes before reuse.
Immediately after SFT, the validation-only diagnostic includes normal and
null-bridge greedy/B16, both spelling modes and graph marginalization. Raw
B10 and B16 are independent searches. Beam search uses the length exponent
.6. Graph marginalization sums **raw** probabilities of sampled spellings
per canonical isomer across the two independent B10 roots with equal priors.
The common factor 1/2 cancels for ranking. It is a finite-beam approximation,
not an exhaustive graph likelihood. A length-scaled score variant is a
validation diagnostic only.

The pure track selects one generator and one decoding rule on val_512.
The separate space track ranks canonical B16 by a × normalized LM + frozen
cosine, a ∈ {.0625, .125, .25, .5, 1}. The optional verifier uses frozen M7-2
RDKit v2 coefficients. Neither that ceiling nor Oracle@16 can win production.
Validation Exact count then bit Morgan determine track winners. Seal
`runs/stage8_m8_2/weights.json` and `weights.lock.sha256` **before**
the held-out trace. The paired analysis verifies ordered archived predictions,
not just historical totals. Use two-sided exact McNemar tests and 10,000
paired normalized-caption cluster bootstrap draws. Intervals and p-values
are descriptive across multiple contrasts. `test_previously_seen: true`:
earlier milestones evaluated these populations; this is not a new blind test.

## Commands, recovery and storage

Operate from the Windows repository. Keep TEMP/TMP on E: and add
`.venv\m0`, `src`, `scripts` and the repository to PYTHONPATH. Run
`python -m pytest -q --basetemp="E:\project\T2S-Text2Smiles\.pytest_tmp"`
and immediately remove only that verified temporary directory. The offline
trainers support `--smoke-test --auto-resume`. From WSL:

```bash
bash scripts/a800_job.sh sync
bash scripts/a800_job.sh run m82_suite 'bash scripts/m8_2_run.sh all'
bash scripts/a800_job.sh status m82_suite
# Only after successful held-out completion:
bash scripts/pull_m8_2.sh
(cd /mnt/e/t2s_artifacts/m8_2 && sha256sum -c SHA256SUMS)
```

For the staged launch used here, start `m82_enum`, `m82_sft` and
`m82_pytest` via the same tmux launcher with `HF_HUB_OFFLINE=1`. Start
`m82_suite` with `bash scripts/m8_2_run.sh after-sft` to gate the
remaining stages on all three successful exit files. The Python workers
use architecture-gated BF16/TF32 on A800, not T4. The VM advertises 112
logical CPUs but its CFS quota is 14 cores. Check `$WORK_ROOT/logs/m82_*.exit`
and the matching logs on interruption. Resume an interrupted trainer with
`--auto-resume` or `--resume <latest.pt>`. Atomic rolling states include
optimizer, scheduler, scaler, policy, EMA, epoch, step, config and best
metric. The Broad cursor also includes the partial-batch reduction and RNG.

Resume a sealed evaluation **only with its existing SHA**. Completed reports
reject re-execution. Never delete a lock, change a rule or regenerate a
successful trace to resolve a mismatch. The OOF miner rechecks pairs and
both folds before deleting just the two verified OOF rolling states.
Keep all historical checkpoints: the M8-1 local archive binds best EMAs,
not rolling states. The verified export is restricted to final EMAs, reports,
index manifest and seals under `E:\t2s_artifacts\m8_2`. No datasets,
training pairs, prediction banks or rolling states are transferred.
