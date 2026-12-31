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

### Source identity

The staged launch began before the implementation commit was recorded.
The SFT tmux wrapper therefore exported `T2S_REVISION=9af0b03`, whereas
the downstream suite exported `0336d18`. The former is a launcher label,
not a reproducible checkout of M8-2. The four files hashed in the running
SFT report match [the implementation commit](https://github.com/six-ssp/T2S-Text2Smiles/commit/0336d189e360c78b95ded6860d08c3d96b48de26):

| SFT dependency | SHA-256 |
|:--|:--|
| `src/t2s/models/dual_space_generator.py` | `b19bfcf81fc5ee4b37ec84fd0f23f57607384df45f47430ec65e722718bb0e88` |
| `src/t2s/models/hybrid_decoder.py` | `560e26f9933503558272e1167a98100dd9b602a02de2c9390363346bef0d7aa8` |
| `scripts/train_m8_2.py` | `2081e56038928770da79c2321f30b758945f14f72069d8a0f9f705a05a2b8797` |
| `configs/m8_2.yaml` | `83d9ba4d6bee2a1b3cae7d785df96a8c9dd2feb54837477171e7e3edce24906a` |

### Reproduction on a fresh workspace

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
remaining stages on all three successful exit files. The gated sequence
is `m82_diagnostic` → `m82_oof` → `m82_rpo` → `m82_lock` → `m82_final`.
The wrapper supplies the exact digest written by the lock to `--final`.
The Python workers
use architecture-gated BF16/TF32 on A800, not T4. The VM advertises 112
logical CPUs but its CFS quota is 14 cores. Check `$WORK_ROOT/logs/m82_*.exit`
and the matching logs on interruption. Resume an interrupted trainer with
`--auto-resume` or `--resume <latest.pt>`. Atomic rolling states include
optimizer, scheduler, scaler, policy, EMA, epoch, step, config and best
metric. The Broad cursor also includes the partial-batch reduction and RNG.

An SSH disconnect is **not** a failed run. Reconnect and check tmux, the
exit files and live steps before taking any recovery action. The 15 GiB
free-space floor excludes transient writes: allow 19 GiB before a new best
or an RPO evaluation, 18 GiB before a rolling save and 17 GiB before
evaluation decoding.

Resume a sealed evaluation **only with its existing SHA**. Completed reports
reject re-execution. Never delete a lock, change a rule or regenerate a
successful trace to resolve a mismatch. The OOF miner rechecks pairs and
both folds before deleting just the two verified OOF rolling states.
Keep all historical checkpoints: the M8-1 local archive binds best EMAs,
not rolling states. The verified export is restricted to final EMAs, reports,
index manifest and seals under `E:\t2s_artifacts\m8_2`. No datasets,
training pairs, prediction banks or rolling states are transferred.

## A800 run record · 31 December 2026

### Recovery and selection

The first SFT session ended during Broad epoch 8. SSH access returned
with no tmux server, no training or suite processes, an idle A800 and
both locks free. The stale exit files still said `running`. The interrupted
logs and metrics were copied to `logs/pre_resume_18344/` on the A800 and
hash-checked before resuming. The saved source matched the running report,
and the Broad leader matched its recorded digest. Both resumed wrappers
used `0336d18`. SFT restored step **18,344** (batch 1,600 of epoch 8);
the last log had reached 18,944. Replaying 600 steps did not add updates
to the training schedule. Across six common log points the absolute
difference in cumulative mean loss was at most 0.000011; this was not a
bit-identical replay. The suite waited for SFT and reused the completed
enumeration and tests.

The table shows all validation checks. Exact is a count out of 256;
Morgan is bit similarity. Validation and retention (R) NLL are token
averages. The last four columns are training summaries, not validation
scores: SFT epochs or RPO half epochs, excluding the separate RPO replay
losses. CE uses label smoothing until Deep epoch 35; the drop in CE
during cooldown is not a like-for-like improvement. RPO CE denotes
positive sequence NLL. A dash indicates a metric not collected.

| Phase | Epoch | Step | Exact | Morgan | Val NLL | R NLL | CE | Anchor | Bridge cosine | Preference |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Broad | 2 | 4,784 | 11 | 0.42339 | 0.38663 | 0.48012 | 1.13954 | 0.48503 | 0.80419 | — |
| Broad | 5 | 11,960 | 25 | 0.52573 | 0.29998 | 0.37169 | 0.97429 | 0.42992 | 0.84364 | — |
| Broad | 8 | 19,136 | 38 | 0.59365 | 0.26257 | 0.31964 | 0.88508 | 0.39905 | 0.86550 | — |
| Broad | 10 | 23,920 | 48 | 0.60271 | 0.25339 | 0.30425 | 0.85420 | 0.38909 | 0.87255 | — |
| Deep | 1 | 24,161 | 49 | 0.60249 | 0.25283 | — | 0.77668 | 0.30481 | 0.94727 | — |
| Deep | 5 | 25,125 | 55 | 0.62441 | 0.24166 | — | 0.77544 | 0.30682 | 0.94427 | — |
| Deep | 10 | 26,330 | 54 | 0.63744 | 0.23180 | 0.31858 | 0.75356 | 0.28987 | 0.95111 | — |
| Deep | 15 | 27,535 | 67 | 0.64203 | 0.23188 | — | 0.73007 | 0.27936 | 0.95466 | — |
| Deep | 20 | 28,740 | 71 | 0.66303 | 0.23122 | 0.33085 | 0.70411 | 0.26840 | 0.95941 | — |
| Deep | 25 | 29,945 | 72 | 0.66396 | 0.23467 | — | 0.68397 | 0.25971 | 0.96265 | — |
| Deep | 30 | 31,150 | 69 | 0.66727 | 0.24207 | 0.33088 | 0.67397 | 0.25379 | 0.96486 | — |
| Deep | 34 | 32,114 | 73 | 0.66666 | 0.24747 | 0.33106 | 0.66704 | 0.25011 | 0.96632 | — |
| Deep | 37 | 32,837 | 72 | 0.66812 | 0.23340 | — | 0.18688 | 0.24944 | 0.96673 | — |
| Deep | 40 | 33,560 | 75 | 0.68271 | 0.23672 | 0.30812 | 0.18294 | 0.24827 | 0.96723 | — |
| RPO | 0 | 0 | 75 | 0.68271 | 0.23672 | 0.30812 | — | — | — | — |
| RPO | 0.5 | 481 | 53 | 0.54131 | 0.59470 | 0.33120 | 0.08999 | 0.22124 | 0.97515 | 0.47840 |
| RPO | 1 | 963 | 49 | 0.53030 | 0.70871 | 0.32539 | 0.12272 | 0.22073 | 0.97458 | 0.32350 |
| RPO | 1.5 | 1,444 | 47 | 0.52732 | 0.79500 | 0.32284 | 0.10813 | 0.21987 | 0.97486 | 0.22174 |
| RPO | 2 | 1,926 | 52 | 0.53502 | 0.84383 | 0.32171 | 0.10284 | 0.21908 | 0.97586 | 0.20535 |
| RPO | 2.5 | 2,407 | 55 | 0.53478 | 0.90570 | 0.32139 | 0.08416 | 0.22028 | 0.97549 | 0.15890 |
| RPO | 3 | 2,889 | 56 | 0.53569 | 0.92965 | 0.32054 | 0.08033 | 0.21591 | 0.97636 | 0.15115 |

Broad epoch **10** and Deep epoch **40** won their respective comparisons.
Deep used 4,619 external prompts per epoch, and RPO used 9,235 per epoch.
The selected SFT reached 75/256. All six post-update RPO checkpoints
satisfied the R NLL limit of 0.45812, but the best of them reached only
56/256. The preference loss decreased while validation NLL rose from
0.23672 to 0.92965. The R guard did not detect this loss of ChEBI
accuracy. **Step zero was selected on Exact, not forced by the guard.**
Consequently the sealed RPO column is the initialization, not a test
score for any preference-updated model.

### Deep-only cross-fitting

| Held fold | Update prompts | Steps | Held prompts | Two pairs | One pair | No pairs | Pairs |
|:--|--:|--:|--:|--:|--:|--:|--:|
| A | 12,995 | 2,160 | 13,179 | 13,172 | 7 | 0 | 26,351 |
| B | 13,179 | 2,196 | 12,995 | 12,989 | 5 | 1 | 25,983 |

Of the 52,334 pairs, 52,307 (99.9484%) used a wrong OOF beam. The
remaining 27 arose from 25 stereo edits, one element change and one
chain edit. Mean negative reward was 0.493967; mean floored margin
was 0.470217. Both folds reported zero train–held identity overlap
in Deep and zero protected overlap in the accepted pairs. The miner
verified pair SHA-256
`7ae99de9a36f96a393e10694ee0a05595f064f30c3b61a174e7cc1c4bfa65871`
and the fold evidence before pruning just the two OOF rolling states.
The pair file and search banks were not exported.

### Validation seal

The post-SFT diagnostic SHA-256 was
`3d367ef73619c7b53a425eeedd9fa903df65730640b45ff79077019fb6ee6edb`;
the validation report SHA-256 was
`a400f11436cf29a02d3d7976db119c4c5bb8d08b63422a7b95b6f7379237db63`.
At 09:23:42 UTC the suite sealed `weights.json` as
`d209de2be316d2ba3279392b94dc0d2da8ad594b345f2398d7e4244277747514`.
It passed that digest to the single final invocation at 09:23:45 UTC.
SFT canonical B10 won the pure track on Morgan after tying B16 on
Exact. Space used 0.25 × normalized LM + 1 × v4 cosine. The separate
RDKit rule reused those coefficients and a verifier weight of 0.05
with zero consensus weight. The 192 hits recorded inside the inherited
verifier rule describe M7-2, not M8-2: the latter scored 186/512.

### Completed evaluation and independent checks

The staged enumeration, initial tests, resumed SFT, diagnostic, OOF,
RPO, validation lock, final evaluation and suite wrapper all exited 0.
There was one invocation of `--final`. The scoring loop took 3,694.95 s
excluding startup. The [metric tables](M8_2_METRICS.md) use both
ChEBI denominators from the same trace and both PCDes denominators
from a second trace; the eight probes have their own trace.

- `bash scripts/pull_m8_2.sh` exited 0. Both remote inventories matched,
  and a separate local `sha256sum -c SHA256SUMS` verified **25/25** files.
  The [file digests](M8_2_METRICS.md#verified-files) include both EMA
  exports, the training reports, validation lock and evaluation reports.
  No additional pruning was necessary: the A800 volume had **22.09 GiB**
  free after the regression run. The historical archives were untouched.
- Loading both exports on CPU with `weights_only=True` confirmed the
  same 409 model-state keys and equal dtypes and values for all
  153,539,101 entries. The files have different hashes because their
  checkpoint metadata differ (SFT step 33,560 versus RPO step 0).
- Every one of the 238 paired hit differences equaled rescues minus
  regressions. Recomputing the two-sided binomial p-values from the
  discordant counts with SciPy agreed within 2 × 10⁻¹⁵.
- Final regressions: **282 passed on Windows** (128.25 s; dedicated
  `.pytest_tmp` removed) and **282 on A800** (80.44 s). The dashboard
  loader read all 50 SFT, 18 + 18 fold and seven RPO history entries
  and all 18 validation rows without errors. A Node rendering check
  using the pulled reports verified the Simplified Chinese labels,
  step-zero notice and three locked tracks without starting another
  server or stopping the existing one.

To check an archive again, use the checksum command above, not a new
evaluation. A Git revert of the reporting commit restores the previous
dashboard and documentation without changing any checkpoint or seal.
