# M3 · ChEBI-20 text-to-SMILES, locked test

**Use one Flow draw for the accuracy baseline.** On the 3,273 eligible prompts it
recovered 113 structures exactly versus 45 for the MLP. Best-of-eight cosine
reranking recovered 100. The MLP still had the best character BLEU, edit
distance and FCD. One training seed and one shared test bank do not establish
the significance of small differences.

## Paired test results

| Metric | Eligible MLP | Flow N=1 | Flow N=8 | Full MLP | Flow N=1 | Flow N=8 |
|:---|---:|---:|---:|---:|---:|---:|
| Validity | 100.00% | 99.91% | 99.94% | 99.18% | 99.09% | 99.12% |
| Uniqueness | 95.29% | 99.30% | 99.11% | 95.29% | 99.30% | 99.11% |
| Novelty | 89.48% | 92.55% | 93.12% | 89.48% | 92.55% | 93.12% |
| Exact | 1.37% | 3.45% | 3.06% | 1.36% | 3.42% | 3.03% |
| Exact count | 45 | 113 | 100 | 45 | 113 | 100 |
| BLEU-2 | 0.7135 | 0.6610 | 0.6566 | 0.6602 | 0.6077 | 0.6036 |
| BLEU-4 | 0.6051 | 0.5631 | 0.5586 | 0.5599 | 0.5177 | 0.5135 |
| Levenshtein ↓ | 32.2243 | 32.8656 | 33.2206 | 36.8185 | 37.4545 | 37.8067 |
| MACCS | 0.6356 | 0.6447 | 0.6441 | 0.6304 | 0.6394 | 0.6389 |
| RDK | 0.4375 | 0.4354 | 0.4307 | 0.4340 | 0.4319 | 0.4272 |
| Morgan | 0.3069 | 0.3236 | 0.3185 | 0.3044 | 0.3209 | 0.3159 |
| Latent alignment cosine | 0.9348 | 0.9092 | 0.9275 | 0.9272 | 0.9018 | 0.9199 |
| FCD ↓ | 2.8177 | 3.8455 | 3.8610 | 2.8271 | 3.8412 | 3.8587 |

**Denominators.** Eligible = `test_len256` (3,273). Full = `test_rdkit`
(3,300). One non-SELFIES row and 26 overlength rows get empty predictions.
The same eligible outputs feed both tables. Invalid/empty predictions get
zero exact and zero fingerprint similarity, unlike M1 valid-only FTS (also
stored under `valid_only`). Corpus BLEU uses SMILES characters, clipped
counts, no smoothing; edit distance includes empty predictions. Uniqueness
is distinct valid outputs / valid outputs. Novelty is the fraction of distinct
valid outputs outside all 26,252 canonical train_no_leak strings. FCD uses
valid outputs and all references in each scope. Cosine scores standardized
predicted latents before decoding, including predictions that fail to decode;
the 27 missing latents contribute zero. It is **not** a decoded graph score.

Stage 2 ground-truth retrieval, 3,273-way paired-row R@1/5/10:
text → molecule **63.49 / 89.43 / 93.55%**, molecule → text
**63.21 / 90.31 / 94.07%**. Positive mean cosine .8658. Retrieval
does not measure the ability to sample and decode the referenced molecule.

## Validation decisions, before test

The MLP used MSE + 0.1 × cosine distance. Full validation MSE was recorded
each epoch. At epochs 1 and 10, 20, …, 60, maximize 512-row Morgan minus
full latent MSE, breaking ties by Morgan. Epoch 60 won. On all 3,274 eligible
validation prompts: MSE .43925, exact 1.10%, validity 100%, uniqueness
95.72%, novelty 89.85%, BLEU-2/4 .7151/.6075, edit 32.494, MACCS/RDK/Morgan
.6395/.4367/.3091, cosine .9347, FCD 2.6310.

Flow selection: highest EMA validation Morgan, then exact, on 256 fixed
prompts (32 Heun steps, CFG 2, seed 42). All four checks had 100% validity.

| Epoch | FM | Weighted auxiliary | Exact | Morgan | MACCS | Cosine |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | .29145 | .001226 | 1/256 | .2392 | .5751 | .9053 |
| 50 | .22371 | .001233 | 3/256 | .2795 | .6236 | .9030 |
| **75** | .19391 | .001241 | 2/256 | **.2931** | .6309 | .9017 |
| 78 | .19349 | .001227 | 3/256 | .2917 | .6298 | .9018 |

### Sampler sweep

First 512 eligible validation prompts, identical noise (seed 42000), 40 steps.
Validation FTS follows the existing valid-only helper. Only Euler at 3.0 had
an invalid prediction (1/512). Heun uses 80 field evaluations versus Euler's
40. The score is Morgan + exact; Euler at 2.0 had the highest Morgan alone.

| Solver | CFG | Morgan | Exact | Sum |
|:---|---:|---:|---:|---:|
| heun | 1.5 | 0.3146 | 1.76% | 0.3321 |
| heun | 2.0 | 0.3224 | 2.15% | 0.3439 |
| heun | 2.5 | 0.3201 | 2.34% | 0.3435 |
| heun | 3.0 | 0.3219 | 2.54% | 0.3473 |
| diffusers_euler | 1.5 | 0.3104 | 1.76% | 0.3280 |
| diffusers_euler | 2.0 | 0.3230 | 2.15% | 0.3445 |
| diffusers_euler | 2.5 | 0.3229 | 2.15% | 0.3444 |
| diffusers_euler | 3.0 | 0.3220 | 2.15% | 0.3434 |

Locked **Heun, CFG 3.0, 40 steps**. Evaluate prefixes of one eight-draw bank,
ranking by Stage 2 chemical projection cosine. N=1 was validation-preferred;
N=8 remained the predeclared ablation. Test seeds 73000–73007. No test sweep.
N=8 selected the first candidate in 12.22% of test prompts.

| N | Valid | Exact | Morgan | RDK | MACCS | Cosine |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100.00% | 2.54% | 0.3219 | 0.4226 | 0.6380 | 0.9094 |
| 4 | 100.00% | 1.95% | 0.3215 | 0.4216 | 0.6422 | 0.9240 |
| 8 | 100.00% | 1.95% | 0.3174 | 0.4109 | 0.6398 | 0.9288 |

For N=8, prompt-averaged pairwise 1 − Morgan Tanimoto was **.6829**
(14,329/14,336 valid pairs, 512 prompts). This measures variation, not
semantic correctness. A deterministic MLP repeats one prediction per
prompt. Different cross-prompt uniqueness is not itself evidence of
within-prompt diversity.

## Eight hand-written probes

Live fine-tuned SciBERT, locked Flow, N=8, seeds 99000–99007, greedy EMA
decoder. The prompts were manually written; absence of related structures
from training was not established. All eight outputs parse, but none
satisfies its full description.

| Prompt | Canonical output | Cosine | Structural check |
|:---|:---|---:|:---|
| The molecule is a fluorobenzene with one fluorine atom attached to a benzene ring. | `FCc1ccccc1F` | 0.8818 | Extra fluoromethyl substituent |
| The molecule is a fluoropyridine with fluorine at position 3 of pyridine. | `FC=CC1=CCN=CN1` | 0.9251 | Two ring nitrogens and an extra chain |
| The molecule is an acetyl ester of salicylic acid with a free carboxy group ortho to the acetoxy group. | `CC(=O)OC=CC=CCC(=O)O` | 0.9363 | Ester and acid, but no benzene ring |
| The molecule is an L-alpha-amino acid with a hydroxymethyl side chain. | `C[CH]N[C@H](CO)CC(=O)O` | 0.9348 | Hydroxymethyl present; wrong backbone, radical |
| The molecule is a beta-lactam consisting of a saturated four-membered cyclic amide without substituents. | `O=C1NCCON1` | 0.9039 | Six-membered, not four-membered |
| The molecule is a methyl beta-D-glucoside formed by replacing the anomeric hydroxy group with methoxy. | `CO[CH]O[C@H](CO)[C@@H]1O[C@H](CO)[C@H](O)[C@H]1O` | 0.9509 | Five-membered ring, additional radical fragment in the chain |
| The molecule is a trimethylxanthine with methyl groups at N-1, N-3 and N-7. | `CC(CN)C(=O)C1(C)CNC(=O)N1` | 0.9233 | Not a fused xanthine core |
| The molecule is a straight-chain saturated fatty acid containing sixteen carbon atoms. | `CCCCCCCCCCCCCCCCCCCC=O` | 0.9113 | C20 aldehyde, not a C16 acid |

### Linear interpolation of standardized winning latents (probes 1 → 8)

| α | Canonical output | Morgan to first | To last | To previous |
|---:|:---|---:|---:|---:|
| 0.00 | `FCc1ccccc1F` | 1.0000 | 0.0313 | — |
| 0.25 | `Fc1cccc2c1C(F)CCC2` | 0.2286 | 0.0000 | 0.2286 |
| 0.50 | `CCC=CCCC=C1CCC=C(C)C1` | 0.0682 | 0.1220 | 0.0769 |
| 0.75 | `CCCCCCCCCCCCCCCCCCCC=O` | 0.0313 | 1.0000 | 0.1220 |
| 1.00 | `CCCCCCCCCCCCCCCCCCCC=O` | 0.0313 | 1.0000 | 1.0000 |

All five parse, but the path is **not smooth**. Similarity to the final
output initially drops to zero, adjacent similarities reach .0769, and the
last two decodes are identical.

## M4 priorities

1. **Reranking loses available matches.** In validation, 51/512 banks
   contained an exact match but the projector picked only 10. Its Morgan
   improved on the first draw for 193 prompts and worsened for 210. A
   reference-aware oracle would average .4640 Morgan, not a deployable score.
   On eligible test, cosine rose .9092 → .9275 but 13 net exact matches
   were lost. Evaluate decoded-graph re-encoding, explicit prompt attribute
   checks and a learned ranker trained on out-of-fold training candidates.
   Do not simply increase N.
2. **Measure ring, substituent, length and stereochemistry errors.** The
   largest reranking loss was in the middle heavy-atom bin. Validate
   topology and functional-group supervision here before increasing model
   width. The radical examples show that SELFIES validity is insufficient.
3. **Retain the MLP distribution baseline.** Flow improved Morgan by .0166,
   but RDK fell .0021 and FCD rose 1.0278. Compare lower guidance and
   conditioning/auxiliary ablations on validation with several seeds. This
   comparison changes capacity, token access, loss and sampling together;
   it cannot isolate the causal effect of flow matching. Do not tune on
   this test set or reuse it as an unseen M4 holdout.

| Eligible reference heavy atoms | Rows | MLP exact / Morgan | Flow N=1 | Flow N=8 |
|:---|---:|---:|---:|---:|
| 1-15 | 798 | 29 / 0.3291 | 53 / 0.3627 | 62 / 0.3652 |
| 16-30 | 1305 | 7 / 0.2765 | 29 / 0.2788 | 12 / 0.2694 |
| 31+ | 1170 | 9 / 0.3258 | 31 / 0.3468 | 26 / 0.3415 |

## Execution and recovery

- Colab Tesla T4, Python 3.13.18, native torch 2.14.1+cu130 and transformers
  5.24.1, timm 1.0.32, diffusers 0.43.0, fcd_torch 1.0.7. See the
  [runbook](../README.md#m3-cached-priors-and-one-locked-evaluation).
- Both priors consumed 26,015 eligible cached train_no_leak examples from
  the M2 split. No SciBERT or decoder in optimizer steps. Flow used 203
  full 128-row batches per shuffled epoch. Encoder checksums match
  [M2](M2_RESULTS.md). Validation and test checks rejected train InChIKey
  overlap. The M2 manifest hash was `6331fac3c0d666770837067c4ed8618961414a5e7cba01c2d6f2d698f55686e0`.
- MLP: 2,631,936 parameters, 60 epochs, 6,120 updates, no skips, 159.6 s.
  Flow: 39,184,152 parameters, ~38 s per training epoch. The 55-minute
  budget shortened 150 planned epochs to 78 (3,149.9 s including checks,
  excluding a separate sweep and test); 15,831 updates, one AMP skip in
  each of epochs 60, 70, 78. The selected EMA was **epoch 75**, not 78.
- Windows: 17 smoke tests and 29 full tests passed. Colab: 29 passed,
  including the actual diffusers scheduler. Both pulled state dicts loaded
  strictly on CPU with finite parameters. Dashboard views m3a and m3b show
  eligible MLP and Flow N=8 respectively. For N=1 use the full report.
- `$WORK_ROOT/runs/stage3_eval/metrics.json` is mirrored to
  `E:\t2s_artifacts\m3` with only inference weights; no test records or
  shards were pulled. Resume files and the held-out prediction trace stay
  on ephemeral Colab. For the original sources without changing the current
  worktree: `git worktree add --detach ../t2s-pre-m3 4e32262`.

| File | SHA-256 |
|---|---|
| mlp_best.pt | `b3f2738fdad62f2784e41da41f0d60f451c19b3e967c9d2d48084f4fdc470649` |
| flow_best.pt | `e15bd2bac28ed01c2fae0695573f940a4da199497bcec001c264afcc0681be51` |
| metrics.json | `d98b0559bf7c01f4dbfa9c82af159b4a9bbf33a99c5ff9bd4f20357625858eb3` |
