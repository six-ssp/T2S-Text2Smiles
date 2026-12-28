# M1-v2: Stage 1 reconstruction on ChEBI-20

**2,849/3,274 exact reconstructions (87.02%)**, up from 1,387 (42.36%).
The exact, Morgan, validity, cosine and finite-training checks passed.
Raw posterior standard deviation did not: **4.9143** vs the 0.5-2.0 interval.
The 90% stretch goal was not met.

## Greedy decoding from the posterior mean

Fixed seed 42. Length is canonical SELFIES token count excluding BOS/EOS.
The 512 training rows are sampled without replacement from the same 26,015
length-eligible rows. Exact match compares canonical isomeric SMILES. FTS is
averaged over valid predictions (Morgan radius 2, 2048 bits).

| Split | N | v1 exact | v2 exact | v1 Morgan | v2 Morgan |
|---|---:|---:|---:|---:|---:|
| Train sample | 512 | 88.867188% | 94.726562% | 0.96946069 | 0.98256603 |
| Validation <=254 | 3274 | 42.364081% | 87.018937% | 0.71726834 | 0.94139061 |
| All validation | 3301 | 42.017570% | 86.307180% | 0.71726834 | 0.94139061 |
| <=40 | 1640 | 57.926829% | 96.036585% | 0.76999384 | 0.97403574 |
| 41-80 | 1151 | 30.408341% | 92.875760% | 0.66912445 | 0.96774626 |
| 81-120 | 342 | 24.269006% | 55.263158% | 0.72162001 | 0.85113958 |
| 121-254 | 141 | 2.836879% | 11.347518% | 0.48645646 | 0.56545084 |

Of 425 eligible failures, 278 (65.4%) have more than 80 tokens. The 27 overlength
rows count as invalid and inexact in all-validation metrics. Five sampled failure
pairs are in the local v2 metrics, not tracked in Git.

| Metric | v1 eligible | v2 eligible | v1 all | v2 all |
|---|---:|---:|---:|---:|
| validity | 1.000000 | 1.000000 | 0.991821 | 0.991821 |
| uniqueness | 0.982896 | 0.996640 | 0.982896 | 0.996640 |
| novelty | 0.855500 | 0.982531 | 0.855500 | 0.982531 |
| maccs_fts | 0.884803 | 0.980430 | 0.884803 | 0.980430 |
| rdk_fts | 0.791911 | 0.964263 | 0.791911 | 0.964263 |
| bleu2 | 0.875636 | 0.960789 | 0.801476 | 0.883038 |
| bleu4 | 0.828771 | 0.944381 | 0.758581 | 0.867957 |
| levenshtein | 14.618815 | 5.777947 | 20.421993 | 11.653438 |
| fcd | N/A | N/A | N/A | N/A |

Novelty is relative to distinct training molecules (v2: training union; the
ChEBI-only result was identical). FCD was unavailable. Text retrieval is not
defined for this Stage 1 reconstruction task.

## Latent and augmentation diagnostics

| Metric | v1 | v2 |
|---|---:|---:|
| mu_mean | -0.01388103 | 0.9834543 |
| mu_std | 0.4040768 | 4.914336 |
| kl_raw | 2.582964 | 16.26342 |
| active_dims | 510 | 768 |
| mean_cosine (500 pairs) | 0.9453226 | 0.9457237 |
| mean_l2 (500 pairs) | 2.896403 | 45.19594 |
| logvar at lower bound | 1,675,925 / 1,676,288 (-6) | 73,810 / 2,514,432 (-12) |
| AMP skipped updates | 6 | 0 |

The lower clamp was nearly, not completely, saturated in v1. Evaluation
does not add posterior noise. Cosine distance removes the direct incentive
to reduce both norms, but neither fixes their scale nor guarantees a small
Euclidean distance. The paired probe uses the same seed and eligibility rule;
the vocabulary changed, so the eligible pairs can differ. This is a combined
intervention, not a causal ablation.

## Run record

- Colab Tesla T4, FP16 AMP. The first epoch took 271.95 s. Phase A switched
  from 110,000 to 80,000 unlabeled examples and 12 total epochs, plus 2 x
  26,015 ChEBI rows per epoch. Phase B ran all 25 epochs. Total training
  loop time: 4,373 s; roughly 76 minutes including tests, startup and evaluation.
- Selected 60,000 [PubChemSTM](https://huggingface.co/datasets/chao1224/MoleculeSTM/blob/main/PubChemSTM_data/raw/CID2SMILES.csv)
  and 50,000 [ZINC](https://github.com/aspuru-guzik-group/chemical_vae/blob/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv)
  molecules, retaining all 57,850 eligible long rows before budget reduction.
  Zero unlabeled InChIKey overlap with train_no_leak, val or test_rdkit.
  The training-only 370-token vocabulary reduced OOV rows from 14 to 13
  (validation) and 13 to 11 (3,299 SELFIES-convertible test rows).
- The Phase A EMA at epoch 12 scored 89.0625% / 0.948958 on the fixed quick
  validation set. The highest Phase B score was 87.3047% / 0.939201 at epoch 5;
  it fell to 84.5703% / 0.923200 at epoch 25. The reported full evaluation uses
  **Phase B epoch 5**, not the Phase A quick result. Fine-tuning did not
  improve the quick metric. No full Phase A evaluation is implied.
- Source, resume and pull commands: [README](../README.md#m1-v2-canonical-selfies-reconstruction).
  Original and new artifacts are separate. To inspect or restore the v1 source
  use base commit d473276 in a separate worktree; do not reuse v2 token IDs.

- v1 best.pt SHA-256: `c9ca05027e71274a124737354b4390e829d95b99fb955f714172b9046f1846b9`
- v2 best.pt SHA-256: `6a0fa5ce1f9d23a8b3138bb490e7abb4c660009a38bb40d309154218d79d9dec`
