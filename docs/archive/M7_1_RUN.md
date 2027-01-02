# M7-1 · A800, validation only

The unit of exclusion is the **entire InChIKey**, not the first block. ChEBI
RDKit test and the 583 selected PCDes rows supply only deny identities. No
benchmark test prompts, reference rankings, verifier fitting or test
predictions are part of this procedure. The M6 retention subset is a
diagnostic, never a selection signal. Neither the 512-prompt validation grid
nor its oracle estimates performance on a new test set.

## Inputs and audit

The production manifest has SHA-256
`b009e79d3a02d3d3fc06ca845a55a495135049c425eae3921aa140a1783b635c`.
The four mirror files are revision-, size- and SHA-pinned in
[the fetcher](../scripts/m7_sources.py). Only data files are fetched.

| Input | Revision or seal | Use |
|:--|:--|:--|
| [MoleculeSTM CID table](https://huggingface.co/datasets/chao1224/MoleculeSTM/tree/ff2de71fa6bb0533d5e740db6d88a0442a0d38e8) | `ff2de71fa6bb0533d5e740db6d88a0442a0d38e8` | M5's 431-page PubChem join, plus 47,434 unlabeled additions |
| [PubChemSFT](https://huggingface.co/datasets/IDEA-AI4S/PubChemSFT/tree/3f6681c92643a9e7db15df83651d485976f98bee) | `3f6681c92643a9e7db15df83651d485976f98bee` | Unsplit `all_clean.json`: description text only, not prompts or pickle files |
| [Mol-Instructions](https://huggingface.co/datasets/zjunlp/Mol-Instructions/tree/66da41958866dfce072595017aaf460bb290c19b) | `66da41958866dfce072595017aaf460bb290c19b` | 297,319 train records, description-guided design only |
| [ZINC-250k](https://huggingface.co/datasets/bisectgroup/ZINC_250k/tree/e8e1faf128cdc9d19f97db67e667c5a532b1a3a7) | `e8e1faf128cdc9d19f97db67e667c5a532b1a3a7` | 72,566 unlabeled additions |
| [BiomedBERT abstracts + full text](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext/tree/e1354b7a3a09615f6aba48dfad4b7a613eef7062) | `e1354b7a3a09615f6aba48dfad4b7a613eef7062` | Base LM; mirror weight SHA-256 `ad7bbb66376cfd6b2db3447192b034efe016337cbef135c35c411fd61b13c193` |

The M5 pool SHA-256 was `0282df7af0a3707794413bd2dabf7f96b6121ad0f41e95fe927d4644b1472816`.
Keep all 119,744 non-R identities. Added keys before the quality cap:
195,126 PubChemSFT, then 11,528 Mol-Instructions. Select the richest caption
per key and retain the best additional identities to a total of 280,000
(326,398 passed). **Final caption origins**: 82,764 PubChemSTM, 100,792
PubChemSFT and 96,444 Mol-Instructions. They differ from first-seen key
counts because captions can be replaced. Source-specific synthetic row IDs
are not PubChem CIDs. There are 63,719 repeated normalized descriptions
beyond the first occurrence. Training masks conflicting identical captions
rather than claiming 511 independent negatives for every query.

Both external pools (280,000 pairs and 400,000 unique VAE examples) have
zero keys in common with each of training, validation, RDKit test, PCDes
and R. The four held-out sets have 3,294 / 3,295 / 583 / 256 unique keys,
7,423 in union. This is not a scaffold or pretraining-exposure guarantee.
Only the 26,252 ChEBI train rows and the unlabeled pool fit the 765-entry
SELFIES vocabulary. Validation OOV: six tokens on six of 3,274 eligible
rows; no validation token is added. Training and normalization use 26,015
length-eligible ChEBI rows. Normalization uses canonical inputs exactly once.

## Run and recover

Use the repository root in WSL. Run offline tests first. Start the three
jobs below one at a time, checking for exit 0 on each of the first two
before proceeding. Never sync a different trainer mid-run.

```bash
bash scripts/a800_job.sh sync
bash scripts/a800_job.sh run m7_backbone 'python scripts/m7_backbone.py'
bash scripts/a800_job.sh status m7_backbone
bash scripts/a800_job.sh run m7_corpus 'python scripts/prepare_m7_corpus.py --workers 64'
bash scripts/a800_job.sh status m7_corpus
bash scripts/a800_job.sh run m7_pipeline 'bash scripts/m7_1_run.sh'
bash scripts/a800_job.sh status m7_pipeline
```

The launcher serializes stages inside A800 tmux. Reuse the pipeline command
after an interrupted job has actually exited. VAE resumes at epoch
boundaries, alignment and hybrid also checkpoint broad-stage progress.
Completed stages use source-checked best weights. Never bypass a mismatched
digest by deleting the lock. For the dashboard use the existing loopback
service with `--remote-host a800 --poll-interval 15 --write-snapshot`;
restart after changes to `dashboard_server.py`.

Keep a separate local WSL terminal or tmux session alive:

```bash
bash scripts/watch_m7.sh --prune-latest
# Or after the complete run:
bash scripts/pull_m7.sh all --prune-latest
(cd /mnt/e/t2s_artifacts/m7_1 && sha256sum -c SHA256SUMS)
```

The optional prune flag only removes the matching rolling optimizer after
a successful stage, local file hash check, metrics/weights agreement and
fresh remote check under lock. Without it nothing is removed. The A800
keeps both broad selections, final weights, corpus, pooled features and
both validation banks. A pruned optimizer cannot be recreated from a best
EMA; the latter is for inference or new training, not exact continuation.
If an immutable best file is lost, restore that single verified artifact to
its original path on the same corpus and code revision. Never overwrite a
mismatched checkpoint or use an M1–M6 path. No dataset goes to Windows.

## Selection and comparison

- VAE: 400,000 + 3 × 26,015 = 478,045 examples per epoch. Select the EMA
  by exact, then Morgan on the first 512 eligible validation rows; score
  the winner once on all 3,274. The existing Perceiver supports the larger
  dimensions without changing the state layout for old runs.
- Alignment: 332,030 examples per broad epoch and 26,015 per hard epoch,
  batch 512 except the unpadded tail. Hard starts from the best broad
  tower. Maximize the mean of both full-pool recalls at 1, then at 5.
  Only pooled FP16 vectors are exported; replay includes a byte comparison.
- MLP: select among saved candidates using Morgan on 512 minus MSE on
  3,274, without a language model or chemical decoder in the training loop.
- Hybrid: 306,015 broad and 30,606 deep examples per epoch. Separate broad
  and deep EMA/optimizer states; gradient updates include all twelve
  transformer blocks and embeddings. Rank deep EMAs by exact then Morgan
  on 256. Remove smoothing at deep epoch 35. Record but do not optimize R.
- Evaluation: first 512 eligible validation prompts only. Independent
  incremental searches of widths 10 and 16 at length exponent .6. Prefix-8
  recomputes consensus on B10 positions 1–8. Compare raw LM, fixed
  .25 LM + cosine + .10 consensus, and the full b = 0/.10/.25 sweep.
  Oracle columns are separate upper bounds, not predictions. Sparse-count
  Morgan and InChI are compatibility measures, not replacements for the
  original 2,048-bit Morgan and isomeric exact.
