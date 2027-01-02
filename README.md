# T2S (Text-to-SMILES)

**Dual-Space Text-to-Molecule Generation with Zero-Leakage Scientific Alignment and Neuro-Symbolic Verification**

T2S translates a scientific description into a molecular structure. It learns a continuous molecular representation, aligns it with biomedical text, and generates candidate structures as SELFIES. A cross-encoder then ranks their canonical isomeric SMILES, optionally using RDKit descriptors computed from each candidate.

The only pretrained text backbone is **BiomedBERT-large**. Training uses no MolT5 or BioT5 teacher supervision. We check molecular identity across training and protected splits, including **zero full InChIKey overlap** with the corresponding test targets. This is a corpus audit, not a claim about language-model pretraining or prior benchmark use.

[Architecture](docs/ARCHITECTURE.md) · [Benchmark tables and audits](docs/BENCHMARKS.md) · [Reproduction guide](docs/REPRODUCIBILITY.md)

## Four-stage mainline

```mermaid
flowchart LR
    A["1 · Molecular latent autoencoder<br/>64 × 32 posterior"] --> B["2 · Bidirectional alignment<br/>text ↔ molecule"]
    B --> C["3 · Dual-space generator<br/>text tokens + chemical slots"]
    A -->|decoder initialization| C
    C -->|16 candidates| D["4 · Neuro-symbolic verification<br/>SMILES + RDKit features"]
    B -->|alignment cosine| D
    D --> E["Ranked SMILES"]
```

The shared generator is pretrained on a broad corpus. ChEBI-20 and PCDes then use **separate** supervised refinements from that checkpoint. The PCDes branch never initializes from the ChEBI-20 refinement.

## Main results

The [single-backbone comparison](docs/UNIFIED_BACKBONE.md) shares one frozen generator encoder across all three roles. With a learned gate the text subsystem contains **357,720,230** parameters instead of **1,011,979,266** (−64.65%, including task heads). Counting the generator and molecular autoencoder as well, the reduction is **55.08%**.

| Official panel | Independent neuro | U-Grid | U-Gate |
| :-- | --: | --: | --: |
| ChEBI-20 3300 | 1791 (54.27%) | 1770 (53.64%) | 1750 (53.03%) |
| PCDes 3000 | 934 (31.13%) | 956 (31.87%) | 972 (32.40%) |

Grid minus independent (95% paired cluster interval, percentage points): ChEBI-20 −0.636 [−1.424, +0.152], PCDes +0.733 [−0.033, +1.503]. Neither establishes non-inferiority. Gate minus grid: −0.606 [−1.030, −0.182] on ChEBI-20 and +0.533 [−0.067, +1.136] on PCDes. The learned policy did not consistently improve ranking.

See the [paired tests](docs/BENCHMARKS.md#shared-encoder-comparison). Tables 1 and 2 below describe the independent system.

Each row uses a policy fixed on validation. **Strict Exact** compares RDKit canonical isomeric SMILES. InChI agreement is a separate compatibility measure. Rows with a verifier include latent alignment and use the same candidate bank as the alignment row.

### Table 1 · ChEBI-20 molecule generation

The historical subset contains 3,273 targets of length ≤256 SELFIES tokens. The full official test contains 3,300 prompts. Both columns come from the same decoding run.

| Ranking rule | Strict · 3,273 | Strict · 3,300 | InChI · 3,273 | InChI · 3,300 |
|:--|--:|--:|--:|--:|
| Pure generator, beam 16 | 49.56% | 49.15% | 49.98% | 49.58% |
| + Latent alignment | 51.05% | 50.64% | 51.54% | 51.12% |
| + SMILES-only verifier | 51.94% | 51.52% | 52.43% | 52.00% |
| **+ RDKit neuro-symbolic verifier** | **54.72%** | **54.27%** | **55.24%** | **54.79%** |

| RDKit verifier | BLEU-4 | MACCS | RDK | Bit Morgan | FCD ↓ | Validity | Oracle@16 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| ≤256 | 0.9025 | 0.9454 | 0.8954 | 0.8384 | 0.1814 | 100% | 71.83% |
| Full | 0.8910 | 0.9453 | 0.8954 | 0.8376 | 0.1814 | 100% | 71.24% |

Oracle@16 measures whether the reference occurs anywhere in the beam. It is not top-one accuracy. All 27 additional prompts were decoded, with no additional exact hits.

**Published ChEBI-20 results for context.** These are the authors’ reported scores, not rescored predictions. Split filtering, supervision and identity rules vary. In particular, the [MolT5 evaluator](https://github.com/blender-nlp/MolT5/blob/main/evaluation/mol_translation_metrics.py) and [LDMol evaluator](https://github.com/jinhojsk515/LDMol/blob/main/metrics.py) compare InChI rather than canonical isomeric SMILES.

| Model | Reported Exact / Match | Setting |
|:--|--:|:--|
| [MolT5-L](https://aclanthology.org/2022.emnlp-main.26.pdf) | 31.1% | Large, SMILES |
| [Text+Chem T5](https://proceedings.mlr.press/v202/christofidellis23a/christofidellis23a.pdf) | 32.2% | Augmented base, multitask |
| [Atomas](https://arxiv.org/pdf/2404.16880) | 34.3% | Base, global and local alignment |
| [MolBridge-Gen](https://aclanthology.org/2025.emnlp-main.1197.pdf) | 35.8% | Base, phrase–substructure pairs |
| [BioT5](https://aclanthology.org/2023.emnlp-main.70.pdf) | 41.3% | SELFIES |
| [BioT5+](https://arxiv.org/pdf/2402.17810) | 52.2% | Multitask, SELFIES and systematic names |
| [LDMol](https://arxiv.org/pdf/2405.17829) | 53.0% | Latent diffusion |

### Table 2A · PCDes bidirectional retrieval

Recall@1 / 5 / 10 (%), with **0% test-molecule overlap** in audited training data. Each panel is ranked independently. Both encoders use 384 text positions.

| Panel | Supervision | Text → molecule | Molecule → text |
|:--|:--|--:|--:|
| 2,998 non-wildcard | Zero-shot | 60.24 / 77.65 / 81.69 | 58.87 / 77.85 / 82.02 |
| 2,998 non-wildcard | Supervised | **63.98 / 82.45 / 86.29** | **60.77 / 82.72 / 86.62** |
| 3,000 official | Zero-shot | 60.20 / 77.60 / 81.63 | 58.83 / 77.80 / 81.97 |
| 3,000 official | Supervised | 63.93 / 82.40 / 86.23 | 60.73 / 82.67 / 86.57 |
| 570 matched | Zero-shot | 45.96 / 68.77 / 75.26 | 46.32 / 70.18 / 76.49 |
| 570 matched | Supervised | 55.61 / 78.60 / 83.33 | 54.91 / 77.89 / 85.26 |

### Table 2B · PCDes supervised generation

Primary panel: 2,998 non-wildcard rows, including one unsanitizable reference scored as a miss. Test-molecule overlap is 0%. Validity is 99.97% across rows; canonical beam coverage is **47.90% Oracle@16**.

| Ranking rule | Strict Exact | InChI | Bit Morgan | FCD ↓ |
|:--|--:|--:|--:|--:|
| Raw beam 16 | 30.69% | 31.15% | 0.6291 | 0.5627 |
| Two-root generator | 31.05% | 31.55% | 0.6299 | 0.5831 |
| + Latent alignment | 31.15% | 31.75% | 0.6379 | **0.4765** |
| + SMILES-only verifier | **31.49%** | **32.05%** | **0.6413** | 0.5073 |
| + RDKit verifier | 31.15% | 31.75% | 0.6377 | 0.4773 |

Alignment led on validation. The SMILES-only verifier had the highest observed test Exact, but its difference from RDKit was not significant in the paired test. We did not reselect a policy on test.

**Why filter across benchmarks?** Before filtering, 2,364 of 3,000 official PCDes test rows (**78.8%**) matched a molecule in ChEBI-20 or PubChemSTM. The shared corpus excludes those test identities. PCDes validation was not excluded upstream; the [audit](docs/BENCHMARKS.md) quantifies that exposure.

## Findings and ablations

- **Representation.** The training pool contains 1,075,000 pairs and 1,050,375 distinct molecules. PerceiverChemVAE-XL reconstructs 97.46% of ChEBI-20 test targets at ≤256 and 96.14% of the matched PCDes 570. Reconstruction uses the molecule itself, not a description.
- **Spelling diversity.** A mode token distinguishes canonical from enumerated SMILES converted to SELFIES. Training samples up to 12 alternatives per molecule. Marginalizing two decoding roots helped select the PCDes pure generator; canonical beam 16 won on ChEBI-20.
- **What verification uses.** On 512 ChEBI-20 validation prompts, the RDKit stack made 275 exact predictions. Shuffling only verifier prompts reduced this to 244; masking stereo or composition yielded 261 or 264. On PCDes, the same descriptor arm did not improve over alignment.
- **Bridge saturation.** With a 335M-parameter text encoder, removing predicted chemical slots at inference did not reduce validation Exact on either benchmark. This intervention does not test whether the auxiliary training loss helps.

## Quickstart

From the checkout root, use Python 3.10+ with PyTorch installed. The smoke test uses synthetic CPU inputs and does not fetch data or weights.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python pipelines/evaluate.py --benchmark chebi20 --smoke-test
python -m pytest -q
```

For a **provisioned research workspace** with the pinned inputs, the ChEBI-20 sequence is:

```bash
set -e
python pipelines/prepare_corpus.py
python pipelines/train_vae.py --auto-resume
python pipelines/train_align.py --benchmark chebi20 --auto-resume
python pipelines/train_generator.py --benchmark chebi20 --auto-resume
python pipelines/train_verifier.py --benchmark chebi20 --auto-resume
key=$(python pipelines/evaluate.py --benchmark chebi20 --validate)
python pipelines/evaluate.py --benchmark chebi20 --locked "$key"
```

Git does not include the datasets, checkpoint bytes or historical prediction traces required by the production checks. See [Reproducibility](docs/REPRODUCIBILITY.md) for the workspace requirements, PCDes branch and policy digests.

## Repository layout

| Path | Contents |
|:--|:--|
| [pipelines/](pipelines/) | Public commands; each supports `--help` and `--smoke-test` |
| [configs/mainline/](configs/mainline/) | Locked training recipes |
| [src/t2s/](src/t2s/) | Models, tokenization, chemistry and metrics |
| [docs/](docs/) | Architecture, benchmarks and reproduction instructions |
| [tests/](tests/) | CPU tests, provenance checks and CLI coverage |
| [scripts/](scripts/) · [docs/archive/](docs/archive/) | Original execution code, experiment records and SHA-256 provenance |
