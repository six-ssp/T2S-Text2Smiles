# Experiment archive

Start with the [public results](../BENCHMARKS.md) and [reproduction guide](../REPRODUCIBILITY.md). These records preserve the original experiment names, hardware notes, execution commands and SHA-256 inventories. The run records document inputs and recovery; the metric ledgers document outputs and paired comparisons.

| Experiment | Records |
|:--|:--|
| Cumulative results and paired comparisons | [Results ledger](RESULTS.md) |
| Validation-only end-of-molecule calibration and latent plan readability | [Experiments and decisions](M10_PILOT_REPORT.md) |
| Original design and external-method audit | [Design](DESIGN.md) · [LDMol audit](LDMOL_AUDIT.md) |
| Molecular reconstruction, alignment and latent priors | [Reconstruction](M1_V2_RESULTS.md) · [Alignment](M2_RESULTS.md) · [Priors](M3_RESULTS.md) |
| Verification design and training | [Research notes](M6_RESEARCH.md) · [Run](M6_1_RUN.md) |
| Expanded corpus and hybrid generation | [Run](M7_1_RUN.md) · [Results](M7_1_RESULTS.md) |
| Reward optimization | [Run](M8_1_RUN.md) · [Metrics](M8_1_METRICS.md) |
| Dual-space generation and preference optimization | [Run](M8_2_RUN.md) · [Metrics](M8_2_METRICS.md) |
| Shared corpus, XL autoencoder and large aligner | [Run and checksums](M9_1_RUN.md) |
| ChEBI-20 generation and verification | [Run](M9_2_RUN.md) · [Metrics](M9_2_METRICS.md) |
| Supervised PCDes adaptation | [Run](M9_3_RUN.md) · [Metrics](M9_3_METRICS.md) |

The 18 earlier records, from the original design through supervised adaptation, are preserved byte for byte. Relative paths inside those records refer to the [original repository layout](https://github.com/six-ssp/T2S-Text2Smiles/tree/d0938caaac6e0c3adf3d0a0068dc664e3187e33e). The cumulative ledger links directly to the archived records and pins historical reproduction instructions to that revision.
