# M9-2 · Generation metrics

**Status: training; no locked M9-2 held-out estimates available yet.**
The [run protocol](M9_2_RUN.md) was committed at `e2a9e85` before
training. `test_previously_seen: true` records earlier benchmark exposure.
Neither the target ranges nor the synthetic smoke outputs are results.

## Estimands

* On val_512, compare canonical greedy and Beam-16 with and without the
  bridge. Beam-10 is an independent search. The two-root marginal sums
  sequence probabilities by canonical isomer over canonical and augmented
  Beam-10, with equal root priors. No beam-score renormalization.
* Select each track by canonical Exact count, then bit Morgan, then grid
  order. Restrict verifier and frozen-alignment fusion to canonical Beam-16.
  Report shuffled prompts, candidate-only, masked stereo and masked
  composition both as standalone diagnostics and under unchanged fusion.
* After sealing weights, decode every ChEBI RDKit row once (3,300); subset
  the same trace to the historical 3,273. Likewise subset PCDes 583 to
  strict 570. Keep eight hand-written probes separate from both benchmarks.
* Exact is RDKit canonical isomeric SMILES agreement. Report InChI agreement
  separately. Invalid generations count as misses; sparse-count Morgan and
  FCD use valid outputs. Oracle@16 measures availability, not deployable
  top-1 accuracy. Report two-sided exact paired McNemar and 10,000 paired
  caption-cluster bootstrap draws (seed 42) with percentile 95% intervals.
  M7-2 and M8-1 lack predictions for 27 rows: any full-panel blank padding
  is a sensitivity analysis, not a paired measurement on those rows.
