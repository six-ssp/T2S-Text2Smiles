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
