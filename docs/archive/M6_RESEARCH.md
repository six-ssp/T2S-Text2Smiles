# M6-0 · Where exact matches are lost, and how to recover them on one T4

**Director review · 2026-12-29 · research and design only.** Repository snapshot `32460319f989198d8c724f69cfdb5ea02529eb72`. No M6 run, candidate bank, tuned weights or latency measurement exists yet. The reported M5 numbers below are observations; M6 schedules are specifications, times are estimates and gains are falsifiable targets.

## Decision in one page

**Recommendation: proceed with Option C using a bounded alignment stage and a real held-back source of training beams.** Keep the locked Stage-1 Phase A EMA, the SciBERT-only text lineage and the canonical SELFIES generator. Spend the next GPU minute first on separating already-generated near-neighbors, not on a larger diffusion model.

| Decision | Reason | What would change the decision |
|---|---|---|
| 6 broad + 22 hard alignment epochs, then frozen v3 features | The proposed 10+35 takes **132.9 min of training alone** at M5 rates. The old aligner won only 56/186 exact-vs-rival cosine contests. | If v3 retrieves well but still loses near-ties, keep reporting that gap. Do not add epochs after seeing test. |
| 8 broad + 30 deep epochs; retain 15% PubChem replay to the end | Broad loss was still falling. Deep stopped improving after epoch 35. Forgetting is **not** identified by the final PCDes table. | Compare validation exact and a never-trained PubChem retention panel over time. A no-replay fork is required for a causal claim. |
| Train a joint prompt–SMILES verifier with an explicit RDKit readout and a matched SMILES-only control | **111/512** exact answers were present but not picked. On the eight probes, **all six misses have incorrect formulas**, including both chiral targets. | A gain over three signals tests the verifier; a gain over the matched control tests the descriptors. A verifier cannot recover a missing graph. |
| True width 10 vs 16 on validation only; 10 by default | The last two beams added one exact opportunity. M4-A also gained coverage but no selected hits from doubling its bank. | Require more selected hits, acceptable Morgan and a measured latency budget, not just a higher oracle. |
| **415 min (6 h 55 min) planned** including cold start, paired prior control and locked evaluation | This leaves **305 min** in a nominal 12 h session. Cold downloads, RDKit throughput and scoring are unmeasured. | Gate on corpus digests and timed pilots. Do not guarantee seven hours, a PCDes gain or an oracle of 55%. |

**Reading order:** [published comparisons](#1-evidence) · [archive audit](#2-audit) · [build specification](#3-blueprint) · [decision gates and handoff](#4-handoff).

<a id="1-evidence"></a>

## 1. Live literature review · 2022–2026

### 1.1 What is comparable?

These are paper-reported results, not local replications. **E** = the authors’ Exact, accuracy or Match; **M** = Morgan similarity; **V** = validity. All are fractions. BLEU is the paper’s BLEU. “NR” means not verified in the cited material, not zero. Parameter counts refer to the stated model/backbone, not necessarily trainable weights; steps are not converted into epochs. Rows in a family share the adjacent source and training notes. These are **not** a common leaderboard.

| ChEBI-20 text → molecule | BLEU | E | MACCS | RDK | M | V | Representation / distinctive choice |
|---|---:|---:|---:|---:|---:|---:|---|
| [MolT5 S, EMNLP 2022, T2](https://aclanthology.org/2022.emnlp-main.26.pdf) | .755 | .079 | .703 | .568 | .517 | .721 | SMILES; T5.1.1, ~77M |
| MolT5 B | .769 | .081 | .721 | .588 | .529 | .772 | ~250M |
| MolT5 L | .854 | .311 | .834 | .746 | .684 | .905 | ~800M, original paper run |
| [Text+Chem T5 S, ICML 2023, T4](https://proceedings.mlr.press/v202/christofidellis23a/christofidellis23a.pdf) | .739 | .157 | .859 | .736 | .660 | .776 | T5 60M; SMILES, five-task training |
| Text+Chem T5 B | .750 | .212 | .874 | .767 | .697 | .792 | 220M |
| Text+Chem T5 augmented S | .815 | .191 | .864 | .744 | .672 | .951 | Augmented training |
| Text+Chem T5 augmented B | .853 | .322 | .901 | .816 | .757 | .943 | Not the unaugmented B row |
| [BioT5, EMNLP 2023, T6–7](https://aclanthology.org/2023.emnlp-main.70.pdf) | .867 | .413 | .886 | .801 | .734 | 1.000 | ~252M, separate SELFIES vocabulary |
| [BioT5+, Findings ACL 2024, T5, T12–13](https://arxiv.org/pdf/2402.17810) | .872 | .522 | .907 | .835 | .779 | 1.000 | ~252M, SELFIES + IUPAC, multi-task |
| BioT5+ single-task ablation | .877 | .535 | .909 | .842 | .784 | 1.000 | Do not substitute for main model |
| [ChemDFM-13B, T7](https://arxiv.org/pdf/2401.14818) | .839 | .432 | .901 | .829 | .759 | .976 | SMILES; full test, not .450 on 100 examples |
| [TGM-DLM, AAAI 2024, T1](https://arxiv.org/pdf/2402.13040) | .826 | .242 | .854 | .739 | .688 | .871 | Frozen SciBERT, token diffusion + repair |
| [LDMol, ICML 2025](https://proceedings.mlr.press/v267/chang25d.html) · [T1](https://arxiv.org/pdf/2405.17829) | .926 | .530 | .973 | .950 | .931 | .941 | SMILES AE + DiT, task-supervised text tower |
| [Atomas B, ICLR 2025, T17–18](https://arxiv.org/pdf/2404.16880) | .868 | .343 | .908 | .827 | .773 | .971 | 271M MolT5, global/local alignment + LM |
| [MSR + ChemT5 B, ACL 2025, T8](https://aclanthology.org/2025.acl-long.1023.pdf) | .878 | .421 | .924 | .856 | .804 | .982 | Predicted structure facts + beam agreement |
| [MolBridge-Gen B, EMNLP 2025, T5](https://aclanthology.org/2025.emnlp-main.1197.pdf) | .842 | .358 | .918 | .854 | .798 | .956 | 248M MolT5, local phrase/substructure pairs |
| [BiMol-Diff, ACL 2026, T2](https://aclanthology.org/2026.acl-long.1059.pdf) | NR | .262 | .894 | .791 | .762 | .901 | Frozen SciBERT, serialized graph → SMILES |
| [MolGVR, July 2026 preprint v1, T2–3](https://arxiv.org/html/2607.29479v1) | .886 | .582 | .946 | .887 | .844 | .992 | Intern-S1-mini + external rule extraction + repair, pass@1 |
| **M5-2 locked B10 · full 3,300** | **.7801** | **.2452** | **.8593** | **.7468** | **.6537** | **.9918** | [Local strict scoring](RESULTS.md#test_rdkit--3300-prompts), 27 empty predictions |

**Metric trap.** The [MolT5 exact evaluator](https://github.com/blender-nlp/MolT5/blob/main/evaluation/mol_translation_metrics.py) checks InChI; its [fingerprints](https://github.com/blender-nlp/MolT5/blob/main/evaluation/fingerprint_metrics.py) use sparse count Morgan on valid pairs. [LDMol](https://github.com/jinhojsk515/LDMol/blob/main/metrics.py) and [TGM-DLM](https://github.com/Deno-V/tgm-dlm/blob/main/ev.py) also use InChI/count-style metrics. Here [chemistry.py](../src/t2s/utils/chemistry.py) uses canonical **isomeric SMILES** equality and radius-2 **2048-bit**, non-chiral Morgan; [the generation wrapper](../scripts/eval_onmanifold_rerank.py) multiplies valid-only FTS by validity. Thus neither .2452 vs .242 nor .6537 vs .688 establishes superiority. Add a clearly named compatibility panel, never overwrite the historical metric. Record FCD implementation, split and input policy: even the MolT5-B FCD printed in Text+Chem T5 is .218 vs 2.18 in the original.

### 1.2 Model lineage, resources and limits

- **MolT5** ([paper §§5, App B–D](https://aclanthology.org/2022.emnlp-main.26.pdf), [official sizes](https://github.com/blender-nlp/MolT5)): one million denoising steps mixing C4 and 100M ZINC-15 SMILES 1:1, then 50k direction-specific ChEBI steps; TPUs, count NR, beam 5. Unpaired chemical pretraining is not the same as caption supervision. App T4’s alternative HF large run obtains E/M/V .318/.750/.958; diverse 30-beam first-valid decoding gives .314/.722/.996. Validity can rise while identity falls.
- **[Text+Chem T5](https://proceedings.mlr.press/v202/christofidellis23a/christofidellis23a.pdf)**: text-pretrained T5 then both ChEBI directions, both Pistachio reaction directions and procedure→actions, task balancing by repetition. One epoch over 11.5M or augmented 33.5M instances; hardware NR. Transfer and additional supervision change together.
- **[BioT5](https://aclanthology.org/2023.emnlp-main.70.pdf)**: ZINC20, UniRef50, C4, wrapped PubMed, paired PubChem (~339k) and Swiss-Prot (~569k); 350k pretraining steps, 8×A100 80GB, downstream epochs NR. **[BioT5+](https://arxiv.org/pdf/2402.17810)** adds systematic names, bioRxiv/PMC and digit tokenization; 300k pretraining steps on 8×A100 80GB, then 100k instruction steps, balanced round-robin tasks. The authors describe downstream exclusions for paired data. This does not certify our all-source identity audit.
- **[ChemDFM](https://arxiv.org/pdf/2401.14818)**: LLaMA-13B continued pretraining on ~3.9M papers (~34B tokens) plus books/general text; instruction data include ~576k PubChem entries per direction and chemical names/formulas, with extra weight on longer descriptions. ZeRO-2/3, GPU count and epochs NR. [v1.5 uses an 8B backbone](https://github.com/OpenDFM/ChemDFM); MolGVR T2’s .530 is that later model, not the 13B result.
- **[TGM-DLM](https://arxiv.org/pdf/2402.13040)**: ~180M trainable, 12-layer width 1024, SMILES >256 filtered, ChEBI supervision; 200 generation and 20 correction steps. No repair: E/M/V .242/.722/.789. One A100 is an inference reference, not a training budget; training GPUs/epochs NR. **[BiMol-Diff §4](https://aclanthology.org/2026.acl-long.1059.pdf)**: ~180M, 6/12 encoder/decoder layers, 200k steps, batch 64, GPU NR; its separate captioning experiment is not generation pretraining. These two are the closest text-initialization comparisons, not identical protocols.
- **[LDMol §§3–4, App A/B](https://arxiv.org/pdf/2405.17829)**: 10M PubChem SMILES contrastive AE, 127×64 latent in the released implementation, cross-attending DiT, 320k examples total including PubChemSTM, ChEBI, PCDes and 10k null-text ZINC; 8×A100 40GB, DiT batch 64/GPU, 100 DDIM sampling steps; total parameters/epochs NR. [Training](https://github.com/jinhojsk515/LDMol/blob/main/train_ldmol.py) and [inference](https://github.com/jinhojsk515/LDMol/blob/main/inference_t2m.py) use `laituan245/molt5-large-caption2smiles`. Task supervision, pair rather than all-key exclusion, and the reported test guidance sweep (App B.2) confound comparison; none by itself proves test-label contamination. T7 removing **AE** stereo negatives drops reconstruction .983→.891 and generation E .530→.278, V .941→.939. This motivates testing identity-sensitive negatives, not forecasting +25.2 pp in Stage 2. See the [local audit](LDMOL_AUDIT.md); M6 uses the current **32×24**, not the early 8×32 proposal.
- **[Atomas T12–18](https://arxiv.org/pdf/2404.16880)**: SMILES/MolT5, 100 epochs, 8×A100 40GB. At 0/15k/51k initial pairs the base model’s E is .298/.318/.343 and M .750/.757/.773. Large (825M) E .387. **[MolBridge](https://aclanthology.org/2025.emnlp-main.1197.pdf)** separates the ~155M SciBERT/MoLFormer alignment model from MolT5 generation; ~432k molecules, ~2M augmented examples, ~32k local training pairs for generation. Reports 50 epochs/4×A5000; do not impute the same cost to each component. These support broader structural supervision, not any particular replay percentage.

**Often quoted in the wrong direction or on the wrong split:**

| Source | What it actually trains / measures | Resource and interpretation |
|---|---|---|
| [MolCA, EMNLP 2023, T1,7b,11](https://aclanthology.org/2023.emnlp-main.966v2.pdf) | ZINC-15 GINE + SciBERT-initialized Q-Former on 298,083 PubChem324k pairs; graph + SMILES → Galactica 125M/1.3B | 2×A100 40GB; 50/10 epochs then 100 caption epochs. Captioning/retrieval, **not** ChEBI inverse generation. |
| [3D-MoLM, ICLR 2024, T2,5, App C](https://arxiv.org/pdf/2401.13923) | Uni-Mol (209M conformations), 301,658 PubChem pairs, Q-Former + SMILES, Llama2-7B LoRA (~19M), 3D-MoIT | 50/10/1 epochs, 40/60/200 A100 GPU-hours; PubChem 2k T→M Acc/R@20 70.13/94.88%. Avoids PCDes due to overlap. Not [3D-MolT5](https://proceedings.iclr.cc/paper_files/paper/2025/file/3d4dc72d715bd6415d356293079adf3d-Paper-Conference.pdf), a different SELFIES generator. |
| [Mol-Instructions, ICLR 2024, T4, App A/D](https://arxiv.org/html/2306.08018v3) | LLaMA-7B LoRA r16; 331,261 description→SELFIES PubChem instructions | 40k steps, V100 32GB, count NR. Own evaluation (~1k/task) E/M/V .002/.147/1.000; not verified as the standard 3,300. |
| [LlaSMol, COLM 2024, T5,14](https://arxiv.org/pdf/2402.09391) | SMolInstruct 3.3M, 14 tasks, canonical SMILES. Generation split mixes ChEBI and Mol-Instructions, 56,498/1,269/2,493. | Galactica-6.7B/Llama2-7B/CodeLlama-7B/Mistral-7B, LoRA r16, 3 epochs, GPUs NR. Mistral E@1/3/5 19.2/29.0/33.6%, M .617 V .997. Top-k is availability, not a top-1 selector. |
| [ChemLLM, training + App C](https://arxiv.org/pdf/2402.06852) | InternLM2-7B, general SFT then ChemData + general replay; includes Caption2Mol, PubChem/ChEBI/ZINC, SMILES | LoRA r8, 16 A100s, 85,255 steps/1.06 epochs. ChemBench MCQ is not generation. LlaSMol’s **mixed** evaluation gives ChemLLM E@1 .009/M .143/V .043. |

### 1.3 PCDes: keep three tasks separate

1. **Supervised generation.** [LDMol T1](https://arxiv.org/pdf/2405.17829) compares MolT5-L, BioT5, BioT5+ and LDMol on PCDes. [MolGVR T2–3 and App C](https://arxiv.org/html/2607.29479v1) specifies the LDMol-preprocessed **8,983 training / 2,998 test** split for its own runs. Those baselines are secondary reports, not PCDes claims from the original T5 articles.

   | Source row | BLEU | Match | MACCS / RDK / Morgan | V | FCD |
   |---|---:|---:|---|---:|---:|
   | MolT5-L | .692 | .440 | .810 / .741 / .699 | .944 | .70 |
   | BioT5 | .754 | .455 | .797 / .726 / .677 | 1.000 | .69 |
   | BioT5+ | .677 | .266 | .743 / .615 / .541 | .999 | 1.09 |
   | LDMol | .857 | .464 | .885 / .817 / .780 | .944 | .32 |
   | MolGVR pass@1 | .743 | .500 | .845 / .769 / .710 | .996 | .97 |

2. **Closed-pool retrieval.** [MolCA T7b](https://aclanthology.org/2023.emnlp-main.966v2.pdf) reranks contrastive top-128 with joint molecule–text matching: full original PCDes T→M Acc/R@20 **35.3/76.5→46.0/82.3%**; M→T 37.7/80.6→48.1/85.6%. [MolBridge T14](https://aclanthology.org/2025.emnlp-main.1197.pdf) reports 54.2/86.7 and 57.0/88.6%. [Atomas T1](https://arxiv.org/pdf/2404.16880) reports scaffold 3,000-way T→M R@1/5/10 39.08/59.72/66.56% for base. Candidate pool, overlap rules and modality all matter.
3. **Our filtered zero-shot paragraph → structure.** Neither reference-provided retrieval nor PCDes-supervised generation estimates this score. No identical 570-key, 224-token, no-PCDes-training protocol was verified among the above. Do not rank M5’s 1.75% against the supervised 46.4%.

### 1.4 What to borrow, and what not to claim

**Replay and calibration.** [Ibrahim et al., TMLR 2024](https://arxiv.org/abs/2403.08763) evaluate rewarming, re-decay and replay under distribution shift. [DoReMi](https://arxiv.org/abs/2305.10429) learns mixtures using a proxy and group-robust weighting. Neither establishes a 15% optimum for this corpus. BioT5+ and Text+Chem show how task-balanced exposure differs from raw concatenation. Prefer two explicit schedules with a fixed quota and changing examples; dynamic loss-based sampling can over-sample noisy long paragraphs and needs another controller. [Liang et al.](https://arxiv.org/abs/2205.00659) identify a short-output bias of label smoothing in translation beam search. Zero smoothing for a low-LR tail is a **hypothesis**, not a cure for C18 over-generation. Check EOS, length ratios, next-token calibration and unsmoothed validation NLL throughout.

**Closest prior art to our verifier.**

- [MSR §3.3, T6/8/11, Fig 7](https://aclanthology.org/2025.acl-long.1023.pdf) predicts structural facts from text, then selects a beam by agreement. ChemT5-B achieves .475 formula accuracy vs .925 chain and .799 chirality; the authors drop formula, weight and name from that reasoning setting. Its .212→.421 E includes retraining (4×A100 80GB, 250 answer epochs); not a reranker-only gain. The small-model curve flattens near five candidates. **Use correct candidate-side counts, not a predicted target formula as a hard gate.**
- [MolGVR §§3–4, T3/5/9, App C.3–4](https://arxiv.org/html/2607.29479v1) uses training-target RDKit evidence, Intern-S1-mini SFT 2 epochs + GRPO 850 steps, GPT-5.2-extracted constraints, expert-checked RDKit rules and a 2.5/3-epoch refiner on 4×H200. Pass@1 generator→pipeline is .571→.582 ChEBI and .490→.500 supervised PCDes. Count/stereo violations can fall without recovering the exact graph. Multi-sample selection there prioritizes reference Match and then reference-dependent metrics; treat pass@5 as **oracle**, not deployable reranking. M6 does no API extraction or rewriting.
- [RankT5](https://arxiv.org/abs/2210.10634) motivates a scalar per jointly encoded pair, trained across the list. [BRIO](https://aclanthology.org/2022.acl-long.207/) motivates ordering model-generated alternatives instead of training on gold vs random alone. These are transfers from ranking/summarization. MolCA gives chemical evidence for late joint matching. Contrastive towers amortize retrieval; cross-attention can bind “sixteen”, “para” or a stereo qualifier to a candidate, at O(NK) pair cost. **Listwise loss** here does not imply attention between different candidates.
- [MolBridge’s multi-positive ablation](https://aclanthology.org/2025.emnlp-main.1197.pdf) changes T→M R@1 from 34.38 to 29.27% when removed in its short scaffold experiment. Its substructure/phrase positives differ from ours. [SigLIP](https://arxiv.org/abs/2303.15343) uses independent sigmoid terms, attractive at small batches but sensitive to the chosen positive/negative balance. With 128-way in-batch scores already fitting, retain symmetric InfoNCE + margin, mask ambiguous labels, and do not change both the objective family and negative distribution.

**Representation.** [SELFIES v2](https://arxiv.org/pdf/2302.03620) encodes valence constraints, branch/ring instructions and supported stereochemistry; an incorrect branch index can redirect a subtree and a legal token can change or omit stereo. Grammar robustness is neither graph equality nor a guarantee that every truncated/special-token output sanitizes. Separate (i) round-trip errors on known molecules from (ii) model errors on a different sequence. Keep SELFIES for decoding, present **case-sensitive isomeric SMILES** plus descriptors to the verifier. Plain uncased WordPiece would collapse aromatic and aliphatic symbols. [RDKit’s book](https://www.rdkit.org/docs/RDKit_Book.html) also explains why ring definitions and stereo assignment must be pinned. Counts alone cannot localize two exchanged stereocenters. Defer a formula auxiliary head: if coverage, not selection, is limiting, test `token_CE + .05 × mean Huber(standardized log1p counts)` on pooled **text-conditioned** memory for C/N/O/S/halogens/heavy atoms, targets from train only. No gold properties in the decoder input. Test on a separate budget, not as a hidden change to v3.

<a id="2-audit"></a>

## 2. Local failure-mode audit

### 2.1 Provenance and limits of the evidence

Read the JSON files directly under `E:\t2s_artifacts` and checked their SHA-256 against [RESULTS.md](RESULTS.md). The PCDes file binds the hybrid report, EMA and weight digest; the hybrid binds the aligner report. Source hashes at review:

| Input | SHA-256 |
|---|---|
| `m5_hybrid/metrics.json` | `1a8a8872a36da876026e9abcf050697ef7ea2e0346f3a72de82453a88991c63b` |
| `m5_hybrid/pcdes_zeroshot.json` | `1f4ec39059564771f14283bc1eeb4dda1b2c51c2f73ff1c9567add68cf202ee4` |
| `m5_align/metrics.json` | `f164aa9b4293f0d1fa8d63c92d347cb81de377f5f4d79d9beeb8ede9ab20277e` |
| `docs/RESULTS.md` | `8603d77254569e052fb8e7029b7ee7f8b94c0de82d186dd2a98b32a624928aa9` |

Supplemental: `m0/data_stats.json` (description lengths), `m2/metrics.json` (160-token cache only), `m3/metrics.json` (Flow clock), and the linked implementation. The compact M5 pull contains **no per-prompt beam bank, PCDes predictions, epoch-level PCDes scores or PCDes token histogram**. No weights needed loading. We can compute gaps, means, marginal scores and probe descriptors; we cannot infer per-row flips, oracle-vs-rank error classes, paired significance or truncation rates from aggregate JSON.

<details>
<summary>Reproduce the timing and availability checks (local read-only Python; exit 0)</summary>

Executed on Windows with the following input piped to `python -B -`. No checkpoint or dataset is opened.

```python
import json, statistics as st
from pathlib import Path
def read(name):
    return json.loads((Path("E:/t2s_artifacts") / name).read_text(encoding="utf-8"))
a = read("m5_align/metrics.json")
h = read("m5_hybrid/metrics.json")
p = read("m5_hybrid/pcdes_zeroshot.json")
for report in (a, h):
    for phase in report["leaders"]:
        rows = [r for r in report["history"] if r["phase"] == phase]
        print(phase, len(rows), round(st.mean(r["seconds"] for r in rows), 2),
              round(max(r["peak_vram_mb"] for r in rows)), sum(r["amp_skips"] for r in rows))
v = h["val_512"]
for k in ("8", "10"):
    top = max(v["sweep"]["beam"+k], key=lambda r:(r["exact_match"]+r["morgan_fts"], r["exact_match"]))
    n = v["oracle"+k]["exact_count"]
    assert top["exact_count"] == v["beam"+k+"_weighted"]["exact_count"]
    print(k, n, top["exact_count"], n-top["exact_count"], top["weights"]["mbr"])
print([p[s]["generation"]["beam10_weighted"]["exact_count"] for s in ("paired_disjoint","all_disjoint")])
```

Output: phase/epochs/mean training seconds/peak MiB/skips, then K/oracle/selected/missed/MBR, then the two external hit counts.

```text
broad 5 460.74 10535 0
hard 20 96.25 10539 0
broad 3 633.17 10916 0
deep 41 153.48 10856 0
8 245 134 111 0.1
10 246 135 111 0.1
[10, 10]
```

</details>

### 2.2 Retrieval is not verification

One incremental KV-cache width-10 search, sorted by `sum log p / generated_length^0.6` (EOS included); B8 means **prefix**, with fresh consensus. EMA deep 35; first 512 eligible validation prompts. Oracle columns are independent maxima, not one realizable corpus.

| Bank | Raw E / M | Selected E / M / MACCS | Oracle E / M / MACCS | Selected / reachable | E gap | M gap |
|---|---|---|---|---:|---:|---:|
| Prefix 8 | 126 / .65486 | 134 / .67189 / .86596 | 245 / .76153 / .91571 | 54.69% | 111 | .08964 |
| All 10 | 126 / .65486 | 135 / .67221 / .86553 | 246 / .76514 / .91921 | 54.88% | 111 | .09293 |

Of 512, **266 missing + 111 present but not selected + 135 selected = 512**. Selection leaves 45.12% of reachable answers on the table (21.68 pp of all rows, 29.44% of 377 errors). Raw→weighted is **net** +9 of a 120-hit raw deficit, not proof of exactly nine fixes and no losses. 44/4,096 and 62/5,120 beams lacked a usable re-encoding. Measure a *scorable* oracle as well before attributing all 111 to ranking. The prior adds 122−117 = 5 greedy hits and .01318 Morgan vs null memory, so do not spend the entire budget on the prior.

**Why the consensus weight moved.** Recomputed all 30 grid objectives per bank: maximize `J = exact_count/512 + Morgan`, ties by exact. This slice holds the winning LM coefficient .25 and cosine 1 fixed. Cells are hits / Morgan.

| Generator and scorer | MBR .10 | .25 | .50 | 1 | 2 |
|---|---|---|---|---|---|
| M4-B standalone 8, **v2** (M5-1 replay) | 87/.61053 | 88/.61009 | **89/.61132** | 83/.60368 | 78/.59772 |
| M5-2 prefix 8, v2 | **134/.67189** | 130/.66680 | 128/.66350 | 131/.66156 | 125/.65357 |
| M5-2 width 10, v2 | **135/.67221** | 134/.66870 | 129/.66292 | 132/.66295 | 122/.65165 |

M4-B **v1** had 86/.60796 at (.25,1,.50); v2 retained .50 on the very same bank. On the new B10 bank, .50→.10 gives **+6 and +.00929 M**; J .91487→.93588. Runner-up (.10,1,.25) reaches .93095, just one hit behind. .10 was the grid floor; zero was never tested. This is evidence for a **bank-dependent optimum**, not proof that a stronger aligner makes consensus obsolete. [Consensus](../scripts/eval_onmanifold_rerank.py) keeps duplicate mass and uses non-chiral bit fingerprints: a dense family of plausible homologs can outvote a rare exact answer. Check unique graphs, cluster size, candidate score variance, ties and lost-vs-rescued rows in M6.

**Test sanity check, not selection.** B10 765→809/3,273 (+44, +1.34 pp), Morgan .6453→.6591, BLEU-4 .8195→.8378, FCD .5242→.4836. Prefix 8 wins by two hits (811, M .6592, FCD .4860); this cannot justify switching the prelocked test rule. M4-A’s separate Flow bank expanded 8→16: oracle 51→65, selected 20→20. From M5’s 246 to ≥52%/≥55% on 512 requires **267/282**, i.e. **+21/+36 net new covered prompts**. The prefix experiment provides no basis for promising that.

### 2.3 Training trajectories

**M5-1** · `history[0:5]` broad, `[5:25]` hard. R@1 on all 3,274 validation rows; fixed-weight exact and cosine win rate on the M4-B bank (512 prompts; 186 rows with scorable positive and different-key rival). The aligner’s [selection criterion](../scripts/train_align_v2.py) is the sum of the two directional R@1 mean and the fixed-beam exact/Morgan mean.

| Global epoch | Phase | Loss | T→M / M→T R@1 % | Fixed hits / Morgan | Selection |
|---:|---|---:|---|---|---:|
| 1 | broad | 2.1824 | 31.43 / 31.40 | 78 / .5945 | .6876 |
| 2 | broad | 1.2489 | 45.57 / 46.33 | 75 / .5959 | .8307 |
| 3 | broad | .9427 | 50.06 / 51.37 | 75 / .6017 | .8813 |
| 4 | broad | .7411 | 55.68 / 56.69 | 81 / .6026 | .9422 |
| 5 | broad best | .6172 | 60.63 / 60.02 | 78 / .5983 | .9786 |
| 6 | hard 1 | .5796 | 53.42 / 55.77 | 76 / .5999 | .9201 |
| 10 | hard 5 | .4780 | 56.99 / 56.81 | 79 / .6054 | .9489 |
| 15 | hard 10 | .3949 | 59.80 / 61.39 | 85 / .6040 | .9910 |
| 20 | hard 15 | .3444 | 62.52 / 64.08 | 87 / .6090 | 1.0225 |
| 21 | hard 16 | .3406 | 64.66 / 64.51 | 89 / .6101 | 1.0378 |
| 24 | hard 19 | .3255 | 64.08 / 65.00 | 89 / .6115 | 1.0381 |
| 25 | hard 20 best | .3247 | 64.69 / 65.27 | 89 / .6113 | 1.0424 |

The hard transition drops T→M **7.21 pp** before recovery; the objective and population also change. Within hard, extended CE .8719→.5015, train mean gap .0699→.0957. Yet by [the separation diagnostic](../scripts/m5_beams.py), v1→v2 cosine beats the strongest wrong graph on **44→56 of 186**, mean margin −.01203→−.01132; **zero** reach +.10. Train negatives are not decoder competitors. [M5 already tries](../scripts/m5_negatives.py) stereo flips, single-carbon edits and hetero/halogen changes. It uses one accepted mutant plus one nearest neighbor, 25,558 distinct mutants, average M .8654/.7815 respectively. On 3,273 test rows, v2 T→M R@1/5/10 = 63.95/90.99/95.36%, M→T = 64.93/91.38/95.20%. These are not beam win rates. The upgrade is **graph-verified, typed, rotating** negatives and label hygiene, not “first use of hard negatives.”

**M5-2** · `history[0:3]` broad, `[3:44]` deep. All recorded quick validations shown; unmeasured epochs have loss, not interpolated hits.

| Phase | Epochs in order | Training CE | Greedy hits / 256 | Morgan |
|---|---|---|---|---|
| Broad | 1, 2, 3 | .9936, .8544, .7912 | 6, 16, 19 | .3845, .4449, .4576 |
| Deep | 1, 5, 10, 15 | .5883, .5220, .4553, .4145 | 21, 24, 34, 38 | .4616, .4733, .5178, .5501 |
| Deep | 20, 25, 30, **35** | .3879, .3691, .3578, **.3516** | 46, 50, 55, **57** | .5897, .6029, .6085, **.6132** |
| Deep | 40, 41 | .3493, .3484 | 55, 55 | .6131, .6082 |

Broad CE falls **20.4%** in three epochs; the last drop is still .0632 but smaller than .1392. There is no observed broad plateau. Switching to the smaller corpus, best EMA and reset optimizer means .7912→.5883 is **not** a same-distribution improvement. Deep epochs 35→41 spend ~15.4 training minutes to reduce loss .0032 but lose two hits and .0050 M. The selected model saw 38 ChEBI passes and three PubChem passes, **not** 44 ChEBI passes; 41 is the duration, not the winning deep epoch. Actual 11,787 updates, zero AMP skips, 8,554.2 s including validation/saves. This motivates reallocating late updates rather than stacking another 41 deep epochs onto a longer broad run.

### 2.4 PCDes: external weakness is real; forgetting is a hypothesis

[Released KV-PLM protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC8844428/) and [pinned indices](https://github.com/thunlp/KV-PLM/blob/83f6292f559fef4a17e179c9611c8e84a9d31905/Ret/sci_preprocess.py#L32-L41): 3,000 rows [12000,15000), whole released paragraph, SciBERT cap 224. Removed 2,364 matching keys (1,442 train + 176 val + 168 test + 578 PubChemSTM), 1 invalid, 2 missing keys, 19 overflow, 29 OOV, 2 duplicate keys. **583 remain, only 19.43% of source**; exclude 13 M1 unlabeled matches for **570**. Seventeen repeated description strings leave at most 566 distinct text-conditioned deterministic top-1 hits on 583 different keys. This ambiguity cannot by itself explain hundreds of misses. Filtering also changes the distribution.

| Strict 570 | Hits | BLEU-2 / 4 | Edit ↓ | MACCS / RDK / Morgan | FCD ↓ |
|---|---:|---|---:|---|---:|
| M4-B v1 B8 | 3 | .6214 / .4894 | 44.2561 | .5443 / .3894 / .2394 | 5.3599 |
| M5-2 greedy | 9 | .5105 / .3821 | 41.5667 | .5438 / .3641 / .2350 | 5.8264 |
| M5-2 B10 raw | 9 | .5370 / .4182 | 39.0544 | .5736 / .3966 / .2657 | 5.1818 |
| M5-2 B10 weighted | 10 | .5681 / .4402 | 39.5825 | .5855 / .4089 / .2714 | 5.2194 |

- On **570**, vs M4-B: +7 hits (+1.23 pp), +.03209 M, +.04125 MACCS, −4.67 edits, **−.04919 BLEU-4**. On **583**, 3→10 (+1.20 pp), .2392→.2709 M, .4865→.4394 BLEU-4. Nested subsets, not independent replications. All strict-table arms are 100% valid.
- On 570, v2 reranking **improves** raw BLEU-4 by .0220 and M by .00576, adds one hit, worsens edit by .5281 and FCD by .0376. The BLEU deficit already exists in the generated distribution. Character n-gram precision and corpus brevity penalty need not track graph similarity, total edit or exact identity. Without output lengths and n-gram counts we cannot partition the cause.
- Even with the answer supplied in a smaller pool, strict T→M R@1/5/10 is 16.84/37.37/49.65→26.84/50.00/60.88%; M→T 19.47/40.35/51.75→30.00/51.75/61.75%. Selecting 153/570 reference molecules at R@1 does not imply that the generator can produce them. No saved PCDes oracle separates coverage from selection.
- **Style evidence, not a universal dichotomy.** KV-PLM masks synonyms with “it”; a property or use paragraph may underdetermine connectivity. [Atomas T12](https://arxiv.org/pdf/2404.16880) reports mean/median words ChEBI 43.49/40, PCDes 61.2/50, PubChemSTM raw 18.37/13 and distilled 44.64/30. These are **not** our filtered rows. Local M0 ChEBI train_no_leak median/p95/max = 40/77/166 words; test 40/76/146. [Our join](../scripts/prepare_pubchemstm.py) chooses a quality-ranked fragment of 6–160 words; only **16,083/120,000 (13.40%)** match its multi-sentence heuristic `[.!?] `. The 45,804/120,000 vs 13,036/26,015 shortest-bin counts (38.17% vs 50.11%) are **SELFIES lengths**, not prompt lengths. M2’s 104 test sequence-cache truncations are at 160, not M5’s 224. Do not label all PubChem text long or all ChEBI text single-sentence.
- **Discriminating test:** on a PubChem-only retention panel (§3), log broad→deep clean NLL, greedy identity, length ratio and M under the same decoder. After the final lock only, log external word and pre-truncation WordPiece p50/p90/p95, % >222 content pieces, sentence proxy, masked references to “it”, duplicate descriptions, predicted/reference length, BLEU brevity and clipped 1–4-gram precisions. Stratify by heavy-atom bin, explicit structural cues and truncation. A decline on the retention panel relative to the same model’s earlier checkpoint supports forgetting; attributing the effect to replay requires a matched no-replay control. M4 vs M5 changes too many things.

### 2.5 Eight fixed probes: what actually went wrong?

Local read-only RDKit **2026.03.6** recalculation from `metrics.json.probes[*].reference/smiles`; no regeneration. `CalcMolFormula`, `FindMolChiralCenters(includeUnassigned=True,useLegacyImplementation=False)`, radius-2 `GetFingerprint` (2048 bits) vs `GetSparseCountFingerprint`, no chirality. Recheck on the [archived runtime version](RESULTS.md#recovery-and-verification) before publishing.

| Target | Reference → M5 selected formula | Bit / count M | Diagnosis |
|---|---|---|---|
| Fluorobenzene | C6H5F → C6H4F2 | .5000 / .4483 | Extra fluorine |
| 3-Fluoropyridine | C5H4FN → same | 1 / 1 | Exact |
| Aspirin | C9H8O4 → same | 1 / 1 | Exact |
| L-serine | C3H7NO3 → C5H11NO3 | .2963 / .3333 | Both have one S center; wrong backbone |
| β-Lactam | C3H5NO → C5H10N2O | .0690 / .0968 | Wrong ring/amide structure |
| Methyl β-D-glucoside | C7H14O6 → C8H16O6 | .3714 / .4200 | Both have five assigned centers; different connectivity |
| Caffeine | C8H10N4O2 → C8H10N4O3 | .3714 / .4902 | Extra oxygen |
| Palmitic acid | C16H32O2 → C18H36O2 | **1 / .8947** | Repeated local environments saturate bit presence |

M4’s C17 also scores 1 bit but .9444 count. Chirality-aware bits alone still score C18 as 1. As a separate synthetic check, inverting only the reference serine center S→R kept C3H7NO3 and scored 1.0000 with either non-chiral fingerprint, but .5789 with chiral bits and .6190 with chiral counts. This is **not** the model’s serine prediction. **Zero of six errors is an isolated stereo inversion.** This does not estimate the corpus error distribution or show which references were present in the eight banks. A candidate formula helps when text says “sixteen”; it supplies no hidden knowledge that “caffeine” should have two oxygens. Counts of R/S do not prove configuration at a named site. Keep the probes illustrative, never use them to choose weights, add named exceptions or manufacture training paraphrases.

<a id="3-blueprint"></a>

## 3. Option C engineering blueprint

### 3.1 Boundaries before any optimization

**Freeze and reconstruct.** Start from M1 `best_a.pt` SHA `aac3254279c3180ac43f95a2c2c49630e37ac4d04026ea32e15c49ffb8aa69fe`, 32×24, locked vocabulary and train-only normalization, validation reconstruction 88.64% / M .9492 / V 100%. This is a reconstruction reference, **not** a ceiling on a decoder that also reads text. Initialize v3 alignment from [allenai/scibert_scivocab_uncased](https://huggingface.co/allenai/scibert_scivocab_uncased/blob/main/config.json) ([scientific LM pretraining](https://aclanthology.org/D19-1371/)), not v2, MolT5 or any caption checkpoint. No M5 weights in the training ancestry. This removes a possible route through M5 edits not screened against PCDes.

1. Rebuild M0 on Colab; compare full file hashes, including `train_no_leak.jsonl` (26,252; 26,015 eligible), validation and all RDKit test keys including the failed SELFIES conversion. `train.jsonl` is audit-only. Verify zero M1 (including ZINC)/train overlap with ChEBI val/test. [restore_m4.sh](../scripts/restore_m4.sh) restores M1–3 files **not** the M5 data, clean pairs or banks. For M6 prefer a minimal allowlisted M1/vocab/stats restore plus fresh, verified encodings over materializing old v1 sequence shards. Record stats, encoder, tokenizer, tool versions, row order and shard hashes. Do not pass v1/v2 caches as v3.
2. Rebuild the [pinned CID join](../scripts/prepare_pubchemstm.py): 250,950 CIDs + 431 live PUG pages → 194,576 pairs. M5 removed 12,908 ChEBI key hits, 20,921 additional CID hits, 38,609 duplicates, 1,471 overlength, 394 OOV and 27 other failures → 120,246 → 120,000. Require **0 key and 0 CID** matches to all ChEBI splits. Compare raw digests, versions and clean SHA `0282df7af0a3707794413bd2dabf7f96b6121ad0f41e95fe927d4644b1472816`. The descriptions are not a fixed historical release. If the clean digest changes, stop the paired-replication track: recover an authorized on-Colab snapshot or version new splits and comparisons explicitly.
3. Isolated evaluator regenerates the 110k M1 unlabeled manifest (SHA `296d46b05add8909b9d6a2cbe57dfba45e8ec8f36284201cbda365af7bf120b7`) and verifies raw PCDes hashes, drops and selected manifest `904054758b63e5bdc791c6759fb1a4e28049fec40c35168b29cb9b44cb3183be`. That [legacy manifest](../scripts/eval_pcdes_zeroshot.py) also hashes **M5-specific protocol and model fields**. Reconstruct it with the archived M5 protocol plus regenerated ordered index arrays, using the original serializer. Then freeze a separate index-only digest for reuse and a new M6 manifest binding it to the new scorer. Do not require M6 weights to hash to M5. Expose only a **deny-membership check** for held-out identities to data preparation. No external text/labels, neighbors, ranks or metrics to training; never filter a model’s inference beams against that list. Preserve the same 583/570 IDs. The 583 have 13 known M1 matches by construction. Historical “all-disjoint” did not test M5 synthetic negatives; do not retroactively certify them. Log normalized cross-source text collisions and connectivity-only overlaps separately. Scientific-language pretraining exposure cannot be ruled out.
4. **Retention panel, not PCDes:** take the 246 uncapped-surplus eligible PubChem records, subtract all held-out/paired/M1 identities and normalized text duplicates, log survivors. Never train on or mine them. Report coverage and length bias; if <64 survive, label retention underpowered rather than substituting PCDes. No checkpoint, schedule or weight selection from this panel.
5. **Delayed-entry training fold D.** Among train pairs unique by full key and normalized text across the paired training union, select 2,048 ChEBI + 1,024 PubChem by lowest SHA-256 of `m6:42:source:key`. Normalize text by NFKC, casefold, whitespace collapse. Fail if quotas cannot be met. Hold out D and its exact texts/keys from **all paired** Stage-2/3 optimization, negatives and the first three hybrid epochs. Stage-1 unsupervised exposure and fixed train statistics/vocabulary are shared; this is not scaffold-level or fully inductive OOF. At **broad epoch 3 EMA**, before admission, generate train-only beams for D with text/predicted priors only. Seal bank and model hash; admit D to hybrid epoch 4 onward. V3 Stage 2 and both priors stay frozen. This one forward holdout replaces costly K-fold retraining. Never mine final train beams as if unseen.
6. Fail closed on any held-out key among **all** positives, random views, generated training candidates used for gradients, mutants, nearest neighbors or replay. Exact blocklists include ChEBI val/test beyond length limits, PCDes 583, retention, any new holdout and D while withheld. For random views require same key; synthetic edits must additionally avoid the entire known paired-positive union. Keep exclusions, collision counts, pool membership, seeds and order in JSON. Train and evaluation bank schemas/paths must be separate. Prompts and candidate-only transforms go into scoring; gold is joined downstream.

**Shared conventions.** Seed 42; independent deterministic streams per stage/phase/epoch, including sampler cursor and hard-negative order. AdamW (β=.9/.999, ε=1e−8), FP32 parameters/moments, `resolve_amp_dtype()` → CUDA FP16 autocast + `torch.amp.GradScaler('cuda')`; unscale then clip global norm 1.0. FP32 normalized similarities, temperature, logsumexp, CE, margin, EMA and reductions; no BF16 or TF32. Log overflow/skips; only successful updates advance step, EMA and scheduler. Unless overridden: W=round(.05T), linear peak×(i+1)/W for i<W, then floor + (peak−floor)×(1+cos(π(i−W)/max(1,T−W−1)))/2, zero-based i, phase T planned optimizer steps. Reinitialize optimizer/scaler/schedule at phase change, never on resume. Fix architecture and selection before opening test.

### 3.2 M6-1A · `stage6_align_v3` and the frozen priors

Preserve [v2’s two towers](../src/t2s/models/alignment.py): text ≤224, frozen embeddings and blocks 0–1, train 2–11 and pooler, mean + pooler → 768; chemical standardized μ flattened to 768; two 512-hidden residual projectors → L2-normalized 256, dropout .15. FP16 cached chemical slots only; ChEBI randomized same-key view probability .5 where available, PubChem canonical, Gaussian noise σ=.05 on standardized training slots. AdamW decay .02, no EMA. Length bands of eight tokens, random remainder dropped before sorting. Batch 128×1.

| Phase | Examples scheduled → used/epoch | Epochs × updates | Text peak → floor | Projectors + temperature |
|---|---|---:|---|---|
| Broad | 118,976 PubChem + 2×23,967 ChEBI → 166,784 | 6 × 1,303 | 4e−5 → 1e−5 | 5e−4 → 5e−5 |
| Hard | 23,967 ChEBI → 23,936 | 22 × 187 | 2e−5 → 1e−6 | 2e−4 → 5e−6 |

**11,932 planned steps.** Hard starts at best broad; the final alignment checkpoint is chosen among **hard validations only**. Validate at broad 1,3,5,6 and hard 1,5,10,15,18,20,22. Maximize mean full validation paired T→M and M→T R@1, tie by mean R@5 then earlier epoch. Report both directions R@1/5/10. Unlike v2, do not require a restored M4 bank for selection. Compare v3 and v2 on a common *validation-only* bank if a verified legacy scorer is available, never as a training input. Expect a small, uncertain retrieval change; the near-tie test matters more.

**Mining shared with M6-2.** Use sanitized RDKit graph edits, not replacement of arbitrary SELFIES substrings. Precompute at most **two distinct synthetic variants per A-training ChEBI anchor** plus top-8 real candidates. Rank real train-only different keys by radius-2 2048-bit Morgan Tanimoto, ties by full key then row. Use chunked exact top-k on ChEBI; for PubChem verifier anchors use the 23,967 ChEBI + a fixed 16,384-key PubChem train reservoir (lowest seeded hashes), and label that search reservoir-limited. Include a same-formula constitutional isomer or an adjacent-composition neighbor where available (heavy-element L1 distance 1 or 2, same charge; within class highest M). No all-by-all matrix on disk.

| Family | Make the edit | Accept only if |
|---|---|---|
| Chain ±1/±2 | Extend terminal unbranched neutral sp³ CH3 by 1/2 single-bond C atoms, or remove terminal CH3 then optionally an adjacent degree-2 CH2; restore implicit H. | Aliphatic non-ring path; C and longest-chain deltas both equal request, ΔH=2ΔC, other elements and charge unchanged. Do not delete a branch, carbonyl or stereo site. |
| Stereo | Invert one assigned tetrahedral tag or toggle one assigned E/Z bond with stereo neighbors retained. Reassign and reparse isomeric SMILES. | Same non-isomeric graph and formula, changed full key, intended single mapped-site inversion and no collateral stereo loss. Skip unassigned or symmetry-equivalent edits. Never flip raw `@` without neighbor order. |
| Position | Move a singly attached substituent to an H-bearing compatible position on the same ring, leaving another anchor fixed; alternatively swap two distinct side groups. | Same formula, charge and ring count; changed connectivity, non-equivalent positions, no broken valence or mapped stereo. |
| Element | Exchange terminal F/Cl/Br, or an H-bearing aromatic carbon with a pyridine-like N and adjust H. | Expected element delta only, unchanged fragment count and charge, no new radicals. |

For each anchor order families by a seeded cyclic shift, enumerate canonical atom indices and signs in seeded order, at most 24 proposals total, take first admissible per distinct family until quota. Sanitize, reject invalid/missing or colliding keys, require exact canonical isomeric SMILES→SELFIES→SMILES round trip, in-vocab and ≤256 incl. BOS/EOS for A. Record attempts, rejection reasons, achieved ±1/±2, stereo/position coverage, similarities and scarcity. Use distinct nearest reals as fallback, not mislabeled duplicates. Cache FP16 μ for accepted mutants (≤71 MiB for 47,934 slot sets), gather **two** hard negatives per step: top real plus one rotating typed variant (epoch modulo available variants), else next real. No extra SciBERT passes per mutant.

**Loss.** For prompt i and molecule j, `Sij = a · dot(ti,mj)`, `a = exp(min(log_scale,log 100))`, initial 1/.07. Use the [M5 loss](../src/t2s/models/alignment.py) generalized as follows:

```text
CE_i(S,P) = logsumexp(S_i over allowed columns) − logsumexp(S_i over known positives P_i)
B = .5 × [mean CE(S,P) + mean CE(Sᵀ,Pᵀ)]
E = mean CE([S | a·local_cosines], P)                 # only this row's two extra negatives
R = mean over admissible (i,h) of max(0, .10 − cos(i,paired_i) + cos(i,h))
broad = B                       hard = .5 B + .5 E + .25 R
```

Positives are verified same full-key views/paired captions of the same identity; never treat a matching formula, scaffold or M=1 as positive. Mask identical normalized captions linked to conflicting keys rather than force a contradiction. For an explicit multi-positive implementation allow same-key captions/views in a batch but not a repeated identical row; log effective positive-set sizes. Most groups may still be singletons. Mask local duplicates of in-batch columns in E; keep their pairwise term once. Exclude unmentioned stereo-only alternatives from the supervised margin and local CE (require an explicit stereo cue; see §3.4). Report effective masks. If no admissible term, use zero for R.

**Stage 3A `stage6_mlp_v3` (3 min; M5 measured 174.8 s, not 150 s).** After locking A, stream FP16 `z_norm[32,24]`, `e_text[256]` and for Flow `text_seq[160,768]` with padding mask (take first 160 hidden positions of the ≤224-token pass) to versioned shards under `$WORK_ROOT/latent_cache/stage6_align_v3`. Hash ordered keys and tensor files. ChEBI train minus D + validation only for paired priors. Export pooled-only PubChem and D features for inference (never for fitting the priors). Use one FP16 autocast context per feature batch for both export and online replay, not a generator spanning yields. Assert bit-stable cache replay and matching R@k on the target runtime; [M5 observed a one-hit drift](RESULTS.md#stage-3a--pooled-mlp-validation). Never substitute the adapted hybrid SciBERT for the frozen v3 scorer or prior input. No held-out reference μ as conditioning. Neither SciBERT nor ChemVAE resident on GPU during either prior’s optimizer loop; separate post-training decoding process. Preserve [MLP architecture/loss](../src/t2s/models/flow_prior.py): 256→512, four residual blocks, dropout .1, 32×24 output, `MSE + .10(1−cos_flat)`. Batch 256, 60×94 updates including remainder, decay .01, cosine 5e−4→1e−5, no warmup or EMA. Decode epochs 1,10,…,60 **after** optimization; maximize validation Morgan₅₁₂ − MSE₃₂₇₄, then Morgan then earlier. Freeze.

**Required same-encoder comparison `stage6_flow_control` (21 min).** Use the same A checkpoint, M1, split, normalization and [M3 configuration](../configs/default_t4.yaml) for a short conditional Rectified Flow control: 8×512, 8 heads, batch 128, 30×187 updates, AdamW 2e−4→1e−5, decay .01, 500 warmup steps, EMA .999, CFG dropout .1, logit-normal time, velocity MSE + .05 frozen-projection auxiliary. Train on offline features only, trainable modules separate from the frozen projector. Decode EMA epochs 10/20/30 afterward, max validation M₍₂₅₆₎ then E then earlier. Same decoder, one Heun sample (40 steps, CFG 3, seed 73000) vs direct MLP, same validation and locked test scopes. For validation checkpoint selection use Heun 32 steps, CFG 2, seed 42 as in M3; at locked test use the 40-step rule above. [M3 ran ~38 s/epoch](M3_RESULTS.md); 30 epochs is ~19 min before D reduction, not a replication of its 52.5-minute run. Priors have similar update counts, **not** equal capacity/compute. Flow is a diagnostic, not a candidate for post-test substitution.

### 3.3 M6-1B · `stage6_hybrid_v3`

Copy M1 Phase A decoder and **a separate copy** of v3 SciBERT (embeddings and all 12 blocks trainable, pooler unused). Attend to 32 predicted slots plus ≤224 projected text tokens. Cache only **predicted** MLP v3 slots in CPU FP16, including D. Chemical-memory dropout .15 via learned null; no gold posterior, even in training. Canonical SELFIES ≤256, length buckets, teacher-forced non-pad token CE including EOS. Aggregate by actual token count across microbatches. Batch 64×2, keep tails, decay .01, EMA .999 per successful update, no decoder property head.

| Phase | Composition per epoch | Updates | Text peak → floor | Decoder/bridge peak → floor | Smoothing |
|---|---|---:|---|---|---:|
| Broad 1–3 | 118,976 P + 23,967 C; D excluded | 3×1,117 | 3.5e−5 → 1e−5 | 3e−4 → 5e−5 | .03 |
| Broad 4–8 | 120,000 P + 26,015 C | 5×1,141 | continue | continue | .03 |
| Deep 1–25 | 26,015 C + 4,591 P | 25×240 | 2.5e−5 → 1e−6 | 2e−4 → 5e−6 | .03 |
| Deep 26–30 | same quota, new replay rows | 5×240 | continue | continue | **0** |

One broad schedule (9,056 steps); **do not reset at D admission**. Save broad-3 teacher as an immutable temporary EMA and seal D candidates before continuing. Choose best broad EMA among epochs 4,6,8; reset optimizer, scaler, EMA and schedule once for deep (7,200 steps). Validate broad at 1,3,4,6,8 and deep at 1,5,10,15,20,25,28,30. Within each phase select the best eligible EMA on greedy exact of first 256 eligible validation rows, then strict Morgan then earliest. Log clean unsmoothed NLL at all checks; smoothed and unsmoothed training losses are not comparable. If an earlier EMA wins, report that the cooldown did not win. Retention diagnostics only at broad 3/8, selected broad and deep 10/20/25/30/selected.

**Replay unit = example, not token.** 4,591/30,606 = 15.0003%; over 30 epochs, 137,730 PubChem exposures. Use a single seeded permutation of 120k per cycle, take successive chunks, prevent duplicate keys across a wrap within one epoch, log actual unique IDs and token share. Shuffle the merged epoch then bucket; no PCDes-driven sampling or final replay-free epoch. Compare target drift and retention with broad-only and deep checkpoints. A later causal fork must start from the same selected broad EMA and replace the 4,591 replay slots by seeded C repeats, keeping steps, LR, smoothing and validation fixed. Without this fork claim **combined schedule performance only**, not proof of anti-forgetting.

**Bank experiment.** True independent incremental beam widths 10 and 16 on `val_512`, plus prefix-8 from 10; α=.6, no length sweep, no sampling in the primary run. Preserve BOS/EOS conventions. Bucket **only by prompt length**, start 32 prompts for 10, 16 for 16 (M5 had evaluation allocation retries), halve on OOM and retry the same prompts. Cache canonical outputs, raw and length-normalized scores, parent order, validity and re-encoding mask once. Measure eligible oracle E, M, MACCS, scorable oracle, unique graphs, new/lost exact rows, first gold rank, duplicate mass, selected E/J and end-to-end time. Choose width by §3.5, not oracle. If coverage stalls, a later diversity experiment should append six seeded top-p=.95, T=.85 draws to the unchanged B10, then rescore by the original LM. Unlike standalone B16 this gives a nested oracle. No diverse-beam/nucleus/length grid on the same 512 now.

### 3.4 M6-2 · `stage6_verifier`

**One model, one scalar per pair.** Start from a fresh copy of the original uncased SciBERT (~110M, 12×768), **not** the ChEBI-adapted tower. This avoids inheriting paired familiarity as a cheap cue and diversifies the bi-encoder. No graph/text foundation model, name lookup, web call or property oracle. Freeze original word embeddings and layers 0–5. Train 6–11, new chemical/field embeddings and a dropout(.1) → linear(768,1) head on final CLS. Disable the pooler. Freeze positional/segment embeddings. Joint self-attention lets text and candidate interact before pooling; the verifier never sees beam rank, LM/cos/MBR, generator, group source, target features or a “gold injected” flag.

```text
[CLS] prompt WordPieces [SEP] canonical isomeric SMILES [SEP] s(candidate) [SEP]
       segment 0 through first SEP; segment 1 thereafter
```

- Prompt: first 222 content WordPieces, identical text normalization/tokenizer to the hybrid. Only the prompt is uncased. SMILES: direct case-sensitive ASCII character IDs, **not** uncased WordPiece; protect `C/c`, `N/n`, `Cl`, brackets, digits, `@/@@`, `/` and `\`. Use a small separate trainable embedding table through `inputs_embeds` (no second addition of position/segment embeddings). Initialize each new row from the mean SciBERT embedding of its human-readable name/character plus seeded Gaussian σ=.01; use σ=.02 normal if unknown. Preserve separate upper/lower rows.
- Exact descriptor string is serialized below. Encode to compact typed tokens: one field token then signed integer ID (−512…512, otherwise sign and decimal digits); formula as case-sensitive characters, element list as element-ID/count pairs, site lists as index/label pairs, one token per binary tag with its state. Fixed order and end-of-list markers. For nonempty variable lists use comma-separated entries, `-` for empty. All integers decimal, no leading zeros. Never silently truncate a molecule or descriptor to a fragment. Only check the usable shortlist defined in §3.5. If any such pair exceeds 512 positions or fails descriptor/ASCII processing, **abstain for that prompt’s whole verifier arm** and use the three-signal fallback; log causes. Apply the same eligibility to the no-symbol arm for fair comparison. Dynamic pad to multiple of 8; length buckets, no reference lengths. In training replace an overflowing negative by next admissible or resample the whole group if the positive overflows. Report exclusion bias.
- Keep descriptor computation independent of text, order and split. Cache once per canonical candidate + RDKit/version/schema hash. Text comparison is learned, not a lookup from a prompt ID. The following string is the **C18 candidate**, not a specification of what the user wanted.

```text
v1 formula=C18H36O2 heavy=20 elements=H:36,C:18,O:2 chain=18 rings=0 aromR=0 aromA=0 charge=0 fragments=1 tetra=0 R=0 S=0 U=0 E=0 Z=0 EU=0 sites=- bonds=- tags=10000000000
```

**Pure function `s(m_hat)`.** Parse, sanitize, canonicalize with isomeric SMILES, reparse for stable zero-based atom/bond indices, assign stereochemistry clean/force. Preserve components, isotopes and charges; no desalting, tautomerization or neutralization. Pin RDKit and semantic constraint versions. Reject missing/invalid/empty candidates, emit no fabricated zeros.

| Field | Definition |
|---|---|
| formula, heavy, elements | `CalcMolFormula(separateIsotopes=True)`; number of atoms Z>1; count atoms on `Chem.AddHs` copy by atomic number including H, increasing Z, nonzero counts only. Formula retains isotopes while totals combine isotopes. |
| chain | Maximum diameter **in vertices** of the forest induced by non-aromatic, non-ring carbon atoms connected by non-ring C–C bonds of any order. Count a carbonyl C; no crossing heteroatoms. Two BFS per component, isolated C=1, empty=0. This is not the longest arbitrary path through a ring. |
| rings, aromR, aromA, charge, fragments | Size of `GetSymmSSSR`, number of those rings with every perimeter bond aromatic, aromatic atoms, sum of formal charges, number of connected components. |
| tetra, R, S, U, sites | Potential tetrahedral centers, assigned R and S totals, remaining unknown/other; `FindMolChiralCenters(includeUnassigned=True,useLegacyImplementation=False)`, preserve lowercase r/s separately in site labels; count in R/S by casefold. List sorted `atomIndex:label`, unknown `?`. These are not raw SMILES @ counts. |
| E, Z, EU, bonds | Potential double-bond stereo from `FindPotentialStereo`; restrict to `Bond_Double` and use bond `_CIPCode` E/Z after [`rdCIPLabeler.AssignCIPLabels`](https://www.rdkit.org/docs/source/rdkit.Chem.rdCIPLabeler.html), otherwise unknown. Sorted `bondIndex:E/Z/?` entries. Log unsupported stereo types separately. |
| tags | Eleven presence bits from `HasSubstructMatch`, in the order below. Non-exclusive structural cues, not exhaustive ontological classifications. |

```text
1 acid       [CX3](=[OX1])[OX2H1]           2 carboxylate [CX3](=[OX1])[O-]
3 ester      [CX3](=[OX1])[OX2H0][#6]       4 amide       [CX3](=[OX1])[NX3]
5 amine-like [NX3;!$(N[C,S,P]=[O,S,N])]     6 alcohol     [OX2H1][CX4]
7 phenol     [OX2H1][c]                     8 nitrile     [C]#[N]
9 halo       [F,Cl,Br,I][#6]               10 alkene      [CX3]=[CX3]
11 4-ring amide motif [C;r4](=[O])@[N;r4]
```

In the local RDKit check, `C/C=C/C`, `C/C=C\C` and `CC=CC` yielded CIP E, Z and unknown respectively. The raw stereo enum after center assignment was TRANS/CIS/NONE, so checking only `STEREOE`/`STEREOZ` would have missed both assigned cases. All eleven patterns compiled in the local RDKit probe audit; this is a syntax check, not validation of the complete future extractor. Require invariance to equivalent SMILES traversal, and fixtures for salts, isotopes, aromatic atoms, branch length, rings, inversion, unassigned centers and E/Z. Compare formula and chain on C16/17/18; an enantiomer keeps formula/chain. In a synthetic fixture, withhold or permute gold labels in memory and require the same pre-metric score tensor. Do not change the archived files.

**Groups: 8,192 distinct prompts × 8 candidates.** After D is admitted, run a separate CPU-only verifier edit pass for these anchors (including D and PubChem), using §3.2’s graph checks and deny lists, up to three distinct edits per anchor. This is not the two-variant Stage-2 cache. No M1 latent encoding is needed for this pass.

1. Use the sealed D bank (3,072 prompts, width 10, α=.6, broad-3 EMA), **regardless of whether gold was generated**. No later model is allowed to regenerate it. One canonical training positive + up to three highest-LM admissible wrong, distinct graphs; fill to seven negatives with two targeted variants and two real neighbors, backfilling missing slots below. Distinguish natural hits from injected positives in audit metadata only. This is genuinely withheld from the paired beam teacher, not full K-fold cross-fitting. The teacher is earlier/weaker than production; report overlap of error families with validation.
2. Add 3,072 other ChEBI + 2,048 other PubChem prompts from training, uniform by fixed hash within source, excluding D, repeated keys and normalized text with conflicting labels. These have no in-sample decoder beams: aim for three targeted edits (chain, stereo, position/element as applicable), two composition neighbors and two real Morgan neighbors. For **both** sources fill shortages with next-highest different-key real neighbors then same-heavy-bin random train-only rows. Require exactly one positive, seven distinct admissible negatives and at least two real alternatives; if fewer, try next prompt from the same source. For D shortage take the next non-D synthetic/real group of the same source and report actual withheld fraction, never call it a D group.
3. Reject same canonical isomer, full key, any known answer to that normalized training caption, uncertain key, blocked identity or view duplicate. For stereo-only adversaries require explicit cues in **training text**: R/S or E/Z locants, cis/trans, D-/L-, alpha/beta or α/β as separate chemical qualifiers; otherwise mask/replace them. These cues do not prove a unique configuration. Mark possible false negatives, log fraction by source/family. No similarity threshold for declaring positives. Canonicalize every candidate identically, randomize positions each epoch, avoid positive-specific padding or truncation, and ensure real compounds appear as both positives and negatives across prompts where possible.
4. Additional checks: validation prompt-shuffle and candidate-only controls (same candidate bank, mask the text); a model winning without the prompt may be recognizing “real vs synthetic”. Report validation accuracy on unmodified **natural** beams excluding injected gold (there is never injected gold at inference). Never construct supervised groups from validation, test or PCDes. Do not mine by feedback from probes or PCDes.

**Optimization.** Two independent arms fixed before scoring: (i) prompt + SMILES only, (ii) same + symbols. Same initial common weights, row IDs, group orders, seed, steps and optimizer. Train consecutively, not concurrently. Two epochs each; 4 whole groups (32 pairs) × 2 accumulation = 8 groups/update; 1,024 steps/epoch. AdamW decay .01, backbone 2e−5→2e−6, added embeddings/head 2e−4→2e−5, shared 5% warmup/cosine, no EMA, final epoch fixed. No score from the validation sweep selects a verifier epoch. Log per-source training losses, positive rank, margin, gradient scale, lengths, peak memory and elapsed. Pre-encode IDs, never recompute graphs every epoch.

```text
v_j = linear(dropout(CLS_j))                 # raw logit; τ=1
L_list = −v_pos + logsumexp(v_1 … v_8)
L_pair = mean_{j ≠ pos} max(0, .50 − v_pos + v_j)
L = mean_groups(L_list + .20 L_pair + λ KL(q || softmax(v)))
λ = 0 for both main arms
```

Optional later training-only ablation: λ=.05, `q = softmax(T_count,chirality(candidate,train_positive)/.10)` with sparse radius-2 Morgan counts. Never compute q from evaluation references for inference. KL can reward near-identical wrong counts, so it is off. A cross-encoder can improve matching but still learn shortcuts, miss implicit chemistry, or reorder correct LM hits downward.

### 3.5 Four-signal fusion and precommitment

One candidate bank per search width; re-encode unique canonical candidates once with M1 + frozen v3, no unknowns or truncation. Use these **raw** signals per candidate j:

```text
L_j = logp_j / length_j^.6                 # already normalized if returned by decode_beam
C_j = cosine(t_v3, projected standardized M1 μ of decoded j)
B_j = sum_{l != j} bit-Morgan-Tanimoto(j,l) / max(1,K−1)
V_j = clip((v_j − mean_usable(v)) / max(pop_sd_usable(v), .25), −3, 3)
S_j = .25 L_j + 1.00 C_j + b B_j + d V_j
```

Retain duplicate mass, invalid comparisons zero in B. Score valid re-encodable candidates only when present. If none, choose first valid by LM; if none valid, empty prediction. One usable candidate wins directly. On verifier abstention set V=0 for the **entire prompt** and keep the same b as in that arm. Ties by original beam order. Center/scale V within prompt only, not over test examples. Keep historical raw LM/cosine/MBR to avoid magnifying tiny cosine differences. No gold, training-set lookup or prompt-specific hand rules. **Default four-signal tuple (.25, 1, .10, .05)** is a starting recipe, not an empirically locked result.

1. Compute three-signal control at each width with `b ∈ {0,.10,.25}`, `d=0`. Also report unchanged M5 (.25,1,.10,0). For symbols evaluate `b ∈ {0,.10,.25}` × `d ∈ {.025,.05,.10}`. Exactly 12 settings/width; do not expand once results appear. Evaluate the matched no-symbol arm at the selected symbol coefficients and separately its same-grid best as a diagnostic, not an additional deployment contender.
2. Only the first 512 eligible ChEBI validation rows may set weights. Within each arm maximize `J=E+strict M`, tie by more exact, smaller d then b. Log the whole surface. At each width admit the positive-d arm only for **≥5 additional hits**, strictly higher J and M no worse than control minus .002. Otherwise retain the control and publish the failed verifier contrast. b=0 is deliberately allowed to test whether consensus helps; call it an ablation, not a four-nonzero-signal win.
3. Switch from the admitted width-10 rule to width 16 only for **≥5 further selected hits**, higher J, M drop ≤.002, validation end-to-end ≤1.6× and projected full scoring within the remaining clock. Width 16 need not contain width 10. Report oracle even if width 16 loses. Paired bootstrap on validation is descriptive after selection, not a confirmatory test.
4. Atomically publish `runs/stage6_verifier/weights.json` with width, α, four coefficients, fallback/mask and V normalization, eligibility, validation IDs, metrics version, the best control and positive-d tuples at the chosen width even if the latter failed admission, the single production choice, all component/checkpoint/bank/config/descriptor hashes, seed, code revision and timestamp. Write SHA-256 to a separate lock **before** opening any test or PCDes prompts for scoring. Require hash identity for both external subsets and probes. Do not rerun a grid, fit a temperature or pick a checkpoint on those outputs.

### 3.6 T4 capacity, deadline and recovery

**Training cost model.** M5 `history[].seconds` means are 460.74 s broad / 96.25 s hard for alignment and 633.17 / 153.48 for hybrid. They exclude most validation/checkpoint overhead. Peaks were 10,535/10,539 and 10,916/10,857 MiB allocated, not total device use. The v2 hybrid phase clocks were 1,944.0 and 6,575.8 s; job total 142.6 min. The following is a planning ledger for a **fresh** runtime, not a promise of throughput.

| Serial budget item | Minutes | Cumulative | Basis / included work |
|---|---:|---:|---|
| SSD, environment, M0/M1, corpus rebuild, deny lists, views, caches & negative prep | 28 | 28 | Unmeasured allowance; 431 changing pages, M1 replay and mutation CPU are critical risks. |
| v3 alignment + export | 86 | 114 | `(6×460.74×166910/172030 + 22×96.25×23967/26015)/60 ≈ 77.2` train + 8.8 checks/I/O. 10+35 at full size = 132.9 before overhead. |
| MLP v3 | 3 | 117 | 60 epochs, deferred candidate decoding. |
| Matched short Flow | 21 | 138 | 30 epochs + validation. |
| Hybrid v3 | 182 | 320 | Conservative `(8×633.17 + 30×153.48×30606/26015)/60 = 174.7` train + 7.3 checks/I/O. D mining charged below even though interleaved. |
| Verifier incl. D bank + matched control | 64 | 384 | 10 min D decode, 6 min CPU assembly, 40 min optimization, 8 min validation/verifier sweeps. |
| Final scoring, reports, verified pull | 31 | **415** | 6 min validation B10/B16 decode, 10 min locked test + PCDes/probe bank, 5 min pair inference, 7 min priors/retrieval/FCD, 3 min backup. Allocation, not measured. |

Cumulative column is **accounting order**. Physically charge D mining immediately after broad-3 and validation bank generation before fusion. The 305-minute reserve is for throughput, downloads, preemption, diagnostics and verified backup, not for tuning on external outcomes. The unchanged 12 h allocation is not guaranteed by Colab.

**Calibrate before committing to the clock.**

- Verifier training: 2 arms × 8,192 × 8 × 2 = 262,144 pair presentations. Forty minutes requires **109.23 pairs/s** sustained including accumulation. Profile the first 100 updates after 10 warmups and a long-sequence bucket. At <110/s, project both arms with measured rates; if needed predeclare **one epoch for both** from identical starts before consuming any validation score. Do not quietly omit the control. D bank needs 5.12 prompts/s in its 10 minutes; final locked hybrid bank needs ~6.44 prompts/s for 3,273+583+8 in ten minutes. Include re-encoding and host processing in these timers.
- Verifier-only test inference at **180 pairs/s assumed end to end**: 32,730 / 180 = **181.8 s (3.03 min)** or 52,368 / 180 = **290.9 s (4.85 min)**. Required for ≤300 s: 109.1 or 174.56/s. At 100/s: 5.46 or 8.73 min. PCDes adds 5,830 or 9,328 pairs once, not twice; allow ~32/52 s extra at 180/s (+probes). For width 16 this exceeds the five-minute combined allowance unless throughput is higher or caching saves time. Measure rather than assert “3–5 min”: 32 warm-up and ≥200 timed batches on training/validation, synchronize CUDA, log p50/p95, padded length histogram, cache hit rate, RDKit/tokenization, GPU and wall separately. Start inference at 64 pairs (32 for >256 positions), cap 16,384 padded tokens, no gradients, length-bucket and deduplicate within prompt. Reference-independent timing only.
- Soft memory tripwires: 11,264 MiB alignment/verifier, 12,288 MiB hybrid. Log allocated, reserved, retries and free memory. Preflight worst legal lengths. Enable non-reentrant activation checkpointing first; retry a whole unstepped update with restored RNG/grad state. If necessary hybrid 32×4, verifier 2 groups×4 then 1×8. Do not split a list or silently turn 128-way InfoNCE into 64-way losses; stop/replan if checkpointed 128 cannot fit. Never co-reside training models or CPU FCD with a memory-heavy optimizer job. Time-gate optional external work first, then reduce both verifier arms symmetrically as above. If projected >420 min report actual overrun and use reserve; checkpoint and prioritize locked core evaluation/pull before minute 660, with last 60 min protected. No shortened run relabeled as full.
- Disk: require ≥35 GiB free at setup; budget ≤10 GiB source/cache/downloads, ≤9 GiB v3 latents, ≤10 GiB rolling checkpoints incl. atomic temporary writes, ≤2 GiB score banks/logs, ≥4 GiB free headroom. Sequence cache upper bound for 23,967+3,274 rows at 160×768×2 bytes ≈6.24 GiB; append test only after lock (~.75 GiB). PubChem pooled vectors ~59 MiB and predicted slots ~176 MiB, **not** 120k padded sequence tensors. Stream host shards, do not accumulate all hidden states or logits. Monitor `df` before every phase/atomic replacement; pause before exceeding quota. Keep only latest + best + active boundary/candidate until verified; no epoch archive, no concurrent copies of old sequence caches, no deleting unrelated data.

**Operational contract for the later implementation.** Edit locally only. Each new entry point supports `--smoke-test` using `configs/smoke_cpu.yaml`, synthetic CPU two steps, zero downloads. Require `pytest -q tests/test_smoke.py` plus targeted tests green locally before each sync/run. Sync one-way with `scripts/sync_to_colab.sh`, WSL `COLAB_SSH=colab`, source `scripts/colab_env.sh` (honor override, default `/content/t2s_work`, Drive fallback only per AGENTS). Keep HF/Torch caches under that root. Use `scripts/run_remote_tmux.sh` and `$WORK_ROOT/logs/<run>.log` for every long job, not interactive SSH.

Every trainer supports `--auto-resume` and explicit `--resume`. Atomic `latest.pt.tmp` → `os.replace` → `latest.pt` at epoch boundary and at most 500 updates apart on long epochs: model, EMA if applicable, optimizer, scaler, scheduler, epoch, global_step, best_metric, config, phase, accumulation boundary, sampler/permutation cursor, replay cycle, Python/NumPy/CPU/CUDA RNG, budget used, best and D-bank hashes. Never admit D on a partial bank. Reject source/hash/config mismatch, atomically publish best and `runs/<run>/metrics.json` with history and completion flags. Resume score shards by ordered prompt-ID range and dependency hashes. Test an interrupted/resumed run, stale lock rejection and fallback paths. Surviving disk is necessary: **auto-resume does not restore a destroyed ephemeral VM**. Add reviewed M6 allowlists to the existing verified restore/pull workflow before launch. Use `scripts/pull_artifacts.sh runs` exclusively to `E:\t2s_artifacts` for metrics, manifests and best checkpoints only. No datasets, banks, latest states or caches to Windows; no large files on C: or WSL root. Never commit generated binaries.

### 3.7 Evaluation, error attribution and paper claims

**Ablations on validation.** Fixed first 512 and order. Greedy with and without predicted memory; raw, legacy fusion, v3 three-signal, joint SMILES-only, joint + descriptors, and oracle on identical banks. For the winning weights mask each signal at inference and separately hide formula/count, stereo or functional-group fields (diagnostics only, not matched retraining). Report paired fixes and regressions, not just net. Compare prior arms under identical M1/v3; report both retrieval directions on full pools. Track early checkpoints on the retention panel without selecting on it. Keep optional causal training forks outside this budget.

**Diagnostic partition.** For each selected output, exclusive priority: invalid/empty → exact isomeric → same connectivity after stereo removal (missing/extra/changed stereo subtypes; retain isotope and charge) → formula match but wrong connectivity → formula mismatch (flag C±1/±2, other element errors, charge, fragments). Also log formula/count absolute errors, stereo assignment coverage, E/Z, count and chirality-sensitive fingerprints, oracle-any vs oracle-scorable, and LM→fusion rescues/damage. Stratify by prompt cues, heavy atoms, length and domain. Never pass these labels to the scorer.

**Locked evaluations.**

- ChEBI `test_len256` (3,273) and `test_rdkit` (3,300): **`test_previously_seen: true`**; one shared prediction trace + one failed conversion and 26 overlength empty outputs. No target-length sorting or gold assistance. Score predeclared raw/three/four-signal arms on the one locked production bank and the paired standalone priors. Repeat [the same eight prompts](M3_RESULTS.md#eight-hand-written-probes) from [PROMPTS](../scripts/sample_and_eval.py) in order with [the original targets](../scripts/eval_hybrid_v2.py); show SMILES, exact, connectivity, stereo, formula and bank availability. Not verified unseen.
- PCDes: no fitting, no in-domain checkpoint choice, no prompt edits. One locked run on 583, slice identical outputs to 570. Recompute retrieval within each separate pool. Prior aggregate results are known: **zero-shot transfer, not a newly blind dataset**. Digest mismatch or residual collision invalidates the disjoint label; do not silently shrink a denominator.
- For every corpus generation arm: count, coverage, RDKit validity, distinct-valid uniqueness, distinct-valid novelty vs canonical ChEBI train_no_leak (also report separately vs paired train union), exact count/rate, MACCS/RDK/bit-Morgan FTS with zero invalids, unsmoothed character BLEU-2/4, Levenshtein and FCD if installed (valid outputs vs all references, null + reason otherwise). Add InChI exact and valid-pair sparse count Morgan as **compatibility** metrics. T→M and M→T paired R@1/5/10, pool labels and ties; no retrieval confused with generation. For tiny probe examples give rows rather than interpret unstable distribution scores. Publish one-seed status, prompt-paired 10k bootstrap intervals with duplicate descriptions clustered, discordant exact counts and exact McNemar on independent pairs where appropriate. If a historical trace cannot be reproduced, report unpaired aggregate deltas only. No oracle FCD or post-test model selection.

**Optional second external holdout: conditional yes, not certified today.** [L+M-24 §4](https://aclanthology.org/2024.langmol-1.1.pdf) tests functional/property combinations, often admitting many solutions. The [official repository](https://github.com/language-plus-molecules/LPM-24-Dataset) and [HF eval-molgen viewer](https://huggingface.co/datasets/language-plus-molecules/LPM-24_eval-molgen) need reconciliation: the paper reports 21,839, the viewer ~21.8k under a split named `train` with caption/molecule/properties. Verify revision, license, labels, split semantics and file hashes on Colab **before** reserving rows; no eligibility counts inferred here. If clean, reserve lowest SHA-256(revision:source_index) 512 eligible unique key/text rows before M6; exclude ChEBI all splits, PubChemSTM, M1, PCDes, cross-source duplicate prompts, failures, length/OOV. Protect these keys from M6 negatives and recheck against final training manifests. If fewer than 512 or unclear provenance, skip. Only caption enters scorer; reference and properties stay sealed. Report as a **filtered functional transfer pilot**, with structure metrics per the [released reference scorer](https://github.com/language-plus-molecules/LPM-24-Dataset/blob/main/final_evaluation/molgen/scorer.py) where reproducible. Treat single-reference E as secondary; independently score only explicitly checkable constraints with a preregistered rule set, not as an official property score. This is not an official leaderboard score. Extra ≤10 min from reserve only.

[ChEBI-20-MM](https://huggingface.co/datasets/liupf/ChEBI-20-MM) expands the same base, not independent. [Mol-Instructions](https://arxiv.org/html/2306.08018v3) and [PubChem324k](https://aclanthology.org/2023.emnlp-main.966v2.pdf) draw on PubChem; the latter’s 2,000 test pairs are an alternative only after the entire overlap audit and new preregistration. Source disjointness is not implied by a different dataset name.

<a id="4-handoff"></a>

## 4. Handoff and explicit success criteria

**Point scenarios for planning, not expected values estimated from a fitted model.** No local observation identifies an exact future gain. On the *unchanged* M5 validation bank, net capture of 11/22/33 of the 111 missed hits would give 146/157/168 of 512 (28.52/30.66/32.81%). A new bank can lose as well as gain coverage.

| Endpoint | Measured M5-2 | Planning target | Change required |
|---|---:|---:|---:|
| Validation availability | 246/512 | 267/512 (52.15%); stretch 282 | +21; stretch +36 |
| ChEBI eligible, M6-1 three signals | 809/3,273 | 850 (25.97%), M .6700 | +41, +1.25 pp, M +.0109 |
| ChEBI eligible, final Option C | 809/3,273 | 940 (28.72%), M .6800 | +131, +4.00 pp, M +.0209 |
| PCDes strict, locked final | 10/570 | 13 (2.28%), M .2900 | +3, +.53 pp, M +.0186 |

The 90-hit verifier increment in that scenario would require ~2.75 pp net on test, or about 13% of an M5-validation-sized gap **if** the same gap transferred. It may be zero or negative. PCDes counts are particularly noisy; do not require those targets for model selection. Report retrieval and BLEU direction even when they regress.

**Decision to publish:** lead with the costed, split-audited **selection** experiment: does joint verification improve fixed-bank recovery, and do candidate descriptors add anything over SMILES alone? Distinguish this from the schedule’s coverage gain. Do not claim the first chemical verifier, a state-of-the-art result across incompatible metrics, elimination of stereo errors, or proof that replay prevented forgetting. An honest negative result with measured availability, rescues and failures is preferable to a wider oracle presented as deployable accuracy.

**Status:** research complete; no training, remote sync, model changes, new dataset or commit. To revert this review document remove only `docs/M6_RESEARCH.md`. The four audited inputs remain unchanged.
