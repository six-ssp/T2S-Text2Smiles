# Reproducibility

[Overview](../README.md) · [Architecture](ARCHITECTURE.md) · [Benchmarks and exclusions](BENCHMARKS.md)

There are two levels of reproduction. **The offline CPU checks run from a checkout with dependencies installed.** Replaying the published training and evaluation also requires a provisioned Linux workspace with specific upstream files. This repository distributes source and recipes, not datasets, pretrained weights, optimizer states or historical prediction traces. A fresh fit with the same seed is not guaranteed to reproduce the archived bytes.

## 1. Install and check the environment

Run from the checkout root. Use Python 3.10 or newer with a compatible PyTorch build. Keep a native accelerator build if one is already installed. The examples below use Bash.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
python - <<'PY'
import sys
from importlib.metadata import version
assert sys.version_info >= (3, 10)
for package in ("torch", "numpy", "rdkit", "selfies", "pyyaml", "pytest"):
    print(package, version(package))
import t2s
print(t2s.__file__)
PY
```

The requirements file is not a frozen environment. Record package versions and the Git revision with your run. The corpus manifest includes RDKit, SELFIES and PyArrow versions. The descriptor schema includes the RDKit version. Version differences can invalidate a seal even when an aggregate metric looks similar.

## 2. Run offline checks

```bash
python pipelines/evaluate.py --help
python pipelines/evaluate.py --benchmark chebi20 --smoke-test
python pipelines/evaluate.py --benchmark pcdes --smoke-test
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python -m pytest -q tests/test_smoke.py
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python -m pytest -q
```

The evaluation checks build tiny models, select a synthetic policy, verify the lock and replay the result. They do not estimate benchmark quality. To inspect individual stages:

```bash
python pipelines/prepare_corpus.py --smoke-test
python pipelines/train_vae.py --smoke-test
python pipelines/train_align.py --benchmark chebi20 --assess-and-cache --smoke-test
python pipelines/train_generator.py --benchmark chebi20 --smoke-test
python pipelines/train_verifier.py --benchmark chebi20 --smoke-test
```

Each command uses its own temporary state. A smoke run is never a production resume.

## 3. Provision the research workspace

The following commands are for the original production layout, not an arbitrary workstation. The checked programs require Linux process locks, a specific absolute data mount, a separate writable restart volume, symbolic links, and shared memory for temporary PCDes restarts. The reference fits used one 80 GB accelerator with native mixed-precision support. The generator alone peaked at about 61,000 MiB. Allow at least 32 GiB of free data space before fetching additional sources and preserve the 12 GiB reserve. Use a persistent terminal session such as `tmux` and run one stage at a time.

**Inputs that must already exist:**

| Required input | Why it is needed |
|:--|:--|
| ChEBI-20 `train_no_leak.jsonl`, `val.jsonl`, `test_rdkit.jsonl` and training views | Pinned split membership and training-only vocabulary policy |
| PCDes source files and panel manifest | Original line numbers, checksums and the ordered transfer panels |
| Clean PubChemSTM archive, earlier corpus manifest, canonical paired/unlabeled rows and source archives | Retention panels, held identities and additional training candidates |
| Selected representation artifacts, reports, latent statistics and verified spelling views | Later stages require their exact digests, not just matching dimensions |
| Earlier comparison reports, policies and ordered prediction traces | ChEBI evaluation verifies paired historical comparisons. PCDes evaluation also requires the archived ChEBI branch's zero-shot trace and report. |

The [archive index](archive/README.md) identifies the source and execution records. A matching article, dataset name or checkpoint filename is not sufficient. Do not replace a missing historical trace with a new prediction or edit a digest to accept different inputs.

Use a dedicated environment. Read the required mount from the [compatibility adapter](../scripts/mainline_backend.py) rather than duplicating its platform-specific path. The checks below do not create a missing data mount.

```bash
set -euo pipefail
export WORK_ROOT="$(python -c 'from scripts.mainline_backend import WORKSPACE; print(WORKSPACE)')"
test -d "$WORK_ROOT/data/chebi20"
test -d "$WORK_ROOT/data/pcdes"
test -d "$WORK_ROOT/data/pubchemstm"
test "$(realpath "$WORK_ROOT")" = "$WORK_ROOT"
test "$(stat -c %d "$WORK_ROOT")" != "$(stat -c %d /root)"
df -h "$WORK_ROOT" /root /dev/shm
export HF_HOME="$WORK_ROOT/hf_cache" TORCH_HOME="$WORK_ROOT/torch_cache"
export TMPDIR="$WORK_ROOT/tmp" XDG_CACHE_HOME="$WORK_ROOT/cache"
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$WORK_ROOT/logs"
python -m pip install pyarrow==18.1.0
python - <<'PY'
import torch
from importlib.metadata import version
for package in ("transformers", "pyarrow", "fcd_torch"):
    print(package, version(package))
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory)
PY
git rev-parse HEAD
python -m pip freeze > "$WORK_ROOT/logs/environment.txt"
```

The corpus and backbone steps can retrieve missing pinned additions from the configured mirror. They do not download or rebuild all prerequisite archives. Once the backbone is available the training loaders resolve it locally.

## 4. Build the corpus and fit the shared representations

The public YAML files are **checked mirrors**, not a second configuration system. `--config` compares parsed values with the production recipe before launch. The underlying programs retain the original filenames, project metadata and source hashes. The verifier mirror reflects the effective large-encoder override. PCDes-specific schedules are applied by its training code; see [Architecture](ARCHITECTURE.md).

```bash
shared=configs/mainline/corpus_and_vae.yaml
python pipelines/prepare_corpus.py --config "$shared"
```

Before training, verify the published manifest and admission counts. This strict check is for replication of the reported corpus, not for a new dataset.

```bash
python - <<'PY'
import hashlib, json, os
from pathlib import Path
runs = Path(os.environ["WORK_ROOT"]) / "runs"
expected = "4b23cbb51b2edb0746357dd5e6c6fd5885bc8b84d4a1fec03c2b4719a8b12711"
matches = [p for p in runs.glob("*/manifest.json") if hashlib.sha256(p.read_bytes()).hexdigest() == expected]
assert len(matches) == 1, "Missing or ambiguous corpus seal"
m = json.loads(matches[0].read_bytes())
assert m["complete"] and not m["smoke"]
assert (m["paired_count"], m["unlabeled_count"], m["vocab_size"]) == (1075000, 1050375, 950)
assert m["overlap"] == {pool: dict(inchikeys=0, connectivity=0, cids=0) for pool in ("paired", "unlabeled")}
print(m["filtering"], m["split_counts"])
PY
python pipelines/train_vae.py --config "$shared" --auto-resume
python pipelines/train_align.py --benchmark chebi20 --config "$shared" --auto-resume
export HF_HUB_OFFLINE=1
```

The first command fits the 64 × 32 posterior and exports population moments. The alignment command checks the pinned large backbone, fits both phases and selects the bidirectional retrieval winner. To reproduce the separate **representation assessment**, add `--assess-and-cache` to the alignment invocation. This optional step reads held-out molecules for reconstruction and retrieval, then exports training, validation and retention text features, not test features. It does not choose generation weights.

## 5. Train the generator and both verification arms

```bash
python pipelines/train_generator.py --benchmark chebi20 \
  --config configs/mainline/generator_chebi20.yaml --auto-resume
python pipelines/train_verifier.py --benchmark chebi20 \
  --config configs/mainline/verifier.yaml --auto-resume
```

The generator command first audits supervised keys and enumerates spellings. It trains the shared broad phase and then ChEBI refinement. Preserve **both** selected EMAs. The verifier command trains complementary fold generators, mines folds A and B, then trains the RDKit and SMILES-only arms from identical initializations. For a staged run use these commands **instead of** the combined verifier command:

```bash
for fold in A B; do
  python pipelines/train_verifier.py --benchmark chebi20 --mine "$fold" --auto-resume
done
for arm in rdkit smiles; do
  python pipelines/train_verifier.py --benchmark chebi20 --arm "$arm" --auto-resume
done
```

## 6. Lock validation before opening generation test prompts

```bash
chebi_key=$(python pipelines/evaluate.py --benchmark chebi20 --validate)
[[ "$chebi_key" =~ ^[0-9a-f]{64}$ ]]
printf 'ChEBI-20 policy: %s\n' "$chebi_key"
python pipelines/evaluate.py --benchmark chebi20 --locked "$chebi_key"
```

`--validate` selects the pure rule and three rerankers using only the first 512 eligible validation prompts. It writes `validation.json` and `weights.json` with a separate `weights.lock.sha256`. The CLI verifies the bytes before printing the digest to stdout. This is the **policy** digest, not a neural checkpoint digest. The policy also binds validation results, source files, training outputs and a timestamp. A new run can legitimately produce a different digest.

`--locked` checks the requested digest against the file and seal. The evaluator rechecks provenance, policy rules and validation cursors before held-out scoring. The same invocation resumes or verifies an existing trace. It does not rerun selection. The ChEBI evaluation also writes zero-shot scores on the 583 and 570 panels.

## 7. Adapt to PCDes and lock independently

Use a workspace with the **original broad EMA** and the historical zero-shot comparison files. A newly timestamped ChEBI policy cannot substitute for the pinned comparison. The PCDes alignment command first audits the physical split and builds the supervised view cache. Generator training restarts from broad, not from the ChEBI-specific winner.

```bash
python pipelines/train_align.py --benchmark pcdes --config configs/mainline/corpus_and_vae.yaml --auto-resume
python pipelines/train_generator.py --benchmark pcdes --auto-resume
python pipelines/train_verifier.py --benchmark pcdes --config configs/mainline/verifier.yaml --auto-resume
pcdes_key=$(python pipelines/evaluate.py --benchmark pcdes --validate)
[[ "$pcdes_key" =~ ^[0-9a-f]{64}$ ]]
printf 'PCDes policy: %s\n' "$pcdes_key"
python pipelines/evaluate.py --benchmark pcdes --locked "$pcdes_key"
```

The PCDes scorer decodes the 3,000 physical test prompts once. All other reported panels are indexed views of that trace. The separate retrieval evaluation ranks each named gallery.

## Outputs, checksums and recovery

Production stdout and stderr append to `$WORK_ROOT/logs/<task>.log`. The adapters keep the original storage layout. To verify a completed report and locate its run directory without guessing filenames, set `BENCHMARK` to `chebi20` or `pcdes`:

```bash
BENCHMARK=chebi20 python - <<'PY'
import json, os
from pathlib import Path
from scripts.mainline_backend import REPORTS, check_seal
root, name = Path(os.environ["WORK_ROOT"]), os.environ["BENCHMARK"]
folder = root / "runs" / REPORTS[name]
key = check_seal(root, name)
digest = check_seal(root, name, metrics=True)
report = json.loads((folder / "metrics.json").read_bytes())
assert report["complete"] and report["weights_sha256"] == key
print(folder, key, digest, sep="\n")
PY
```

Reference SHA-256 values identify the archived run, not replacement values for the live validation command.

| Artifact | SHA-256 |
|:--|:--|
| Corpus manifest | `4b23cbb51b2edb0746357dd5e6c6fd5885bc8b84d4a1fec03c2b4719a8b12711` |
| Identity deny list | `c510b51e46f0324d63be36c6a09cd64c5510eb8689a91f26789f3a013da7fc04` |
| Molecular EMA | `262ef6af65616a2c71b4875c2b4b3071e6ec94c1506d1c40169eaa95383ab7e2` |
| Latent statistics | `a95cdb63028472e57023fdc3240562580fec324783b029a0f903c237057b847a` |
| Shared aligner | `24b90b5b35f1af0b32e192eb8449f51691c3755705b46a5e6a828377a561d1de` |
| Broad generator | `870f19a680f844ca94532170c32dda200d094f10dd11a445d2e7cb4a6f5ffb7c` |
| ChEBI generator | `e0c7952d89e100ebe67bc161f8b35a2362dfe3eb67028fff6808b0002a2d8e7e` |
| ChEBI policy | `3174cd67a335dd69bfa1a932add88a575eed005abafaabf7a0d1dd1a6a144253` |
| ChEBI metrics | `8c067ca32d7e6db697c9ea9affbc406707c4bb98df6ab742db49ca6bfa6bf6e2` |
| PCDes generator | `91770885561bda21d28299573065e55bf37fb7f25dfef325b78eb3f6ff1a762b` |
| PCDes policy | `1738e3274eaf6b159a8f6a9ed11fb622202ae35cc0494375d490d9336f98226d` |
| PCDes metrics | `4be7e37ea979bf42a426f19bbd106862ef91e8db0db7a112e441b7a514a222f1` |

After interruption, repeat the same command with `--auto-resume` or pass `--resume PATH` to one training job (select `--arm` for a verifier). A winner is not a restart state. Preserve the checkpoint, optimizer, scheduler, scaler, random state, EMA where applicable, source bytes and run metadata. Some temporary PCDes restarts survive session loss but not a machine reset. If a hash check fails, restore the matching original artifact or stop. Never delete a lock to force a second test selection.
