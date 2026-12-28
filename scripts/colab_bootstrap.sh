#!/usr/bin/env bash
# Run once in each fresh Colab session.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/colab_env.sh
echo "[bootstrap] WORK_ROOT=$WORK_ROOT"
mkdir -p "$WORK_ROOT"/{data,checkpoints,latent_cache,hf_cache,torch_cache,runs,logs}
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
if ! command -v tmux >/dev/null; then
  apt-get -qq update
  apt-get -qq install -y tmux
fi
tmux -V
python - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
import tempfile

native = {pkg: version(pkg) for pkg in ("torch", "numpy", "transformers")}
print(sys.version, native)
missing = []
for line in Path("requirements.txt").read_text().splitlines():
    pkg = line.partition("#")[0].strip()
    if pkg:
        try:
            version(pkg)
        except PackageNotFoundError:
            missing.append(pkg)
if missing:
    with tempfile.NamedTemporaryFile(mode="w") as pins:
        pins.writelines(f"{k}=={v}\n" for k, v in native.items())
        pins.flush()
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-c", pins.name, *missing])
PY
python -m pip install -q --no-build-isolation --no-deps -e .
python - <<'PY'
from importlib.metadata import version
import numpy, rdkit, selfies, torch, transformers
from rdkit.Chem.inchi import MolToInchiKey
for pkg in ("torch", "transformers", "numpy", "rdkit", "selfies"):
    print(pkg, version(pkg))
print("torch.cuda.is_available()", torch.cuda.is_available())
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PY
pytest -q tests/test_smoke.py
