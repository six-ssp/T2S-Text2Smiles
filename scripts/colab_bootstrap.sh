#!/usr/bin/env bash
# Run once per fresh Colab session inside /content/T2S-Text2Smiles.
# Sets up Google Drive persistence directories, caches, and minimal packages.

set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/T2S-Text2Smiles}"
REPO_DIR="${REPO_DIR:-/content/T2S-Text2Smiles}"

echo "[bootstrap] Checking GPU..."
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true

if [ ! -d "/content/drive/MyDrive" ]; then
  echo "[bootstrap] WARNING: Google Drive is not mounted at /content/drive/MyDrive!"
  echo "            Mount it in the Colab notebook first so checkpoints survive disconnects."
else
  mkdir -p "${DRIVE_ROOT}"/{data,checkpoints,latent_cache,hf_cache,torch_cache,runs,logs}
  echo "[bootstrap] Drive workspace ready at ${DRIVE_ROOT}"
fi

export HF_HOME="${DRIVE_ROOT}/hf_cache"
export TORCH_HOME="${DRIVE_ROOT}/torch_cache"

echo "[bootstrap] Installing minimal requirements (keeping Colab's native PyTorch/CUDA)..."
pip install -q -r "${REPO_DIR}/requirements.txt"
pip install -q -e "${REPO_DIR}" --no-deps

if ! command -v tmux >/dev/null 2>&1; then
  apt-get -qq update && apt-get -qq install -y tmux
fi

echo "[bootstrap] Running zero-download smoke test..."
pytest -q "${REPO_DIR}/tests/test_smoke.py"
echo "[bootstrap] Bootstrap complete."
