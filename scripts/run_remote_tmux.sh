#!/usr/bin/env bash
# Launch a long-running training command inside a persistent Colab tmux session over SSH.
# Usage:
#   COLAB_SSH="colab" ./scripts/run_remote_tmux.sh stage1_vae "python scripts/train_chem_vae.py --config configs/default_t4.yaml --auto-resume"

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: COLAB_SSH=<host_or_alias> $0 <session_name> <command_string>"
  exit 1
fi

COLAB_SSH="${COLAB_SSH:?Set COLAB_SSH (e.g. colab or user@host)}"
COLAB_SSH_PORT="${COLAB_SSH_PORT:-22}"
COLAB_REMOTE_DIR="${COLAB_REMOTE_DIR:-/content/T2S-Text2Smiles}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/T2S-Text2Smiles}"

SESSION_NAME="$1"
TRAIN_CMD="$2"
LOG_FILE="${DRIVE_ROOT}/logs/${SESSION_NAME}.log"

SSH_CMD=(ssh -p "${COLAB_SSH_PORT}" -o ServerAliveInterval=30 -o ServerAliveCountMax=6 "${COLAB_SSH}")

"${SSH_CMD[@]}" bash -s -- "${SESSION_NAME}" "${COLAB_REMOTE_DIR}" "${DRIVE_ROOT}" "${LOG_FILE}" "${TRAIN_CMD}" <<'EOF'
set -euo pipefail
SESSION_NAME="$1"
REPO_DIR="$2"
DRIVE_ROOT="$3"
LOG_FILE="$4"
TRAIN_CMD="$5"

mkdir -p "$(dirname "${LOG_FILE}")"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "[remote] Session '${SESSION_NAME}' already exists. Attach or kill it first."
  exit 1
fi

INNER_CMD="cd '${REPO_DIR}' && export HF_HOME='${DRIVE_ROOT}/hf_cache' TORCH_HOME='${DRIVE_ROOT}/torch_cache' PYTHONUNBUFFERED=1 && (${TRAIN_CMD}) 2>&1 | tee -a '${LOG_FILE}'"
tmux new-session -d -s "${SESSION_NAME}" "bash -lc \"${INNER_CMD}\""
echo "[remote] Started tmux session '${SESSION_NAME}'. Log: ${LOG_FILE}"
EOF
