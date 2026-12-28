#!/usr/bin/env bash
# One-way sync from local WSL repo -> Colab SSH workspace.
# Usage:
#   COLAB_SSH="root@<host>" COLAB_SSH_PORT="22" ./scripts/sync_to_colab.sh
# Or with an ~/.ssh/config alias:
#   COLAB_SSH="colab" ./scripts/sync_to_colab.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COLAB_SSH="${COLAB_SSH:?Set COLAB_SSH (e.g. colab or user@host)}"
COLAB_SSH_PORT="${COLAB_SSH_PORT:-22}"
COLAB_REMOTE_DIR="${COLAB_REMOTE_DIR:-/content/T2S-Text2Smiles}"

SSH_CMD="ssh -p ${COLAB_SSH_PORT} -o ServerAliveInterval=30 -o ServerAliveCountMax=6"

echo "[sync] Ensuring remote directory exists: ${COLAB_REMOTE_DIR}"
${SSH_CMD} "${COLAB_SSH}" "mkdir -p '${COLAB_REMOTE_DIR}'"

echo "[sync] Pushing lightweight source files from ${REPO_ROOT} -> ${COLAB_SSH}:${COLAB_REMOTE_DIR}"
rsync -avz --delete \
  -e "${SSH_CMD}" \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '/data/' \
  --exclude '/outputs/' \
  --exclude '/runs/' \
  --exclude '/logs/' \
  --exclude '/checkpoints/' \
  --exclude '/latent_cache/' \
  --exclude '/hf_cache/' \
  --exclude '*.pt' \
  --exclude '*.pth' \
  --exclude '*.ckpt' \
  --exclude '*.zip' \
  --exclude '*.tar.gz' \
  "${REPO_ROOT}/" "${COLAB_SSH}:${COLAB_REMOTE_DIR}/"

echo "[sync] Done."
