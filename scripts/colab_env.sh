#!/usr/bin/env bash
# Source on Colab, never on the WSL client.
if [[ -z ${WORK_ROOT:-} && ! -d /content/t2s_work && -d /content/drive/MyDrive ]]; then
  WORK_ROOT=/content/drive/MyDrive/T2S-Text2Smiles
fi
export WORK_ROOT="${WORK_ROOT:-/content/t2s_work}"
export HF_HOME="$WORK_ROOT/hf_cache" TORCH_HOME="$WORK_ROOT/torch_cache"
export PYTHONUNBUFFERED=1
