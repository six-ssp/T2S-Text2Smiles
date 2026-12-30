#!/usr/bin/env bash
# Source on the A800 only. Keep model, compiler and scratch caches on the data volume.
export WORK_ROOT="${WORK_ROOT:-/root/autodl-tmp/t2s_work}"
export PATH="/root/miniconda3/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com HF_HOME="$WORK_ROOT/hf_cache" TORCH_HOME="$WORK_ROOT/torch_cache"
export TMPDIR="$WORK_ROOT/tmp" XDG_CACHE_HOME="$WORK_ROOT/cache"
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export SCIBERT_PATH="$HF_HOME/hub/models--allenai--scibert_scivocab_uncased/snapshots/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1"
mkdir -p "$TMPDIR" "$WORK_ROOT/logs" "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME"
