#!/usr/bin/env bash
# Launch from WSL via bash scripts/a800_job.sh run m7_pipeline 'bash scripts/m7_1_run.sh'
# Resumes in place. Does not touch old checkpoints, remove optimizers, or run sealed evaluations.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/a800_env.sh
: "${TMUX:?M7 runs require tmux}"
[[ $WORK_ROOT == /root/autodl-tmp/t2s_work ]]
exec 8>"$WORK_ROOT/logs/m7_1.lock"
flock -n 8 || { echo "M7 already active"; exit 1; }
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

stage() {
    local name=$1 log="$WORK_ROOT/logs/$1"
    shift
    df -h / /root/autodl-tmp
    echo "[$(date -u +%FT%TZ)] $name $*"
    exec 7>"$log.lock"
    flock -n 7
    echo running > "$log.exit"
    if "$@" 2>&1 | tee -a "$log.log"; then
        echo 0 > "$log.exit"
        echo "[$(date -u +%FT%TZ)] $name exit=0"
        exec 7>&-
    else
        local status=$?
        echo "$status" > "$log.exit"
        exit "$status"
    fi
}

test -s "$WORK_ROOT/data/m7_corpus/manifest.json"
stage m7_vae_large python scripts/train_chem_vae_v3.py --auto-resume
# Host advertises 112 logical CPUs but this container has a 14-core CFS budget.
stage m7_align_v4 python scripts/train_align_v4.py --workers "${M7_EDIT_WORKERS:-14}" --auto-resume
stage m7_mlp_v4 python scripts/m7_priors.py --auto-resume
stage m7_hybrid_v4 python scripts/train_hybrid_v4.py --auto-resume
stage m7_eval python scripts/eval_m7_1_val.py
stage m7_summary python scripts/m7_summary.py
df -h / /root/autodl-tmp
