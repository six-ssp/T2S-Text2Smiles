#!/usr/bin/env bash
# Start via scripts/colab_job.sh m6_1 'bash scripts/m6_1_run.sh' after m61_prepare.
# Resume the same command after a disconnect. No downloads of paired corpora.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/colab_env.sh
: "${TMUX:?M6-1 must run inside tmux}"
mkdir -p "$WORK_ROOT"/{logs,runs/stage6_m6_1}
exec 8>"$WORK_ROOT/runs/stage6_m6_1/pipeline.lock"
flock -n 8 || { echo "M6-1 pipeline already active" >&2; exit 1; }
test -s "$WORK_ROOT/data/m6/splits.sha256"
test -s "$WORK_ROOT/data/m6/m6_negatives.json"

stage() {
  local name=$1
  shift
  df -h /content
  cat /proc/uptime
  echo "[M6-1] $(date -u +%FT%TZ) $name: $*"
  "$@" 2>&1 | tee -a "$WORK_ROOT/logs/$name.log"
  echo "[M6-1] $name exit=0"
}
stage stage6_align_v3 python scripts/train_align_v3.py --auto-resume
# Once downstream fitting has started the exported manifest is part of its lineage.
if [[ ! -s "$WORK_ROOT/latent_cache/stage6_align_v3/manifest.json" ]]; then
  stage cache_latents_v3 python scripts/cache_latents_v3.py
fi
stage stage6_mlp_v3 python scripts/train_mlp_baseline.py --v3 --auto-resume
stage stage6_flow_control python scripts/train_flow_prior.py --v3 --auto-resume
stage stage6_hybrid_v3 python scripts/train_hybrid_v3.py --auto-resume
stage stage6_m6_1 python scripts/eval_m6_1_val.py
df -h /content
cat /proc/uptime
