#!/usr/bin/env bash
# Start via scripts/colab_job.sh m6_1 'bash scripts/m6_1_run.sh' after m61_prepare.
# M6-1B: scripts/colab_job.sh m6_1b 'bash scripts/m6_1_run.sh m5_v2'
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
lineage=${1-m6_v3}
case "$lineage" in
  m5_v2)
    stage m6_pooled python scripts/m6_pooled.py
    ;;
  m6_v3)
    stage stage6_align_v3 python scripts/train_align_v3.py --auto-resume
    if [[ ! -s "$WORK_ROOT/latent_cache/stage6_align_v3/manifest.json" ]]; then
      stage cache_latents_v3 python scripts/cache_latents_v3.py
    fi
    stage stage6_mlp_v3 python scripts/train_mlp_baseline.py --v3 --auto-resume
    stage stage6_flow_control python scripts/train_flow_prior.py --v3 --auto-resume
    ;;
  *) echo "Unknown prior lineage: $lineage" >&2; exit 2 ;;
esac
stage stage6_hybrid_v3 python scripts/train_hybrid_v3.py --prior-lineage "$lineage" --auto-resume
stage stage6_m6_1 python scripts/eval_m6_1_val.py --prior-lineage "$lineage"
if [[ $lineage == m5_v2 ]]; then
  # Emit readiness before CPU tests so the locked client can back up immediately.
  echo "[M6-1B] ready for pull m6_1b"
  testdir=$(mktemp -d "$WORK_ROOT/.pytest_tmp.XXXXXXXX")
  trap 'rm -rf -- "$testdir"' EXIT
  stage m61b_verify env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q --basetemp="$testdir"
fi
df -h /content
cat /proc/uptime
