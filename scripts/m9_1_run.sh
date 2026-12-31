#!/usr/bin/env bash
# A800 only. A retry revalidates upstream state and never reselects on test.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/a800_env.sh
: "${TMUX:?Use bash scripts/a800_job.sh run m9_1 ...}"
[[ $WORK_ROOT == /root/autodl-tmp/t2s_work && $(realpath "$WORK_ROOT") == "$WORK_ROOT" ]]
export HF_HUB_DISABLE_PROGRESS_BARS=1
exec 8>"$WORK_ROOT/logs/m9_suite.lock"
flock -n 8

stage() {
    local name=$1 log="$WORK_ROOT/logs/$1" status=0
    shift
    df -h "$WORK_ROOT"
    [[ $(df -B1 --output=avail "$WORK_ROOT" | tail -1) -ge $((13*1024**3)) ]]
    echo "[$(date -u +%FT%TZ)] $name revision=${T2S_REVISION:-unknown} $*"
    echo running > "$log.exit"
    "$@" 2>&1 | tee -a "$log.log" || status=$?
    echo "$status" > "$log.exit"
    echo "[$(date -u +%FT%TZ)] $name exit=$status"
    return "$status"
}

case ${1:-all} in
    all)
        stage m9_pytest env HF_HUB_OFFLINE=1 python -m pytest -q
        stage m9_corpus python scripts/prepare_m9_corpus.py
        ;;
    prepared)
        [[ $(cat "$WORK_ROOT/logs/m9_pytest.exit") == 0 ]]
        [[ $(cat "$WORK_ROOT/logs/m9_corpus.exit") == 0 ]]
        ;;
    *) echo 'usage: m9_1_run.sh [all|prepared]' >&2; exit 2 ;;
esac

stage m9_vae_xl python scripts/train_vae_m9.py --auto-resume
stage m9_backbone python scripts/m9_backbone.py
export HF_HUB_OFFLINE=1
stage m9_align_v5 python scripts/train_align_v5.py --auto-resume
stage m9_eval python scripts/eval_m9_1.py
df -h "$WORK_ROOT"
