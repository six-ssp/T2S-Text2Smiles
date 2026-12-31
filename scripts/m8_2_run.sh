#!/usr/bin/env bash
# On A800 only via a800_job.sh run. Safe to retry: consumed stages are
# hash-verified, and panel cursors, not a new search, resume a sealed trace.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/a800_env.sh
: "${TMUX:?Run with scripts/a800_job.sh run}"
[[ $WORK_ROOT == /root/autodl-tmp/t2s_work ]]
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
exec 8>"$WORK_ROOT/logs/m82_suite.lock"
flock -n 8
out=$WORK_ROOT/runs/stage8_m8_2

stage() {
    local name=$1 log="$WORK_ROOT/logs/$1" status=0
    shift
    echo "[$(date -u +%FT%TZ)] $name $*"
    df -h "$WORK_ROOT"
    [[ $(df -B1 --output=avail "$WORK_ROOT" | tail -1) -ge $((16*1024**3)) ]]
    echo running > "$log.exit"
    "$@" 2>&1 | tee -a "$log.log" || status=$?
    echo "$status" > "$log.exit"
    echo "[$(date -u +%FT%TZ)] $name exit=$status"
    return "$status"
}

passed() {
    local file="$WORK_ROOT/logs/$1.exit"
    test -s "$file"
    while [[ $(cat "$file") == running ]]; do sleep 20; done
    [[ $(cat "$file") == 0 ]] || { echo "Failed prerequisite: $1"; exit 1; }
}

case ${1:-all} in
    all)
        stage m82_pytest python -m pytest -q
        stage m82_enum python scripts/prepare_m8_2_enum.py --workers 88
        stage m82_sft python scripts/train_m8_2.py --auto-resume
        ;;
    after-sft)
        passed m82_pytest
        passed m82_enum
        passed m82_sft
        ;;
    *) exit 2 ;;
esac

if [[ -s "$out/metrics.json" ]]; then
    echo "Completed evaluation exists; refusing a second run." >&2
    exit 1
fi
if [[ ! -e "$out/weights.lock.sha256" ]]; then
    stage m82_diagnostic python scripts/eval_m8_2.py --diagnostic --workers 14
    stage m82_oof python scripts/m8_2_oof_pairs.py --auto-resume --workers 14
    stage m82_rpo python scripts/train_m8_2_rpo.py --auto-resume
    stage m82_lock python scripts/eval_m8_2.py --validation-only --workers 14
fi
sha=$(cat "$out/weights.lock.sha256")
[[ $sha =~ ^[0-9a-f]{64}$ ]]
stage m82_final python scripts/eval_m8_2.py --final "$sha" --workers 14
df -h "$WORK_ROOT"
