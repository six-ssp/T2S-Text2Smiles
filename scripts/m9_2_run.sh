#!/usr/bin/env bash
# Run in an A800 tmux session via a800_job.sh, never through an interactive login.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/a800_env.sh
: "${TMUX:?Launch with a800_job.sh run m92_suite}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
[[ $WORK_ROOT == /root/autodl-tmp/t2s_work && $(realpath "$WORK_ROOT") == "$WORK_ROOT" ]]
logs="$WORK_ROOT/logs"
exec 8>"$logs/m92_suite.lock"
flock -n 8
stage() {
    local name=$1 status=0
    shift
    df -h / "$WORK_ROOT"
    [[ $(df -B1 --output=avail "$WORK_ROOT" | tail -1) -ge $((13*1024**3)) ]]
    echo "[$(date -u +%FT%TZ)] $name revision=${T2S_REVISION:-unknown} $*"
    echo running >"$logs/$name.exit"
    "$@" 2>&1 | tee -a "$logs/$name.log" || status=$?
    echo "$status" >"$logs/$name.exit"
    echo "[$(date -u +%FT%TZ)] $name exit=$status"
    return "$status"
}
case ${1:-all} in
    all)
        stage m92_pytest python -m pytest -q
        stage m92_enum python scripts/prepare_m9_2_enum.py
        stage m92_sft python scripts/train_m9_2.py --auto-resume
        ;;
    after-sft)
        for job in m92_enum m92_pytest m92_sft; do
            while [[ $(cat "$logs/$job.exit") == running ]]; do
                tmux has-session -t "=$job" || [[ $(cat "$logs/$job.exit") == 0 ]]
                sleep 60
            done
            [[ $(cat "$logs/$job.exit") == 0 ]] || { echo "failed prerequisite: $job"; exit 1; }
        done
        ;;
    *) exit 2 ;;
esac
for fold in A B; do
    stage "m92_oof_$fold" python scripts/m9_2_verifier.py --mine "$fold" --auto-resume
done
for arm in neuro_symbolic_v3 smiles_only_v3; do
    stage "m92_$arm" python scripts/m9_2_verifier.py --arm "$arm" --auto-resume
done
stage m92_val python scripts/eval_m9_2.py --validate
folder="$WORK_ROOT/runs/stage9_m9_2"
key=$(cat "$folder/weights.lock.sha256")
[[ $key =~ ^[0-9a-f]{64}$ ]]
echo "$key  $folder/weights.json" | sha256sum -c -
stage m92_locked python scripts/eval_m9_2.py --locked "$key"
echo "$(cat "$folder/metrics.sha256")  $folder/metrics.json" | sha256sum -c -
df -h / "$WORK_ROOT"
