#!/usr/bin/env bash
# Launch with: bash scripts/a800_job.sh run m93_suite 'bash scripts/m9_3_run.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/a800_env.sh
: "${TMUX:?Use a800_job.sh run}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
[[ $WORK_ROOT == /root/autodl-tmp/t2s_work && $(realpath "$WORK_ROOT") == "$WORK_ROOT" ]]
logs="$WORK_ROOT/logs"
stage() {
    local name=m93_$1 rc=0
    shift
    df -h / "$WORK_ROOT" /dev/shm
    [[ $(df -B1 --output=avail "$WORK_ROOT" | tail -1) -ge $((13*1024**3)) ]]
    echo "[$(date -u +%FT%TZ)] $name revision=${T2S_REVISION:-unknown} $*"
    echo running >"$logs/$name.exit"
    "$@" 2>&1 | tee -a "$logs/$name.log" || rc=$?
    echo "$rc" >"$logs/$name.exit"
    echo "[$(date -u +%FT%TZ)] $name exit=$rc"
    return "$rc"
}
await_job() {
    while [[ $(cat "$logs/m93_$1.exit") == running ]]; do
        tmux has-session -t "=m93_$1" || [[ $(cat "$logs/m93_$1.exit") == 0 ]]
        sleep 10
    done
    [[ $(cat "$logs/m93_$1.exit") == 0 ]]
}
if [[ ${1:-all} == after-sft ]]; then
    await_job gen
    await_job sft
fi
exec 8>"$logs/m93_suite.lock"
flock -n 8
case ${1:-all} in
    all)
        stage prepare python scripts/prepare_m9_3_pcdes.py
        stage align python scripts/train_m9_3_align.py --auto-resume
        ;;
    sft) await_job prepare; await_job align ;;
    after-sft) ;;
    *) exit 2 ;;
esac
if [[ ${1:-all} != after-sft ]]; then
    stage sft python scripts/train_m9_3.py --auto-resume
    if [[ ${1:-all} == sft ]]; then exit 0; fi
fi
for fold in A B; do
    stage "oof_$fold" python scripts/m9_3_verifier.py --mine "$fold" --auto-resume
done
for arm in neuro_symbolic_pcdes smiles_only_pcdes; do
    stage "$arm" python scripts/m9_3_verifier.py --arm "$arm" --auto-resume
done
stage val python scripts/eval_m9_3.py --validate
folder="$WORK_ROOT/runs/stage9_m9_3"
key=$(cat "$folder/weights.lock.sha256")
[[ $key =~ ^[0-9a-f]{64}$ ]]
echo "$key  $folder/weights.json" | sha256sum -c -
stage locked python scripts/eval_m9_3.py --locked "$key"
echo "$(cat "$folder/metrics.sha256")  $folder/metrics.json" | sha256sum -c -
df -h / "$WORK_ROOT"
