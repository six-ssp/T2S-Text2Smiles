#!/usr/bin/env bash
# Via: bash scripts/a800_job.sh run m10_a 'bash scripts/m10_job.sh a --auto-resume'
set -euo pipefail
[[ ${1:-} =~ ^[ab]$ && ${2:-} == --auto-resume && $WORK_ROOT == /root/autodl-tmp/t2s_work ]]
[[ $# == 2 || ( $# == 3 && $1 == a && ${3:-} == --legacy-replay-bf16 ) ]]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
run=$WORK_ROOT/runs/stage10_pilot_$1
save=$WORK_ROOT/checkpoints/stage10_pilot_$1
[[ ! -L $run && ! -L $save ]]
mkdir -p "$run" "$save"
exec 9>"$WORK_ROOT/logs/m10.lock"
flock -n 9
if [[ -f $run/status.json ]] && grep -q '"phase": "complete"' "$run/status.json"; then
  cat "$run/status.json"
  exit 0
fi
if [[ ! -f $run/start ]]; then
  date +%s >"$run/start.tmp"
  mv "$run/start.tmp" "$run/start"
fi
export M10_START=$(cat "$run/start")
[[ $M10_START =~ ^[0-9]+$ ]]
remaining=$((M10_START + 9870 - $(date +%s)))
[[ $remaining -gt 0 && $remaining -le 9870 ]]
rc=0
timeout -k 10 "$remaining" python scripts/m10_pilots.py --pilot "$1" "${@:2}" || rc=$?
if [[ $rc == 124 || $rc == 137 ]]; then
  printf '{"phase":"indeterminate","reason":"budget watchdog","start":%s,"cap_s":9900}\n' "$M10_START" >"$run/status.tmp"
  mv "$run/status.tmp" "$run/status.json"
fi
if [[ $rc == 0 || $rc == 124 || $rc == 137 ]]; then
  rm -f -- "$save/latest.pt" "$save/latest.pt.tmp"
fi
df -B1 /root/autodl-tmp
exit "$rc"
