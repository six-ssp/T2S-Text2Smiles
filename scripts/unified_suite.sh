#!/usr/bin/env bash
# Launch via scripts/a800_job.sh run unified_suite 'bash scripts/unified_suite.sh'
set -euo pipefail
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd /root/autodl-tmp/T2S-Text2Smiles
: "${WORK_ROOT:?}"
[[ "$WORK_ROOT" == /root/autodl-tmp/t2s_work ]]
if ! command -v node >/dev/null; then
  for node in /root/.vscode-server/cli/servers/*/server/node; do
    if [[ -x "$node" ]]; then
      export PATH="${node%/*}:$PATH"
      break
    fi
  done
fi
exec 9>"$WORK_ROOT/logs/unified_suite.guard"
flock -n 9
audit() {
  df -h /root/autodl-tmp
  nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
  python - <<'PY'
import os, shutil
from pathlib import Path
p = Path(os.environ["WORK_ROOT"])
files = [f for d in ("runs", "checkpoints", "logs") for folder in (p/d).glob("unified_*")
         for f in ([folder] if folder.is_file() else folder.rglob("*")) if f.is_file()]
n = sum(f.stat().st_size for f in files)
print("unified bytes", n)
if n >= 2**30 or shutil.disk_usage(p).free < 13.5*2**30:
    raise SystemExit("disk guard")
PY
}
stage() {
  audit
  echo "$(date -Is) $*"
  local rc=0
  "$@" || rc=$?
  audit
  return "$rc"
}
if [[ ${1:-} == test ]]; then
  stage node -v
  stage python -m pytest -q -rs
  exit 0
fi
if [[ ${1:-} != evaluate && ${1:-} != locked ]]; then
  stage python -m pytest -q tests/test_unified_backbone.py
  for benchmark in chebi20 pcdes; do
    for role in align verifier_neuro verifier_smiles; do
      stage python pipelines/train_unified.py --benchmark "$benchmark" --role "$role" --auto-resume
    done
  done
fi
[[ ${1:-} != train ]] || exit 0
if [[ ${1:-} != locked ]]; then
  stage python -m pytest -q -rs
  for benchmark in chebi20 pcdes; do
    stage python pipelines/evaluate_unified.py --benchmark "$benchmark" --validate
  done
fi
for benchmark in chebi20 pcdes; do
  digest=$(cat "$WORK_ROOT/runs/unified_${benchmark%20}/weights.lock.sha256")
  stage python pipelines/evaluate_unified.py --benchmark "$benchmark" --locked "$digest"
done
audit
