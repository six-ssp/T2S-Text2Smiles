#!/usr/bin/env bash
# Metadata, predictions, logs and compact winners only. No beam shards or source data.
set -euo pipefail
root=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/unified_backbone
mkdir -p "$dest"
cd "$dest"
[[ "$(pwd -P)" == "$dest" ]]
ssh_cmd=(ssh -4 -o BatchMode=yes -o ServerAliveInterval=20)
"${ssh_cmd[@]}" a800 "cd $root && bash -se" >SHA256SUMS.pending <<'REMOTE'
set -euo pipefail
last=logs/unified_suite.exit
if [[ -f logs/unified_suite_recover.exit ]]; then last=logs/unified_suite_recover.exit; fi
[[ $(cat "$last") == 0 ]]
files=(logs/unified_suite*.log logs/unified_suite*.exit)
for branch in chebi pcdes; do
  d=runs/unified_$branch
  c=checkpoints/unified_$branch
  [[ ! -e "$c/latest.pt" && ! -e "$c/latest.pt.tmp" ]]
  for file in metrics predictions validation; do
    echo "$(cat "$d/$file.sha256")  $d/$file.json" | sha256sum -c --status -
  done
  echo "$(cat "$d/weights.lock.sha256")  $d/weights.json" | sha256sum -c --status -
  /root/miniconda3/bin/python - "$d" "$c" <<'PY'
import json,sys,hashlib
from pathlib import Path
d,c = map(Path,sys.argv[1:])
w = json.loads((d/"weights.json").read_bytes())
assert json.loads((d/"metrics.json").read_bytes())["weights_sha256"] == (d/"weights.lock.sha256").read_text().strip()
for name,pin in dict(w["source"]["adapters"],gate=w["gate_sha256"]).items():
    assert hashlib.sha256((c/(name+".pt")).read_bytes()).hexdigest()==pin
PY
  files+=("$d"/*.json "$d"/*.sha256 "$c"/{align,verifier_neuro,verifier_smiles,gate}.pt)
done
sha256sum "${files[@]}"
REMOTE
[[ -s SHA256SUMS.pending ]]
awk 'length($1) != 64 || $2 ~ /\.\./ || $2 !~ /^(checkpoints|logs|runs)\/unified_[A-Za-z0-9_.\/-]+$/ {exit 1}' SHA256SUMS.pending
cut -c67- SHA256SUMS.pending | rsync -ac --partial --files-from=- -e "${ssh_cmd[*]}" "a800:$root/" .
sha256sum -c SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
