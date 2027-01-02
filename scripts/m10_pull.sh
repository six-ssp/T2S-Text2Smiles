#!/usr/bin/env bash
# WSL only: compact deltas and diagnostic JSON. No datasets, cache, or base checkpoints.
set -euo pipefail
dest=/mnt/e/t2s_artifacts/m10_pilot
src=/root/autodl-tmp/t2s_work
ssh_cmd=(ssh -4 -o BatchMode=yes -o ServerAliveInterval=20)
mkdir -p "$dest"
cd "$dest"
"${ssh_cmd[@]}" a800 "cd $src; bash -se" >SHA256SUMS.partial <<'REMOTE'
shopt -s nullglob
for tag in a b; do
    run=runs/stage10_pilot_$tag
    ckpt=checkpoints/stage10_pilot_$tag
    grep -Eq '"phase": "(complete|indeterminate)"' "$run/status.json"
    [[ ! -e $ckpt/latest.pt && ! -e $ckpt/latest.pt.tmp ]]
    files=("$run"/*.json "$ckpt"/*.pt logs/m10_"$tag".{log,exit})
    for file in "${files[@]}"; do
        [[ -f $file && ! -L $file && $(stat -c%s "$file") -lt 85000000 ]]
        sha256sum "$file"
    done
done
REMOTE
while read -r hash file; do
    [[ $hash =~ ^[0-9a-f]{64}$ ]]
    [[ $file =~ ^(runs/stage10_pilot_[ab]/[a-z0-9_]+\.json|checkpoints/stage10_pilot_[ab]/(uniform|near|read|mlp|flow)\.pt|logs/m10_[ab]\.(log|exit))$ ]]
done < SHA256SUMS.partial
cut -c67- SHA256SUMS.partial | rsync -aic --partial --files-from=- --max-size=85m -e "${ssh_cmd[*]}" "a800:$src/" ./
sha256sum -c SHA256SUMS.partial
mv SHA256SUMS.partial SHA256SUMS
"${ssh_cmd[@]}" a800 'df -B1 /root/autodl-tmp'
