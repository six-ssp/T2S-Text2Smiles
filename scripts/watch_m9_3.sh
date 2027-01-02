#!/usr/bin/env bash
# WSL companion. Only an explicit successful pipeline exit permits export.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 0 || ( $# == 1 && $1 == --prune-latest ) ]] || exit 2
work=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/m9_3
mountpoint -q /mnt/e && [[ $(realpath -m "$dest") == "$dest" ]] || exit 1
mkdir -p "$dest"
exec 6>"$dest/.watch.lock"
flock -n 6
previous=
while true; do
    if ! state=$(ssh -n -4 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20 a800 \
        "cd $work/logs && cat m93_suite.exit && tail -1 m93_suite.log | cut -c1-320 && df -h . | tail -1"); then
        sleep 60
        continue
    fi
    if [[ "$state" != "$previous" ]]; then
        printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$state"
        previous=$state
    fi
    case ${state%%$'\n'*} in
        running) sleep 60 ;;
        0) break ;;
        *) echo 'M9-3 did not finish; no export or pruning.' >&2; exit 1 ;;
    esac
done
for i in 1 2 3; do
    if bash scripts/pull_m9_3.sh "$@" </dev/null; then exit 0; fi
    [[ $i -lt 3 ]] || exit 1
    sleep 60
done
