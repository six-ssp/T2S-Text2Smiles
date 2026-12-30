#!/usr/bin/env bash
# WSL companion to the A800 tmux pipeline. No training, sync, or auto-restarts.
# Safe to reattach after a network interruption. Without --prune-latest, retain every checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 0 || ( $# == 1 && $1 == --prune-latest ) ]] || exit 2
dest=/mnt/e/t2s_artifacts/m7_1
mkdir -p "$dest/audit"
exec 6>"$dest/audit/watch.lock"
flock -n 6 || exit 1
work=/root/autodl-tmp/t2s_work
get() {
    ssh -n -4 -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=20 a800 \
        "cd $work/logs && { cat m7_pipeline.exit; cat m7_$1.exit 2>/dev/null || echo pending; }"
}
for entry in corpus:corpus vae:vae_large align:align_v4 mlp:mlp_v4 hybrid:hybrid_v4 evaluation:eval summary:summary; do
    name=${entry%:*}
    echo "[$(date -u +%FT%TZ)] Waiting for $name"
    while true; do
        if ! state=$(get "${entry#*:}"); then sleep 60; continue; fi
        IFS=$'\n' read -r pipeline <<<"$state"
        job=${state##*$'\n'}
        [[ $job != 0 ]] || break
        if [[ $pipeline != running || ( $job != pending && $job != running ) ]]; then
            echo "Stopped: $name exit=$job, pipeline=$pipeline" >&2
            exit 1
        fi
        sleep 45
    done
    for i in 1 2 3 4 5; do
        if bash scripts/pull_m7.sh "$name" "$@" </dev/null; then break; fi
        [[ $i -lt 5 ]] || exit 1
        sleep 30
    done
done
echo "[$(date -u +%FT%TZ)] All stages backed up and verified."
