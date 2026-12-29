#!/usr/bin/env bash
# WSL only. Serialize foreground clients with dashboard_server --write-snapshot.
# The shared connection exists only for the duration of a sync + tmux launch.
set -euo pipefail
cd "$(dirname "$0")/.."
mountpoint -q /mnt/e || { echo "E: not mounted" >&2; exit 1; }
mkdir -p /mnt/e/t2s_artifacts
exec 9>/mnt/e/t2s_artifacts/.ssh.lock
flock -w 10 9 || { echo "Another transfer in progress" >&2; exit 1; }
if [[ $# != 2 ]]; then
  echo "Usage: $0 <name> '<command>' | pull m1_v2_a|m2|m3|m4|m5_align|m5_hybrid | restore m4" >&2
  exit 2
fi
host=${COLAB_SSH:-colab}
ssh_cmd=(ssh -o ConnectTimeout=60)
if [[ -n ${COLAB_SSH_PORT:-} ]]; then ssh_cmd+=(-p "$COLAB_SSH_PORT"); fi
# Unix socket only, no local weights/data.
export T2S_SSH_SOCKET="/tmp/t2s-${UID}-$$"
"${ssh_cmd[@]}" -nMfNS "$T2S_SSH_SOCKET" -o ControlPersist=8 "$host"
trap '"${ssh_cmd[@]}" -S "$T2S_SSH_SOCKET" -O exit "$host"' EXIT
if [[ $1 == pull ]]; then
  bash scripts/pull_artifacts.sh runs "$2"
  exit 0
fi
if [[ $1 == restore && $2 == m4 ]]; then
  bash scripts/restore_m4.sh
  exit 0
fi
bash scripts/sync_to_colab.sh </dev/null
bash scripts/run_remote_tmux.sh "$1" "$2"
