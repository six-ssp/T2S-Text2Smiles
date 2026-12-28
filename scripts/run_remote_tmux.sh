#!/usr/bin/env bash
# WSL: scripts/run_remote_tmux.sh m0 'python scripts/prepare_data.py'
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Usage: $0 <session_name> <command_string>" >&2
  exit 1
fi
COLAB_SSH="${COLAB_SSH:-colab}"
remote="${COLAB_REMOTE_DIR:-/content/T2S-Text2Smiles}"
ssh_cmd=(ssh -o ServerAliveInterval=30)
if [[ -n ${T2S_SSH_SOCKET:-} ]]; then ssh_cmd+=(-S "$T2S_SSH_SOCKET"); fi
if [[ -n ${COLAB_SSH_PORT:-} ]]; then ssh_cmd+=(-p "$COLAB_SSH_PORT"); fi
# SSH joins arguments into a single string; quote before crossing the shell boundary.
printf -v launch 'bash -s -- %q %q %q %q' "$remote" "${WORK_ROOT:-}" "$1" "$2"
"${ssh_cmd[@]}" "$COLAB_SSH" "$launch" <<'REMOTE'
set -euo pipefail
cd "$1"
WORK_ROOT="$2"
source scripts/colab_env.sh
mkdir -p "$WORK_ROOT/logs"
log="$WORK_ROOT/logs/$3.log"
tmux new-session -d -s "$3" -c "$PWD" bash -c '
  export WORK_ROOT="$1"
  source scripts/colab_env.sh
  exec >>"$2" 2>&1
  bash -eo pipefail -c "$3"
  rc=$?
  echo "[tmux] exit=$rc"
  exit "$rc"
' run "$WORK_ROOT" "$log" "$4"
echo "Started $3: $log"
REMOTE
