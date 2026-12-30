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
  echo "Usage: $0 <name> '<command>' | pull m1_v2_a|m2|m3|m4|m5_align|m5_hybrid|m6_1|m6_fold|m6_1b | restore m4|m6_1|m6_1b" >&2
  exit 2
fi
host=${COLAB_SSH:-colab}
# Optional grace period under the same lock, for a proxy still releasing its last client.
if [[ -n ${T2S_SSH_GRACE:-} ]]; then
  [[ $T2S_SSH_GRACE =~ ^[0-9]{1,3}$ ]] || exit 2
  sleep "$T2S_SSH_GRACE"
fi
ssh_cmd=(ssh -o ConnectTimeout=60)
if [[ -n ${COLAB_SSH_PORT:-} ]]; then ssh_cmd+=(-p "$COLAB_SSH_PORT"); fi
# Unix socket only, no local weights/data.
export T2S_SSH_SOCKET="/tmp/t2s-${UID}-$$"
"${ssh_cmd[@]}" -nMfNS "$T2S_SSH_SOCKET" -o ControlPersist=8 "$host"
trap '"${ssh_cmd[@]}" -S "$T2S_SSH_SOCKET" -O exit "$host"' EXIT
if [[ $1 == snapshot && $2 == live ]]; then
  # One foreground refresh only when the dashboard's 10s handshake keeps timing out.
  # Its normal poller skips this locked interval. Use the same command and schema.
  export PYTHONPATH="$PWD/scripts"
  "${ssh_cmd[@]}" -S "$T2S_SSH_SOCKET" "$host" \
    "$(python3 -c 'from dashboard_server import REMOTE; print(REMOTE)')" | python3 -c '
import json, sys
from pathlib import Path
from dashboard_server import parse_remote
snapshot = parse_remote(sys.stdin.read())
out = Path("/mnt/e/t2s_artifacts/live_colab.json")
tmp = out.with_suffix(".foreground.tmp")
tmp.write_text(json.dumps(snapshot, allow_nan=False))
tmp.replace(out)
print(snapshot["active_log"])
'
  exit 0
fi
if [[ $1 == pull ]]; then
  bash scripts/pull_artifacts.sh runs "$2"
  exit 0
fi
if [[ $1 == restore && $2 == m4 ]]; then
  bash scripts/restore_m4.sh
  exit 0
fi
if [[ $1 == restore && $2 == m6_1b ]]; then
  # Prepared M6 workspace only. No restoration of test caches, datasets or partial runs.
  remote=${COLAB_REMOTE_DIR:-/content/T2S-Text2Smiles}
  ssh_cmd+=(-S "$T2S_SSH_SOCKET")
  root=${WORK_ROOT:-$("${ssh_cmd[@]}" -n "$host" "cd '$remote' && source scripts/colab_env.sh && echo \"\$WORK_ROOT\"")}
  [[ $root =~ ^/content/[a-zA-Z0-9_./-]+$ && $root != *..* ]]
  "${ssh_cmd[@]}" -n "$host" "cd '$root' && test -s data/m6/m6_negatives.json &&
    test -s data/pubchemstm/z_norm.pt && echo '6d2bcf74069cac98a45261e3a2965a3b75a4e6943bc100a3354b2fa667280fdc  data/m6/splits.json' | sha256sum -c -"
  cd /mnt/e/t2s_artifacts/m5_align
  checks=()
  upload() {
    local src=$1 dst=$2 sha=$3
    echo "$sha  $src" | sha256sum -c -
    rsync -t --ignore-existing --partial-dir=.partial --rsync-path="mkdir -p '$root/${dst%/*}' && rsync" \
      -e "${ssh_cmd[*]}" "$src" "$host:$root/$dst"
    checks+=("$sha  $dst")
  }
  upload best.pt checkpoints/stage5_align_v2/best.pt d0ff70e9f7ec740453ad27cfbbde3481b028fcee5a0ef7bd09a3d45adcd7fe32
  upload mlp_v2_best.pt checkpoints/stage3a_mlp_v2/best.pt 06c9d3f851766e25979131daf17634440992842e3ac58c73e533502e7495c66d
  upload metrics.json runs/stage5_align_v2/metrics.json f164aa9b4293f0d1fa8d63c92d347cb81de377f5f4d79d9beeb8ede9ab20277e
  printf '%s\n' "${checks[@]}" | "${ssh_cmd[@]}" "$host" "cd '$root' && sha256sum -c - && df -h /content && cat /proc/uptime"
  exit 0
fi
if [[ $1 == restore && $2 == m6_1 ]]; then
  # Cold VM only: restore the pinned inputs, never a partial M6 run or an M5 model.
  remote=${COLAB_REMOTE_DIR:-/content/T2S-Text2Smiles}
  ssh_cmd+=(-S "$T2S_SSH_SOCKET")
  root=${WORK_ROOT:-$("${ssh_cmd[@]}" -n "$host" "cd '$remote' && source scripts/colab_env.sh && echo \"\$WORK_ROOT\"")}
  [[ $root =~ ^/content/[a-zA-Z0-9_./-]+$ && $root != *..* ]]
  "${ssh_cmd[@]}" -n "$host" "cd '$root' && test ! -e data/m6 && test ! -e checkpoints/stage6_align_v3"
  cd /mnt/e/t2s_artifacts
  archive=m5_external_clean.tar.gz
  echo "417c4498ef7c6de64beeb13f61744e7b68438bd4b9467ca7c718b032788a9fcd  datasets/$archive" | sha256sum -c -
  checks=()
  for pair in m1_v2/best_a.pt:checkpoints/stage1_vae_v2/best_a.pt \
      m1_v2/best.pt:checkpoints/stage1_vae_v2/best.pt \
      m1_v2/vocab_selfies_v2.json:data/stage1_unlabeled/vocab_selfies_v2.json \
      m1_v2/unlabeled_manifest.json:data/stage1_unlabeled/unlabeled_manifest.json \
      m1_v2/unlabeled_manifest.json:runs/stage1_vae_v2/unlabeled_manifest.json \
      m1_v2/best_a_metrics.json:runs/stage1_vae_v2/best_a_metrics.json \
      m1_v2/metrics.json:runs/stage1_vae_v2/metrics.json \
      m2/latent_stats.pt:latent_cache/latent_stats.pt "datasets/$archive:data/$archive"; do
    src=${pair%:*}
    dst=${pair#*:}
    rsync -t --ignore-existing --partial-dir=.partial --rsync-path="mkdir -p '$root/${dst%/*}' && rsync" \
      -e "${ssh_cmd[*]}" "$src" "$host:$root/$dst"
    checks+=("$(sha256sum "$src" | cut -d' ' -f1)  $dst")
  done
  printf '%s\n' "${checks[@]}" | "${ssh_cmd[@]}" "$host" "cd '$root' && sha256sum -c -"
  "${ssh_cmd[@]}" -n "$host" "cd '$root/data' && tar --skip-old-files --no-same-owner -xzf '$archive'"
  exit 0
fi
bash scripts/sync_to_colab.sh </dev/null
bash scripts/run_remote_tmux.sh "$1" "$2"
