#!/usr/bin/env bash
# WSL only. Default: just the three M0 metadata files. No JSONL or raw data.
set -euo pipefail
COLAB_SSH="${COLAB_SSH:-colab}"
remote="${COLAB_REMOTE_DIR:-/content/T2S-Text2Smiles}"
dest=/mnt/e/t2s_artifacts
mountpoint -q /mnt/e || { echo "E: not mounted" >&2; exit 1; }
ssh_cmd=(ssh -o ServerAliveInterval=30)
if [[ -n ${COLAB_SSH_PORT:-} ]]; then ssh_cmd+=(-p "$COLAB_SSH_PORT"); fi
if [[ -z ${WORK_ROOT:-} ]]; then
  WORK_ROOT=$("${ssh_cmd[@]}" "$COLAB_SSH" "cd '$remote' && source scripts/colab_env.sh && echo \"\$WORK_ROOT\"")
fi
[[ $WORK_ROOT == /content/* ]]
mkdir -p "$dest/m0"
case "${1:-m0}" in
  m0)
    for name in data_stats vocab_selfies vocab_smiles; do
      echo "$name.json"
    done | rsync -av --files-from=- --max-size=1m -e "${ssh_cmd[*]}" \
      "$COLAB_SSH:$WORK_ROOT/data/chebi20/" "$dest/m0/"
    ;;
  runs)
    rsync -av -e "${ssh_cmd[*]}" --prune-empty-dirs --include='*/' \
      --include=metrics.json --include='*manifest*.json' --include=best.pt --exclude='*' \
      "$COLAB_SSH:$WORK_ROOT/" "$dest/"
    ;;
  *) echo "Usage: $0 [m0|runs]" >&2; exit 1 ;;
esac
