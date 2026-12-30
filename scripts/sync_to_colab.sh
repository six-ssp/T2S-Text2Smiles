#!/usr/bin/env bash
# WSL -> Colab: allow only project sources. Never mirror/delete remote artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
COLAB_SSH="${COLAB_SSH:-colab}"
remote="${COLAB_REMOTE_DIR:-/content/T2S-Text2Smiles}"
ssh_cmd=(ssh -o ServerAliveInterval=30)
if [[ -n ${T2S_SSH_SOCKET:-} ]]; then ssh_cmd+=(-S "$T2S_SSH_SOCKET"); fi
if [[ -n ${COLAB_SSH_PORT:-} ]]; then ssh_cmd+=(-p "$COLAB_SSH_PORT"); fi
"${ssh_cmd[@]}" "$COLAB_SSH" "mkdir -p '$remote' && (command -v rsync || (apt-get -qq update && apt-get -qq install -y rsync))"
# Optional exact source paths let independent experiments sync without copying
# unrelated work in progress. Always intersect with the original source allowlist.
sources() {
  git ls-files -co --exclude-standard -z -- '*.md' '*.toml' requirements.txt \
    'dashboard/index.html' 'configs/*.yaml' 'scripts/*.sh' 'scripts/*.py' 'tests/*.py' 'src/*.py'
}
if (( $# )); then
  sources | grep -zFx -f <(printf '%s\n' "$@")
else
  sources
fi |
  rsync -aziv --from0 --files-from=- --max-size=1m -e "${ssh_cmd[*]}" ./ "$COLAB_SSH:$remote/"
