#!/usr/bin/env bash
# WSL only: invoked under colab_job.sh's single-session lock after M0.
set -euo pipefail
here=/mnt/e/t2s_artifacts
host=${COLAB_SSH:-colab}
repo=${COLAB_REMOTE_DIR:-/content/T2S-Text2Smiles}
ssh_cmd=(ssh -S "${T2S_SSH_SOCKET:?use colab_job.sh restore m4}")
if [[ -n ${COLAB_SSH_PORT:-} ]]; then ssh_cmd+=(-p "$COLAB_SSH_PORT"); fi
root=${WORK_ROOT:-$("${ssh_cmd[@]}" -n "$host" "cd '$repo' && source scripts/colab_env.sh && echo \"\$WORK_ROOT\"")}
[[ $root =~ ^/content/[a-zA-Z0-9_./-]+$ && $root != *..* ]]
cd "$here"
checks="$(sha256sum m0/data_stats.json | cut -d' ' -f1)  data/chebi20/data_stats.json"
for pair in m1_v2/best_a.pt:checkpoints/stage1_vae_v2/best_a.pt \
    m1_v2/vocab_selfies_v2.json:data/stage1_unlabeled/vocab_selfies_v2.json \
    m2/best.pt:checkpoints/stage2_align/best.pt m2/latent_stats.pt:latent_cache/latent_stats.pt \
    m3/mlp_best.pt:checkpoints/stage3a_mlp/best.pt m3/flow_best.pt:checkpoints/stage3b_flow/best.pt \
    m1_v2/metrics.json:runs/stage1_vae_v2/metrics.json m2/metrics.json:runs/stage2_align/metrics.json \
    m3/metrics.json:runs/stage3_eval/metrics.json; do
  src=${pair%:*}
  dst=${pair#*:}
  rsync -av --partial-dir=.partial --rsync-path="mkdir -p '$root/${dst%/*}' && rsync" \
    -e "${ssh_cmd[*]}" "$src" "$host:$root/$dst"
  checks+=$'\n'"$(sha256sum "$src" | cut -d' ' -f1)  $dst"
done
printf '%s\n' "$checks"
printf '%s\n' "$checks" | "${ssh_cmd[@]}" "$host" "cd '$root' && sha256sum -c -"
