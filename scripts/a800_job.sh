#!/usr/bin/env bash
# WSL: sync | run NAME 'command' | status NAME | pull. No deletion or reverse code sync.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=/root/autodl-tmp/T2S-Text2Smiles
work=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/m6_2
ssh_cmd=(ssh -4 -o BatchMode=yes -o ServerAliveInterval=20)
remote() { "${ssh_cmd[@]}" a800 "$@"; }
name=${2:-}
case ${1:-} in
  sync)
    remote "df -h / /root/autodl-tmp; mkdir -p $repo"
    git ls-files -co --exclude-standard -z -- '*.md' '*.toml' requirements.txt dashboard/index.html \
      'configs/*.yaml' 'pipelines/*.py' 'scripts/*.sh' 'scripts/*.py' 'tests/*.py' 'src/*.py' |
      rsync -azic --from0 --files-from=- --max-size=1m -e "${ssh_cmd[*]}" ./ "a800:$repo/"
    ;;
  run)
    [[ $name =~ ^[a-zA-Z0-9_-]+$ && -n ${3:-} ]] || exit 2
    # Build the shell command locally and quote it as a single argument at both boundaries.
    printf -v payload %q "$3"
    job="cd $repo && source scripts/a800_env.sh || exit 1
      export T2S_REVISION=$(git rev-parse HEAD)
      log=$work/logs/$name
      echo running >\$log.exit
      (set -eo pipefail; df -h / /root/autodl-tmp; [[ $name == m10_* ]] || du -sh $work; bash -eo pipefail -c $payload) >\$log.log 2>&1
      echo \$? >\$log.exit"
    printf -v line 'bash -c %q' "$job"
    printf -v launch 'tmux new-session -d -s %s %q' "$name" "$line"
    remote "$launch"
    ;;
  status)
    [[ $name =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
    remote "cd $work/logs && tail -30 $name.log && cat $name.exit"
    ;;
  pull)
    [[ $name == "" || $name == checkpoints || $name == reports ]] || exit 2
    mkdir -p "$dest"
    for spec in checkpoints/stage6_verifier/{neuro_symbolic,smiles_only}/best.pt \
                runs/stage6_verifier/{weights.json,metrics.json,pcdes_zeroshot.json}; do
      if [[ $name == checkpoints && $spec != checkpoints/* || $name == reports && $spec != runs/* ]]; then
        continue
      fi
      case $spec in
        */neuro_symbolic/*) file=verifier_neuro_best.pt;;
        */smiles_only/*) file=verifier_smiles_best.pt;;
        *) file=${spec##*/};;
      esac
      sha=$(remote "sha256sum $work/$spec" | cut -d' ' -f1)
      if [[ -f $dest/$file ]]; then
        echo "$sha  $dest/$file" | sha256sum -c -
        continue
      fi
      rsync -a --partial --append-verify -e "${ssh_cmd[*]}" "a800:$work/$spec" "$dest/$file.partial"
      echo "$sha  $dest/$file.partial" | sha256sum -c -
      mv "$dest/$file.partial" "$dest/$file"
      sha256sum "$dest/$file"
    done
    ;;
  *) echo "usage: bash scripts/a800_job.sh {sync|run NAME 'command'|status NAME|pull [checkpoints|reports]}" >&2; exit 2;;
esac
