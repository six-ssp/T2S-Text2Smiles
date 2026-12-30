#!/usr/bin/env bash
# WSL only. No datasets, HF weights, optimizer states or candidate banks cross SSH.
# Usage: bash scripts/pull_m7.sh corpus|vae|align|mlp|hybrid|evaluation|summary|all [--prune-latest]
set -euo pipefail
root=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/m7_1
mkdir -p "$dest/audit"
[[ $(realpath "$dest") == "$dest" ]]
cd "$dest"
ssh_opts=(ssh -4 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20)
remote() { "${ssh_opts[@]}" a800 "cd $root && $1"; }
exec 9>audit/pull.lock
flock -n 9 || exit 1
fetch() {
    local src=$1 file=$2 sha
    sha=$(remote "sha256sum $src" | cut -d' ' -f1)
    [[ $sha =~ ^[a-f0-9]{64}$ ]]
    if [[ ! -f $file ]]; then
        rsync -a --partial --append-verify -e "${ssh_opts[*]}" "a800:$root/$src" "$file.partial"
        echo "$sha  $file.partial" | sha256sum -c -
        mv -- "$file.partial" "$file"
    fi
    echo "$sha  $file" | sha256sum -c -
    echo "$sha  $file" >> audit/verified.sha256
}
prune=${2:-}
[[ -z "$prune" || $prune == --prune-latest ]] || exit 2
stage() {
    local name=$1 run report best sha status
    echo "[$(date -u +%FT%TZ)] $name"
    case $name in
        corpus)
            [[ $(remote 'cat logs/m7_corpus.exit') == 0 ]]
            fetch data/m7_corpus/manifest.json manifest.json
            fetch data/m7_corpus/vocab_selfies_m7.json vocab_selfies_m7.json
            return ;;
        evaluation)
            [[ $(remote 'cat logs/m7_eval.exit') == 0 ]]
            fetch runs/stage7_m7_1/metrics.json evaluation_metrics.json
            return ;;
        summary)
            [[ $(remote 'cat logs/m7_summary.exit') == 0 ]]
            fetch runs/stage7_summary/metrics.json metrics.json
            sort -u audit/verified.sha256 > SHA256SUMS
            sha256sum -c SHA256SUMS
            remote 'df -h / /root/autodl-tmp'
            return ;;
        vae) run=vae_large ;;
        align) run=align_v4 ;;
        mlp) run=mlp_v4 ;;
        hybrid) run=hybrid_v4 ;;
        *) exit 2 ;;
    esac
    status=$(remote "cat logs/m7_$run.exit")
    [[ $status == 0 ]] || { echo "Not complete: $name ($status)" >&2; exit 1; }
    report=${name}_metrics.json
    best=${run}_best.pt
    fetch "runs/stage7_$run/metrics.json" "$report"
    fetch "checkpoints/stage7_$run/best.pt" "$best"
    if [[ $name == vae ]]; then
        fetch latent_cache/stage7_vae_large/latent_stats.pt latent_stats.pt
    fi
    sha=$(python3 - "$name" "$report" "$best" <<'PY'
from pathlib import Path
import hashlib, json, sys
name, report, best = sys.argv[1:]
r = json.loads(Path(report).read_bytes())
def check(path, sha):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
        raise ValueError("Digest mismatch: "+path)
if not (r.get("training_complete") or r.get("complete")):
    raise ValueError("Unfinished stage")
if name == "align" and (not r.get("compact_sha256") or r.get("online_bit_exact_rows") != 3274):
    raise ValueError("Export not verified")
if name == "vae":
    check("latent_stats.pt", r["stats_sha256"])
    check("vocab_selfies_m7.json", r["source"]["vocab_sha256"])
check(best, r["best_sha256"])
print(r["best_sha256"])
PY
)
    if [[ $prune == --prune-latest ]]; then
        # Recheck immutable report, job status, remote and local digests, holding a
        # lock on this exact stage. No globs, broad checkpoints or older runs.
        local dir=checkpoints/stage7_$run
        echo "$sha  $best" | sha256sum -c -
        remote "set -e; exec 7>logs/m7_$run.lock; flock -n 7
            test x\$(cat logs/m7_$run.exit) = x0
            echo '$sha  $dir/best.pt' | sha256sum -c -
            echo '$(sha256sum "$report" | cut -d' ' -f1)  runs/stage7_$run/metrics.json' | sha256sum -c -
            test \$(realpath $dir) = $root/$dir
            if test -f $dir/latest.pt; then unlink $dir/latest.pt; echo 'pruned $dir/latest.pt'; fi
            df -h / /root/autodl-tmp"
    fi
}
if [[ ${1:-} == all ]]; then
    for s in corpus vae align mlp hybrid evaluation summary; do stage "$s"; done
else
    stage "${1:?stage name required}"
fi
