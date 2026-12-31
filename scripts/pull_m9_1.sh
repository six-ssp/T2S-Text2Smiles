#!/usr/bin/env bash
# WSL only. Export selected models and compact reports, never training data or optimizer states.
set -euo pipefail
[[ $# == 0 || ( $# == 1 && $1 == --prune-latest ) ]] || {
    echo 'usage: bash scripts/pull_m9_1.sh [--prune-latest]' >&2; exit 2
}
root=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/m9_1
conn=(ssh -4 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20)
mountpoint -q /mnt/e || { echo 'E: is not mounted' >&2; exit 1; }
[[ ! -L /mnt/e/t2s_artifacts && ! -L $dest ]]
mkdir -p "$dest"
[[ $(realpath "$dest") == "$dest" ]]
cd "$dest"
exec 9<.
flock -n 9

# The only mutating invocation carries the SHA256SUMS digest after local
# verification. Revalidate both training reports and selected weights under
# the trainers' own exclusive locks before touching the two fixed paths.
inventory() {
    local verified=${1:-}
    [[ -z $verified || $verified =~ ^[0-9a-f]{64}$ ]]
    "${conn[@]}" a800 "cd $root && /root/miniconda3/bin/python - $verified" <<'PY'
import fcntl
import hashlib
import json
import shutil
import sys
from pathlib import Path

root = Path("/root/autodl-tmp/t2s_work")
if Path.cwd() != root:
    raise ValueError("Unexpected workspace")


def regular(path):
    if path.resolve() != root / path or not path.is_file():
        raise ValueError("Missing or unsafe path: " + str(path))
    return path


def sha(path):
    digest = hashlib.sha256()
    with regular(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


vae, align = "stage9_vae_xl", "stage9_align_v5"
locks = []
for stage, name in (("stage9_m9_1", "eval.lock"), (vae, "train.lock"), (align, "train.lock")):
    lock = regular(Path("runs", stage, name)).open("rb")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(lock)

paths = {
    "vae_xl_best.pt": Path("checkpoints", vae, "best.pt"),
    "latent_stats.pt": Path("latent_cache", vae, "latent_stats.pt"),
    "vocab_selfies_m9.json": Path("data/m9_corpus/vocab_selfies_m9.json"),
    "align_v5_best.pt": Path("checkpoints", align, "best.pt"),
    "manifest.json": Path("runs/stage9_corpus/manifest.json"),
    "vae_metrics.json": Path("runs", vae, "metrics.json"),
    "align_metrics.json": Path("runs", align, "metrics.json"),
    "eval_m9_1.json": Path("runs/stage9_m9_1/eval_m9_1.json"),
}
digests = {name: sha(path) for name, path in paths.items()}
meta, v, a, final = (json.loads(paths[name].read_bytes()) for name in
                     ("manifest.json", "vae_metrics.json", "align_metrics.json", "eval_m9_1.json"))
for report in (meta, v, a, final):
    if report.get("smoke") or not (report.get("complete") or report.get("training_complete")):
        raise ValueError("Incomplete or smoke report")
deny = paths["manifest.json"].with_name("deny_keys.json")
seal = regular(paths["manifest.json"].with_suffix(".sha256")).read_text().strip()
source, lineage = v["source"], a["provenance"]
evaluation = paths["eval_m9_1.json"]
weights = evaluation.with_name("weights.json")
cache = Path("latent_cache/m9_v5/manifest.json")
if (final["smoke"] is not False or final["complete"] is not True
        or source.get("synthetic") or lineage.get("synthetic")
        or final["retuned"] is not False
        or digests["eval_m9_1.json"] != regular(evaluation.with_suffix(".sha256")).read_text().strip()
        or not final["weights_sha256"] == sha(weights) == regular(weights.with_suffix(".sha256")).read_text().strip()
        or any(final[k] != val for k, val in json.loads(weights.read_bytes()).items())
        or final["vae_metrics_sha256"] != digests["vae_metrics.json"]
        or final["align_metrics_sha256"] != digests["align_metrics.json"]
        or final["text_cache"]["sha256"] != sha(cache)
        or not meta["deny_sha256"] == sha(deny) == regular(deny.with_suffix(".sha256")).read_text().strip()
        or any(meta["overlap"][pool][key] != 0 for pool in ("paired", "unlabeled")
               for key in ("inchikeys", "connectivity", "cids"))
        or not meta["sha256"]["vocab_selfies_m9.json"] == digests["vocab_selfies_m9.json"]
        == source["vocab_sha256"] == lineage["vocab_sha256"]
        or not seal == final["manifest_sha256"] == digests["manifest.json"]
        == source["corpus_sha256"] == lineage["corpus_sha256"]
        or not final["vae_sha256"] == v["best_sha256"] == digests["vae_xl_best.pt"] == lineage["stage1_sha256"]
        or not final["align_sha256"] == a["best_sha256"] == digests["align_v5_best.pt"]
        or not final["stats_sha256"] == v["stats_sha256"] == digests["latent_stats.pt"] == lineage["stats_sha256"]):
    raise ValueError("M9 corpus, checkpoint or evaluation provenance mismatch")
for key, count in (("val_len256", 3274), ("test_len256", 3273), ("pcdes_570", 570),
                   ("val_len384", None), ("test_len384", None)):
    n = final["reconstruction"][key]["count"]
    if (n != final["retrieval"][key]["count"] or n != meta["split_counts"][key]
            or (n != count if count else not 3273 <= n <= 3301)):
        raise ValueError("M9 evaluation denominator mismatch: " + key)
if final["retrieval"]["pcdes_583"]["count"] != 583:
    raise ValueError("Wrong PCDes paired-disjoint panel")

if len(sys.argv) == 1:
    for name, path in paths.items():
        print(digests[name], path.stat().st_size, path, name)
else:
    sums = "".join(f"{value}  {name}\n" for name, value in digests.items())
    if hashlib.sha256(sums.encode()).hexdigest() != sys.argv[1]:
        raise ValueError("Remote artifacts changed after local verification")
    rolling = []
    for stage in (vae, align):
        path = Path("checkpoints", stage, "latest.pt")
        if path.exists() or path.is_symlink():
            if regular(path).stat().st_nlink != 1:
                raise ValueError("Refusing linked checkpoint: " + str(path))
            rolling.append((path, sha(path)))
    for path, digest in rolling:
        print("pruning", path, "SHA256", digest, flush=True)
        path.unlink()
    free = shutil.disk_usage(root).free
    print(f"A800 free: {free / 2**30:.2f} GiB")
    if free < 20 * 2**30:
        raise SystemExit("M9-2 target of 20 GiB free not reached; no further files will be removed")
PY
}

tmp=$(mktemp -d "$dest/.verify.XXXXXXXX")
trap 'rm -f -- "$tmp/before" "$tmp/after" "$tmp/sums"; rmdir -- "$tmp"' EXIT
inventory >"$tmp/before"
[[ $(wc -l <"$tmp/before") == 8 && ! -L SHA256SUMS ]]
needed=0
while read -r hash bytes remote file; do
    [[ $hash =~ ^[0-9a-f]{64}$ && $bytes =~ ^[1-9][0-9]*$ ]]
    case "$remote:$file" in
        checkpoints/stage9_vae_xl/best.pt:vae_xl_best.pt|checkpoints/stage9_align_v5/best.pt:align_v5_best.pt) ;;
        latent_cache/stage9_vae_xl/latent_stats.pt:latent_stats.pt|data/m9_corpus/vocab_selfies_m9.json:vocab_selfies_m9.json) ;;
        runs/stage9_corpus/manifest.json:manifest.json|runs/stage9_m9_1/eval_m9_1.json:eval_m9_1.json) ;;
        runs/stage9_vae_xl/metrics.json:vae_metrics.json|runs/stage9_align_v5/metrics.json:align_metrics.json) ;;
        *) echo 'Unexpected artifact' >&2; exit 1 ;;
    esac
    [[ ! -L $file && ! -L $file.partial && $(realpath -m "$file") == "$dest/$file" ]]
    if [[ -e $file ]]; then
        [[ -f $file ]]
        echo "$hash  $file" | sha256sum -c -
    else
        needed=$((needed+bytes))
    fi
    echo "$hash  $file" >>"$tmp/sums"
done <"$tmp/before"
[[ $(cut -d' ' -f3 "$tmp/sums" | sort -u | wc -l) == 8 ]]
[[ $(df -B1 --output=avail . | tail -1) -gt $((needed+256*1024*1024)) ]] || {
    echo 'Insufficient free space on E:' >&2; exit 1
}
while read -r hash bytes remote file; do
    [[ ! -e $file ]] || continue
    [[ ! -e $file.partial || ( -f $file.partial && $(stat -c %h "$file.partial") == 1 ) ]]
    rsync -t --partial --append-verify -e "${conn[*]}" "a800:$root/$remote" "$file.partial"
    echo "$hash  $file.partial" | sha256sum -c -
    mv -- "$file.partial" "$file"
done <"$tmp/before"
inventory >"$tmp/after"
cmp "$tmp/before" "$tmp/after"
sha256sum -c "$tmp/sums"
mv -- "$tmp/sums" SHA256SUMS
sha256sum -c SHA256SUMS
if [[ ${1:-} == --prune-latest ]]; then
    inventory "$(sha256sum SHA256SUMS | cut -d' ' -f1)"
fi
"${conn[@]}" a800 'df -h /root/autodl-tmp'
df -h .
