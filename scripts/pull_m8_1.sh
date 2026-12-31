#!/usr/bin/env bash
# WSL: seven final artifacts, preserving the A800 paths beneath m8_1/.
# --prune-latest is gated by a second locked remote hash pass and <15 GiB free.
set -euo pipefail
[[ $# == 0 || ( $# == 1 && $1 == --prune-latest ) ]] || {
    echo 'usage: bash scripts/pull_m8_1.sh [--prune-latest]' >&2; exit 2
}
root=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/m8_1
conn=(ssh -4 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20)
mkdir -p "$dest"
[[ $(realpath "$dest") == "$dest" ]]
cd "$dest"
exec 9<.
flock -n 9

# The same checks run both before transferring anything and immediately before
# optional pruning. No datasets, decoded banks, locks or latest.pt are copied.
inventory() {
    "${conn[@]}" a800 "cd $root && HF_HUB_OFFLINE=1 /root/miniconda3/bin/python - $1" <<'PY'
import fcntl, hashlib, json, shutil, sys
from pathlib import Path

root = Path("/root/autodl-tmp/t2s_work")
if Path.cwd() != root:
    raise ValueError("Unexpected remote workspace")
expected = sys.argv[1]
stages = ("stage8_grpo_tiered", "stage8_grpo_exact_only")
folder = Path("runs/stage8_m8_1")


def regular(path):
    if path.resolve() != root / path or not path.is_file():
        raise ValueError("Unsafe or missing file: " + str(path))
    return path


def digest(path):
    h = hashlib.sha256()
    with regular(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


locks = []
for lock in [folder / "eval.lock", *(Path("runs", stage, "train.lock") for stage in stages)]:
    handle = regular(lock).open("rb")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(handle)
paths = [folder / name for name in ("weights.json", "metrics.json", "pcdes_zeroshot.json")]
weights, metrics, external = [json.loads(regular(p).read_bytes()) for p in paths]
seal = regular(folder / "weights.lock.sha256").read_text().strip()
if (not metrics["complete"] or not external["complete"] or external["retuned"]
        or weights["source"]["smoke"] or not metrics["test_previously_seen"]
        or not external["production"] == metrics["production"] == weights["production"]
        or metrics["source"] != weights["source"]
        or digest(folder / "validation.json") != weights["validation_sha256"]
        or not digest(paths[0]) == seal == external["weights_sha256"] == metrics["weights_sha256"]
        or digest(paths[2]) != metrics["pcdes_sha256"]):
    raise ValueError("Incomplete, unsealed or inconsistent M8-1 evaluation")
sums = {path: digest(path) for path in paths}
targets = []
for stage in stages:
    mode = stage[len("stage8_grpo_"):]
    report = Path("runs", stage, "metrics.json")
    best = Path("checkpoints", stage, "best.pt")
    train = json.loads(regular(report).read_bytes())
    sums[report], sums[best] = digest(report), digest(best)
    if (not train["training_complete"] or train["status"] != "completed"
            or train["step"] != train["config"]["total_steps"] or train["config"]["mode"] != mode
            or sums[report] != weights["source"]["reports"][mode]
            or not sums[best] == train["best_sha256"] == weights["source"]["checkpoints"][mode]):
        raise ValueError("Mismatched training source: " + stage)
    latest = best.with_name("latest.pt")
    if latest.exists() or latest.is_symlink():
        targets.append(regular(latest))

manifest = "".join(f"{sha}  {path}\n" for path, sha in sums.items())
if expected == "inventory":
    print(manifest, end="")
elif hashlib.sha256(manifest.encode()).hexdigest() != expected:
    raise ValueError("Remote drift after verified transfer")
elif shutil.disk_usage(root).free < 15 * 2**30:
    for path in targets:
        regular(path).unlink()
        print("pruned", path)
else:
    print("At least 15 GiB free; kept both resumable checkpoints")
PY
}

[[ ! -L SHA256SUMS && ! -L SHA256SUMS.pending ]]
inventory inventory >SHA256SUMS.pending
while read -r sha path; do
    [[ $sha =~ ^[0-9a-f]{64}$ ]]
    case "$path" in
        runs/stage8_m8_1/weights.json|runs/stage8_m8_1/metrics.json|runs/stage8_m8_1/pcdes_zeroshot.json) ;;
        runs/stage8_grpo_tiered/metrics.json|runs/stage8_grpo_exact_only/metrics.json) ;;
        checkpoints/stage8_grpo_tiered/best.pt|checkpoints/stage8_grpo_exact_only/best.pt) ;;
        *) echo "Not an M8-1 export: $path" >&2; exit 1 ;;
    esac
    [[ ! -L ${path%%/*} && ! -L ${path%/*} && ! -L $path && ! -L $path.partial ]]
    mkdir -p "${path%/*}"
    if [[ ! -f $path ]]; then
        rsync -t --partial --append-verify -e "${conn[*]}" "a800:$root/$path" "$path.partial"
        echo "$sha  $path.partial" | sha256sum -c -
        mv -- "$path.partial" "$path"
    fi
done <SHA256SUMS.pending
[[ $(wc -l <SHA256SUMS.pending) == 7 ]]
sha256sum -c SHA256SUMS.pending
mv -- SHA256SUMS.pending SHA256SUMS
if [[ ${1:-} == --prune-latest ]]; then
    inventory "$(sha256sum SHA256SUMS | cut -d' ' -f1)"
fi
"${conn[@]}" a800 'df -h /root/autodl-tmp'
