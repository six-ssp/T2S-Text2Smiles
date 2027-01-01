#!/usr/bin/env bash
# WSL only. Require a complete validation seal and held-out report before any transfer.
set -euo pipefail
[[ $# == 0 || ( $# == 1 && $1 == --prune-latest ) ]] || exit 2
root=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/m9_2
conn=(ssh -4 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20)
mountpoint -q /mnt/e
[[ $(realpath -m "$dest") == "$dest" ]]
mkdir -p "$dest"
cd "$dest"
exec 9<.
flock -n 9
inventory() {
    local verified=${1:-}
    [[ -z $verified || $verified =~ ^[0-9a-f]{64}$ ]]
    "${conn[@]}" a800 "cd $root && HF_HUB_OFFLINE=1 /root/miniconda3/bin/python - $verified" <<'PY'
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys

root = Path("/root/autodl-tmp/t2s_work")
if Path.cwd() != root:
    raise ValueError("Wrong remote directory")
sft, ver, evaluation = "stage9_2_dualspace_large", "stage9_verifier_v3", "stage9_m9_2"
stages = (sft, "stage9_2_oof_A", "stage9_2_oof_B", ver, evaluation)
arms = ("neuro_symbolic_v3", "smiles_only_v3")
locks = []


def regular(path):
    if not path.is_file() or path.resolve() != root/path:
        raise ValueError("Missing or unsafe path: "+str(path))
    return path


def sha(path):
    h = hashlib.sha256()
    with regular(path).open("rb") as fd:
        for chunk in iter(lambda: fd.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(regular(path).read_bytes())


for stage in stages:
    fd = regular(Path("runs", stage, "train.lock")).open("rb")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(fd)
folder = Path("runs", evaluation)
weights, metrics = read(folder/"weights.json"), read(folder/"metrics.json")
lock = regular(folder/"weights.lock.sha256").read_text().strip()
if (not metrics["complete"] or not metrics["test_previously_seen"] or weights["source"]["smoke"]
        or lock != metrics["weights_sha256"] or lock != sha(folder/"weights.json")
        or sha(folder/"metrics.json") != regular(folder/"metrics.sha256").read_text().strip()
        or sha(folder/"validation.json") != weights["validation_sha256"]
        or not read(folder/"status.json")["complete"] or len(metrics["probes"]) != 8
        or [metrics[k]["count"] for k in ("test_len256","test_rdkit","pcdes_583","pcdes_570")]
        != [3273,3300,583,570]):
    raise ValueError("Unverified or incomplete held-out results")
for k in ("chebi", "pcdes", "probes"):
    if sha(folder/(k+"_predictions.json")) != metrics["traces"][k]:
        raise ValueError("Changed prediction trace")
paths = {}
rolling = []
for name, run, pin in (
        ("dualspace_large_best.pt", sft, weights["source"]["generator"]),
        ("verifier_v3_neuro_best.pt", ver+"/"+arms[0], weights["source"]["verifier"][arms[0]]),
        ("verifier_v3_smiles_best.pt", ver+"/"+arms[1], weights["source"]["verifier"][arms[1]])):
    path = Path("checkpoints", run, "best.pt")
    training = read(Path("runs", run, "metrics.json"))
    if not training["training_complete"] or training["best_sha256"] != pin or pin != sha(path):
        raise ValueError("Unverified winner: "+run)
    paths[name] = path
    rolling.append((path.with_name("latest.pt"), Path("/root/t2s_m9_2_rolling", run, "latest.pt")))
for stage in stages:
    for path in sorted(Path("runs", stage).rglob("*")):
        # No datasets, group lists, predictions or binary beam chunks.
        if path.suffix in (".json",".sha256") and not path.name.endswith(("_predictions.json",".pending.json")):
            paths[str(path)] = regular(path)
for suffix in ("json","sha256"):
    name = "cache/m9_2_enum/manifest."+suffix
    paths[name] = regular(Path(name))
entries = [(sha(path), path.stat().st_size, str(path), name) for name, path in sorted(paths.items())]
if len(sys.argv) == 1:
    for item in entries:
        print(*item)
else:
    sums = "".join(f"{h}  {name}\n" for h, _, _, name in entries)
    if hashlib.sha256(sums.encode()).hexdigest() != sys.argv[1]:
        raise ValueError("Local and remote inventories differ")
    for link, actual in rolling:
        if not (link.exists() or link.is_symlink()) and not actual.exists():
            continue
        if (not link.is_symlink() or link.parent.resolve() != root/link.parent or link.resolve() != actual
                or actual.resolve() != actual or not actual.is_file() or actual.stat().st_nlink != 1):
            raise ValueError("Unsafe rolling state: "+str(link))
    for link, actual in rolling:
        if actual.exists():
            print("Pruning verified run restart only:", link)
            actual.unlink()
            link.unlink()
    free = shutil.disk_usage(root).free / 2**30
    print(f"A800 free: {free:.3f} GiB")
    if free < 15:
        raise SystemExit("Under 15 GiB; no further pruning permitted")
PY
}

tmp=$(mktemp -d "$dest/.verify.XXXXXXXX")
trap 'rm -f -- "$tmp/before" "$tmp/after" "$tmp/sums"; rmdir -- "$tmp"' EXIT
inventory >"$tmp/before"
[[ -s $tmp/before && ! -L SHA256SUMS ]]
needed=0
while read -r hash bytes remote file; do
    [[ $hash =~ ^[0-9a-f]{64}$ && $bytes =~ ^[1-9][0-9]*$ ]]
    case "$remote:$file" in
        checkpoints/stage9_2_dualspace_large/best.pt:dualspace_large_best.pt|checkpoints/stage9_verifier_v3/neuro_symbolic_v3/best.pt:verifier_v3_neuro_best.pt|checkpoints/stage9_verifier_v3/smiles_only_v3/best.pt:verifier_v3_smiles_best.pt) ;;
        *) [[ $remote == "$file" && $file =~ ^(runs/stage9_[a-zA-Z0-9_]+/|cache/m9_2_enum/)[a-zA-Z0-9_./-]+\.(json|sha256)$ && $file != *..* ]] ;;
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
[[ $(df -B1 --output=avail . | tail -1) -gt $((needed+256*1024*1024)) ]]
while read -r hash bytes remote file; do
    [[ ! -e $file ]] || continue
    mkdir -p "$(dirname "$file")"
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
"${conn[@]}" a800 'df -h /root/autodl-tmp /'
df -h .
