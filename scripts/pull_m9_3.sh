#!/usr/bin/env bash
# WSL only. Only finalized archives permit pruning. --prefetch stages verified winners.
set -euo pipefail
[[ $# == 0 || ( $# == 1 && $1 =~ ^--(prune-latest|prefetch)$ ) ]] || exit 2
root=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/m9_3
conn=(ssh -4 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20)
mountpoint -q /mnt/e
[[ $(realpath -m "$dest") == "$dest" ]]
mkdir -p "$dest"
cd "$dest"
exec 9<.
flock -n 9
mode=${1:-archive}
inventory() {
    local verified=${1:-}
    [[ -z $verified || $verified =~ ^[0-9a-f]{64}$ ]]
    "${conn[@]}" a800 "cd $root && HF_HUB_OFFLINE=1 /root/miniconda3/bin/python - $mode $verified" <<'PY'
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys

root = Path("/root/autodl-tmp/t2s_work")
if Path.cwd() != root:
    raise ValueError("Wrong remote directory")
align, sft = "stage9_3_align_pcdes", "stage9_3_dualspace_pcdes"
ver, evaluation = "stage9_3_verifier_pcdes", "stage9_m9_3"
folds = ("stage9_3_oof_A", "stage9_3_oof_B")
stages = (align, sft, *folds, ver, evaluation)
arms = ("neuro_symbolic_pcdes", "smiles_only_pcdes")
winners = {align:"align_pcdes_best.pt", sft:"dualspace_pcdes_best.pt",
           ver+"/"+arms[0]:"verifier_pcdes_neuro_best.pt", ver+"/"+arms[1]:"verifier_pcdes_smiles_best.pt"}
prefetch = sys.argv[1] == "--prefetch"
locks = []


def regular(path):
    expected = root/path
    if str(path) in ["checkpoints/"+ver+"/"+a+"/best.pt" for a in arms]:
        expected = Path("/root/t2s_m93_winners")/ver/path.parent.name/"best.pt"
    if not path.is_file() or path.resolve() != expected:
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


paths = {}
rolling = []
if not prefetch:
    for stage in stages:
        fd = regular(Path("runs",stage,"train.lock")).open("rb")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(fd)
    folder = Path("runs", evaluation)
    weights, metrics = read(folder/"weights.json"), read(folder/"metrics.json")
    lock = regular(folder/"weights.lock.sha256").read_text().strip()
    if (not metrics["complete"] or weights["source"]["smoke"] or weights["test_prompts_used_for_selection"]
            or lock != metrics["weights_sha256"] or lock != sha(folder/"weights.json")
            or sha(folder/"metrics.json") != regular(folder/"metrics.sha256").read_text().strip()
            or sha(folder/"validation.json") != weights["validation_sha256"]
            or sha(folder/"pcdes_predictions.json") != metrics["trace"]
            or not read(folder/"status.json")["complete"]
            or [metrics[k]["count"] for k in ("pcdes_test_2998","pcdes_test_3000","pcdes_570")] != [2998,3000,570]):
        raise ValueError("Unverified or incomplete held-out results")
    source = weights["source"]
    pins = {align:source["alignment"], sft:source["generator"],
            **{ver+"/"+arm:source["verifier"][arm] for arm in arms}}
    for fold in folds:
        seal = Path("runs",fold,"seal.json")
        record = read(seal)
        if (sha(seal) != regular(seal.with_suffix(".sha256")).read_text().strip()
                or sha(seal.parent/"bank.pt") != record["bank_sha256"]
                or sha(Path("cache/m9_3_pcdes_enum/groups_"+fold[-1]+".jsonl")) != record["groups_sha256"]
                or any(record["overlap"].values())):
            raise ValueError("Unsealed OOF fold")
    for stage in stages:
        for path in sorted(Path("runs",stage).rglob("*")):
            if path.suffix in (".json",".sha256") and not path.name.endswith(("_predictions.json",".pending.json")):
                paths[str(path)] = regular(path)
    for suffix in ("json","sha256"):
        name = "cache/m9_3_pcdes_enum/manifest."+suffix
        paths[name] = regular(Path(name))
for run,name in winners.items():
    path = Path("checkpoints",run,"best.pt")
    report = Path("runs",run,"metrics.json")
    if prefetch and (not report.exists() or not read(report).get("training_complete")):
        continue
    training = read(report)
    pin = training["best_sha256"]
    if not training["training_complete"] or sha(path) != pin or (not prefetch and pins[run] != pin):
        raise ValueError("Unverified winner: "+run)
    paths[name] = path
    base = "/dev/shm/t2s_m93" if run.endswith(arms[1]) else "/root/t2s_m9_2_rolling"
    rolling.append((path.with_name("latest.pt"), Path(base,run,"latest.pt")))
entries = [(sha(path), path.stat().st_size, str(path), name) for name, path in sorted(paths.items())]
if len(sys.argv) == 2:
    for item in entries:
        print(*item)
else:
    sums = "".join(f"{h}  {name}\n" for h, _, _, name in entries)
    if hashlib.sha256(sums.encode()).hexdigest() != sys.argv[2] or sys.argv[1] != "--prune-latest":
        raise ValueError("Local and remote inventories differ")
    cleanup = []
    for link, actual in rolling:
        if not (link.exists() or link.is_symlink()) and not actual.exists():
            continue
        if (not link.is_symlink() or link.parent.resolve() != root/link.parent
                or link.readlink() != actual or link.resolve() != actual
                or actual.resolve() != actual or actual.is_symlink()):
            raise ValueError("Unsafe rolling state: "+str(link))
        if not actual.exists() and actual == Path("/dev/shm/t2s_m93",ver,arms[1],"latest.pt"):
            # The session's tmpfs may already have gone away. Unlink only
            # this exact dangling link; no traversal into a replacement mount.
            cleanup.append((link, None))
        elif actual.is_file() and actual.stat().st_nlink == 1:
            cleanup.append((link, actual))
        else:
            raise ValueError("Unexpected rolling target: "+str(actual))
    for link, actual in cleanup:
        if actual is not None:
            print("Pruning verified run restart only:", link)
            actual.unlink()
        else:
            print("Removing verified stale RAM restart link only:", link)
        link.unlink()
    free = shutil.disk_usage(root).free / 2**30
    print(f"A800 free: {free:.3f} GiB")
    if free < 14:
        raise SystemExit("Under 14 GiB; no further pruning permitted")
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
        checkpoints/stage9_3_align_pcdes/best.pt:align_pcdes_best.pt|\
        checkpoints/stage9_3_dualspace_pcdes/best.pt:dualspace_pcdes_best.pt|\
        checkpoints/stage9_3_verifier_pcdes/neuro_symbolic_pcdes/best.pt:verifier_pcdes_neuro_best.pt|\
        checkpoints/stage9_3_verifier_pcdes/smiles_only_pcdes/best.pt:verifier_pcdes_smiles_best.pt) ;;
        *) [[ $remote == "$file" && $file =~ ^(runs/stage9_[a-zA-Z0-9_]+/|cache/m9_3_pcdes_enum/)[a-zA-Z0-9_./-]+\.(json|sha256)$ && $file != *..* ]] ;;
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
    rsync -tL --timeout=180 --partial --append-verify -e "${conn[*]}" "a800:$root/$remote" "$file.partial"
    echo "$hash  $file.partial" | sha256sum -c -
    mv -- "$file.partial" "$file"
done <"$tmp/before"
if [[ $mode == --prefetch ]]; then
    sha256sum -c "$tmp/sums"
    exit 0
fi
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
