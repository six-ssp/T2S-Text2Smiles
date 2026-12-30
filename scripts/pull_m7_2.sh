#!/usr/bin/env bash
# WSL: only three inference exports and three reports leave the A800.
# clean --prune-folds requires a verified clean EMA AND the sealed Deep OOF bank.
# all --prune-latest additionally checks the complete cross-linked final archive.
set -euo pipefail
root=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/m7_2
mode=${1:-all}
prune=${2:-}
case "$mode:$prune" in
    clean:|clean:--prune-folds|checkpoints:|all:|all:--prune-latest) ;;
    *) echo "use clean [--prune-folds], checkpoints, or all [--prune-latest]" >&2; exit 2 ;;
esac
mkdir -p "$dest"
test "$(realpath "$dest")" = "$dest"
cd "$dest"
exec 9<.
flock -n 9
conn=(ssh -4 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20)
remote() { "${conn[@]}" a800 "cd $root && $1"; }
sums=()
fetch() {
    local src=$1 name=$2 sha
    sha=$(remote "sha256sum $src" | cut -d' ' -f1)
    [[ $sha =~ ^[0-9a-f]{64}$ && ! -L $name && ! -L $name.partial ]]
    if [[ ! -f $name ]]; then
        rsync -a --append-verify --partial -e "${conn[*]}" "a800:$root/$src" "$name.partial"
        echo "$sha  $name.partial" | sha256sum -c -
        mv -- "$name.partial" "$name"
    fi
    echo "$sha  $name" | sha256sum -c -
    sums+=("$sha  $name")
}
v=stage7_verifier_v2
fetch checkpoints/stage7_hybrid_v4_clean/best.pt hybrid_v4_clean_best.pt
if [[ $mode != clean ]]; then
    fetch "checkpoints/$v/neuro_symbolic_v2/best.pt" verifier_v2_neuro_best.pt
    fetch "checkpoints/$v/smiles_only_v2/best.pt" verifier_v2_smiles_best.pt
fi
if [[ $mode == all ]]; then
    for file in weights.json metrics.json pcdes_zeroshot.json; do
        fetch "runs/$v/$file" "$file"
    done
    python3 - <<'PY'
import hashlib, json
from pathlib import Path

def read(name):
    return json.loads(Path(name).read_bytes())

def check(name, digest):
    with Path(name).open("rb") as stream:
        h = hashlib.sha256()
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    if h.hexdigest() != digest:
        raise ValueError("Digest mismatch: "+name)

m, x, w = map(read, ("metrics.json", "pcdes_zeroshot.json", "weights.json"))
if (not m["complete"] or not x["complete"] or x["retuned"] or m["smoke"]
        or m["weights_sha256"] != x["weights_sha256"] or w["production"] != m["production"]
        or w["production"] != x["production"]):
    raise ValueError("Incomplete or mismatched final archive")
check("weights.json", m["weights_sha256"])
check("pcdes_zeroshot.json", m["pcdes_sha256"])
check("hybrid_v4_clean_best.pt", m["clean_training"]["best_sha256"])
for name, arm in (("neuro", "neuro_symbolic_v2"), ("smiles", "smiles_only_v2")):
    check("verifier_v2_"+name+"_best.pt", m["training"][arm]["best_sha256"])
PY
    printf '%s\n' "${sums[@]}" >SHA256SUMS.pending
    mv -- SHA256SUMS.pending SHA256SUMS
    sha256sum -c SHA256SUMS
fi
if [[ -n $prune ]]; then
    hashes=$(printf '%s\n' "${sums[@]}" | cut -d' ' -f1 | paste -sd,)
    remote "/root/miniconda3/bin/python - $mode $hashes" <<'PY'
import fcntl, hashlib, json, sys
from pathlib import Path
root = Path("/root/autodl-tmp/t2s_work")
v = "stage7_verifier_v2"
mode, arg = sys.argv[1:]
hashes = arg.split(",")
if Path.cwd() != root:
    raise ValueError("Unexpected remote workspace")
def read(name):
    return json.loads(Path(name).read_bytes())

def check(name, expected):
    path = Path(name)
    if path.resolve() != root/path or not path.is_file():
        raise ValueError("Bad path: "+name)
    with path.open("rb") as f:
        h = hashlib.sha256()
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    if h.hexdigest() != expected:
        raise ValueError("Remote drift: "+name)

locks = []
for name in (v+"/mine.lock", "stage7_hybrid_v4_clean/train.lock", v+"/train.lock", v+"/eval.lock"):
    handle = (root/"runs"/name).open("a")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(handle)
seal = read("runs/"+v+"/deep_oof_seal.json")
check("runs/"+v+"/deep_oof_beams.pt", seal["bank_sha256"])
if seal["count"] != 6144 or seal["width"] != 10:
    raise ValueError("Incomplete OOF bank")
stages = ["stage7_hybrid_v4_clean"]
if mode == "all":
    stages += [v+"/neuro_symbolic_v2", v+"/smiles_only_v2"]
    for file, sha in zip(("weights.json", "metrics.json", "pcdes_zeroshot.json"), hashes[3:], strict=True):
        check("runs/"+v+"/"+file, sha)
targets = []
for stage, sha in zip(stages, hashes[:len(stages)], strict=True):
    record = read("runs/"+stage+"/metrics.json")
    if not record["training_complete"] or record["best_sha256"] != sha:
        raise ValueError("Incomplete training: "+stage)
    check("checkpoints/"+stage+"/best.pt", sha)
    if mode == "all":
        targets.append(Path("checkpoints/"+stage+"/latest.pt"))
for fold in "AB":
    path = Path("checkpoints/stage7_oof_"+fold+"/latest.pt")
    if path.exists():
        check(str(path), seal["teachers"][fold]["latest_sha256"])
        targets.append(path)
for path in targets:
    if path.exists() and (path.resolve() != root/path or not path.is_file()):
        raise ValueError("Unsafe target")
for path in targets:
    if path.exists():
        path.unlink()
        print("pruned", path)
PY
fi
remote 'df -h /root/autodl-tmp'
