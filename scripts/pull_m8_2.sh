#!/usr/bin/env bash
# WSL: export only two validated EMAs, final JSON reports and their seals.
# Inputs, negative pairs, predictions, cursor banks and rolling states stay on A800.
set -euo pipefail
[[ $# == 0 ]] || { echo 'usage: bash scripts/pull_m8_2.sh' >&2; exit 2; }
root=/root/autodl-tmp/t2s_work
dest=/mnt/e/t2s_artifacts/m8_2
conn=(ssh -4 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20)
mountpoint -q /mnt/e || { echo 'E: is not mounted' >&2; exit 1; }
[[ ! -L /mnt/e/t2s_artifacts && ! -L $dest ]]
mkdir -p "$dest"
[[ $(realpath "$dest") == "$dest" ]]
cd "$dest"
exec 9<.
flock -n 9

inventory() {
    "${conn[@]}" a800 "cd $root && HF_HUB_OFFLINE=1 /root/miniconda3/bin/python -" <<'PY'
import fcntl, hashlib, json, shutil
from pathlib import Path

root = Path("/root/autodl-tmp/t2s_work")
if Path.cwd() != root or shutil.disk_usage(root).free < 15 * 2**30:
    raise ValueError("Unexpected A800 workspace or less than 15 GiB free")
sft, rpo = "stage8_2_dualspace_aug", "stage8_2_rpo"
folder, oof = Path("runs/stage8_m8_2"), Path("runs/stage8_2_oof_pairs")
export = {}


def regular(path):
    if path.resolve() != root/path or not path.is_file():
        raise ValueError("Unsafe or missing artifact: " + str(path))
    return path


def sha(path):
    h = hashlib.sha256()
    with regular(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def include(path, name=None):
    value = sha(path)
    export[path] = (value, path.stat().st_size, name or str(path))
    return value


def sealed(path, *, seal=None, copy=True):
    seal = seal or path.with_suffix(".sha256")
    include(seal)
    value = include(path) if copy else sha(path)
    if value != seal.read_text().strip():
        raise ValueError("Invalid seal for " + str(path))
    return value


def read(path):
    return json.loads(regular(path).read_bytes())


locks = []
for lock in (folder/"eval.lock", oof/"mine.lock", Path("runs", sft, "train.lock"),
             Path("runs", rpo, "train.lock")):
    handle = regular(lock).open("rb")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(handle)

weight = sealed(folder/"weights.json", seal=folder/"weights.lock.sha256")
lock, final = read(folder/"weights.json"), read(folder/"metrics.json")
source = lock["source"]
if (not final["complete"] or final["smoke"] or source["smoke"] or not final["test_previously_seen"]
        or not lock["test_previously_seen"] or final["weights_sha256"] != weight
        or any(final[k] != lock[k] for k in ("production", "pure_single", "dual_space", "rdkit_ceiling", "source"))
        or sealed(folder/"diagnostic.json") != lock["diagnostic_sha256"]
        or include(folder/"validation.json") != lock["validation_sha256"]
        or final["val_512"] != read(folder/"validation.json") or final["val_512"]["count"] != 512):
    raise ValueError("Incomplete or inconsistent M8-2 evaluation")
include(folder/"metrics.json")
for corpus, name, key in (("chebi", "chebi", "chebi_trace"), ("probes", "probes", "probe_trace"),
                          ("pcdes", "pcdes_zeroshot", "trace")):
    path = folder/(name+".json")
    panel_sha, panel = sealed(path), read(path)
    trace_sha = sealed(folder/(corpus+"_predictions.json"), copy=False)
    if (panel["weights_sha256"] != weight or panel[key]["weights_sha256"] != weight
            or panel[key]["trace_sha256"] != trace_sha):
        raise ValueError("Inconsistent locked trace: " + corpus)
    if corpus == "pcdes":
        if (panel_sha != final["pcdes_sha256"] or not panel["complete"] or panel["retuned"]
                or panel["production"] != final["production"]
                or (panel["paired_disjoint"]["count"], panel["all_disjoint"]["count"]) != (583, 570)):
            raise ValueError("Invalid PCDes report")
    elif any(final[k] != v for k, v in panel.items()):
        raise ValueError("Changed evaluation panel: " + corpus)
if (len(final["probes"]) != 8 or final["membership"]["test_len256"]["count"] != 3273
        or final["membership"]["test_rdkit"]["count"] != 3300):
    raise ValueError("Wrong ChEBI/probe denominators")

enum = sealed(Path("cache/m8_2_enum/manifest.json"))
sealed(oof/"metrics.json")
pairs = read(oof/"metrics.json")
if (not pairs["complete"] or pairs["smoke"] or pairs["zero_val_test_overlap"] != 0
        or not pairs["total_pairs"] or pairs["pairs_sha256"] != sha(oof/"pairs.pt")
        or pairs["sft_sha256"] != source["checkpoints"]["sft"]):
    raise ValueError("Invalid OOF pair provenance")
for label in "AB":
    path = Path("runs", "stage8_2_oof_"+label, "metrics.json")
    if not read(path)["training_complete"] or include(path) != pairs["folds"][label]["report_sha256"]:
        raise ValueError("Incomplete or changed Deep fold " + label)
for mode, run, dst in (("sft", sft, "dualspace_aug_best.pt"), ("rpo", rpo, "rpo_best.pt")):
    path = Path("runs", run, "metrics.json")
    report = read(path)
    best = include(Path("checkpoints", run, "best.pt"), dst)
    if (not report["training_complete"] or include(path) != source["reports"][mode]
            or report["source"]["enum_sha256"] != enum
            or not best == source["checkpoints"][mode] == report["best_sha256"] == report["leaders"]["deep"]["sha256"]):
        raise ValueError("Wrong EMA or training report: " + mode)
    if mode == "sft" and report["leaders"]["broad"]["sha256"] != pairs["broad_sha256"]:
        raise ValueError("Wrong Broad parent")
    if mode == "rpo" and any(report["source"][k] != pairs[k] for k in
                             ("sft_sha256", "broad_sha256", "pairs_sha256", "total_pairs")):
        raise ValueError("Wrong RPO parents")
for path, (digest, size, name) in sorted(export.items()):
    print(digest, size, path, name)
PY
}

tmp=$(mktemp -d "$dest/.verify.XXXXXXXX")
trap 'rm -f -- "$tmp/before" "$tmp/after" "$tmp/sums"; rmdir -- "$tmp"' EXIT
inventory >"$tmp/before"
[[ $(wc -l <"$tmp/before") == 25 ]]
[[ ! -L SHA256SUMS ]]
needed=0
while read -r hash size remote local; do
    [[ $hash =~ ^[0-9a-f]{64}$ && $size =~ ^[0-9]+$ ]]
    case "$remote:$local" in
        checkpoints/stage8_2_dualspace_aug/best.pt:dualspace_aug_best.pt|checkpoints/stage8_2_rpo/best.pt:rpo_best.pt) ;;
        *)
            [[ $local == "$remote" && $local =~ ^(cache/m8_2_enum|runs/stage8_2_(dualspace_aug|rpo|oof_[AB]|oof_pairs)|runs/stage8_m8_2)/[a-z_]+(\.lock)?\.(json|sha256)$ ]]
            [[ $local != *_predictions.json ]]
            [[ ! -L ${local%%/*} && ! -L ${local%/*} ]]
            mkdir -p "${local%/*}"
            ;;
    esac
    [[ ! -L $local && ! -L $local.partial && $(realpath -m "$local") == "$dest/$local" ]]
    if [[ -e $local ]]; then
        [[ -f $local ]]
        echo "$hash  $local" | sha256sum -c -
    else
        needed=$((needed+size))
    fi
    echo "$hash  $local" >>"$tmp/sums"
done <"$tmp/before"
[[ $(df -B1 --output=avail . | tail -1) -gt $((needed+256*1024*1024)) ]] || {
    echo 'Insufficient free space on E:' >&2; exit 1
}
while read -r hash size remote local; do
    [[ ! -e $local ]] || continue
    [[ ! -e $local.partial || ( -f $local.partial && $(stat -c %h "$local.partial") == 1 ) ]]
    rsync -t --partial --append-verify -e "${conn[*]}" "a800:$root/$remote" "$local.partial"
    echo "$hash  $local.partial" | sha256sum -c -
    mv -- "$local.partial" "$local"
done <"$tmp/before"
inventory >"$tmp/after"
cmp "$tmp/before" "$tmp/after"
sha256sum -c "$tmp/sums"
mv -- "$tmp/sums" SHA256SUMS
sha256sum -c SHA256SUMS
"${conn[@]}" a800 'df -h /root/autodl-tmp'
df -h .
