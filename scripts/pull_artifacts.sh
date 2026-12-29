#!/usr/bin/env bash
# WSL only. Default: just the three M0 metadata files. No JSONL or raw data.
set -euo pipefail
COLAB_SSH="${COLAB_SSH:-colab}"
remote="${COLAB_REMOTE_DIR:-/content/T2S-Text2Smiles}"
dest=/mnt/e/t2s_artifacts
mountpoint -q /mnt/e || { echo "E: not mounted" >&2; exit 1; }
ssh_cmd=(ssh -o ServerAliveInterval=30)
if [[ -n ${T2S_SSH_SOCKET:-} ]]; then ssh_cmd+=(-S "$T2S_SSH_SOCKET"); fi
if [[ -n ${COLAB_SSH_PORT:-} ]]; then ssh_cmd+=(-p "$COLAB_SSH_PORT"); fi
if [[ -z ${WORK_ROOT:-} ]]; then
  WORK_ROOT=$("${ssh_cmd[@]}" "$COLAB_SSH" "cd '$remote' && source scripts/colab_env.sh && echo \"\$WORK_ROOT\"")
fi
[[ $WORK_ROOT == /content/* ]]
mkdir -p "$dest/m0"
case "${1:-m0}" in
  m0)
    for name in data_stats vocab_selfies vocab_smiles; do
      echo "$name.json"
    done | rsync -av --files-from=- --max-size=1m -e "${ssh_cmd[*]}" \
      "$COLAB_SSH:$WORK_ROOT/data/chebi20/" "$dest/m0/"
    ;;
  runs)
    if [[ ${2:-} == m5_align ]]; then
      mkdir -p "$dest/m5_align"
      cd "$dest/m5_align"
      # Keep corpora, augmented views, hard negatives, caches, beams and resumes remote.
      for pair in runs/stage5_align_v2/metrics.json:metrics.json \
          checkpoints/stage5_align_v2/best.pt:best.pt \
          checkpoints/stage3a_mlp_v2/best.pt:mlp_v2_best.pt; do
        name=${pair#*:}
        rsync -av --partial-dir=.partial --max-size=500m -e "${ssh_cmd[*]}" \
          "$COLAB_SSH:$WORK_ROOT/${pair%:*}" "$name.new"
      done
      python3 - <<'PY'
import hashlib, json
from pathlib import Path

report = json.loads(Path("metrics.json.new").read_text())
if (any(report["pubchemstm"]["overlap"].values()) or any(report["negatives"]["overlap"].values())
        or report["beam"]["test_len256"]["v2"]["count"] != 3273
        or report["retrieval"]["v2"]["val_len256"]["full"]["count"] != 3274):
    raise SystemExit("Incomplete M5-1 report or overlapping keys")
for name, expected in [("best.pt", report["best_sha256"]),
                       ("mlp_v2_best.pt", report["mlp_v2"]["best_sha256"])]:
    h = hashlib.sha256()
    with Path(name + ".new").open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise SystemExit("Digest mismatch: " + name)
    print("Verified", name, expected)
for name in ("best.pt", "mlp_v2_best.pt", "metrics.json"):
    Path(name + ".new").replace(name)
print("metrics.json", hashlib.sha256(Path("metrics.json").read_bytes()).hexdigest())
PY
      exit 0
    fi
    if [[ ${2:-} == m4 ]]; then
      target="$dest/m4"
      mkdir -p "$target"
      cd "$target"
      # Keep resumes, candidate banks, predictions and data on Colab.
      for file in checkpoints/stage4_hybrid/best.pt runs/stage4_eval/m4a_rerank_metrics.json runs/stage4_eval/metrics.json; do
        name=${file##*/}
        if [[ $name == best.pt ]]; then name=hybrid_best.pt; fi
        rsync -av --partial-dir=.partial --max-size=550m -e "${ssh_cmd[*]}" \
          "$COLAB_SSH:$WORK_ROOT/$file" "$name"
      done
      python3 - <<'PY'
import hashlib, json
from pathlib import Path

report = json.loads(Path("metrics.json").read_text())
if report["m4a"] != json.loads(Path("m4a_rerank_metrics.json").read_text()):
    raise SystemExit("M4-A report mismatch")
digest = hashlib.sha256()
with Path("hybrid_best.pt").open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024**2), b""):
        digest.update(chunk)
if digest.hexdigest() != report["best_sha256"]:
    raise SystemExit("Hybrid digest mismatch")
print("Verified hybrid_best.pt", digest.hexdigest())
PY
      exit 0
    fi
    if [[ ${2:-} == m3 ]]; then
      mkdir -p "$dest"/{m3,m3a,m3b}
      for entry in stage3a_mlp:mlp_best.pt stage3b_flow:flow_best.pt stage3_eval:metrics.json; do
        run=${entry%:*}
        name=${entry#*:}
        source="checkpoints/$run/best.pt"
        if [[ $name == metrics.json ]]; then source="runs/$run/metrics.json"; fi
        rsync -av --partial-dir=.partial --max-size=200m -e "${ssh_cmd[*]}" \
          "$COLAB_SSH:$WORK_ROOT/$source" "$dest/m3/$name"
      done
      cd "$dest"
      python3 - <<'PY'
import hashlib, json
from pathlib import Path

metrics = json.loads(Path("m3/metrics.json").read_text())
for label, kind, run, model, name in (
    ("m3a", "mlp_baseline", "stage3a_mlp", "mlp", "mlp_best.pt"),
    ("m3b", "flow_prior", "stage3b_flow", "flow_8", "flow_best.pt"),
):
    h = hashlib.sha256()
    with Path("m3", name).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    report = metrics["training"][run]
    if not h.hexdigest() == metrics["lock"]["sha256"][kind] == report["best_sha256"]:
        raise SystemExit(f"{name}: SHA256 mismatch")
    print("Verified", name, h.hexdigest())
    view = dict(report, test=metrics["test_len256"][model], model=model,
                test_rdkit=metrics["test_rdkit"][model])
    tmp = Path(label, "metrics.tmp")
    tmp.write_text(json.dumps(view, indent=2, allow_nan=False))
    tmp.replace(Path(label, "metrics.json"))
PY
      exit 0
    fi
    if [[ ${2:-} == m2 || ${2:-} == m1_v2_a ]]; then
      if [[ $2 == m2 ]]; then
        target="$dest/m2"
        files=(runs/stage2_align/metrics.json checkpoints/stage2_align/best.pt latent_cache/latent_stats.pt)
      else
        target="$dest/m1_v2"
        files=(runs/stage1_vae_v2/best_a_metrics.json checkpoints/stage1_vae_v2/best_a.pt)
      fi
      mkdir -p "$target"
      sources=()
      for file in "${files[@]}"; do sources+=("$COLAB_SSH:$WORK_ROOT/$file"); done
      rsync -av --partial-dir=.partial --max-size=550m -e "${ssh_cmd[*]}" "${sources[@]}" "$target/"
      cd "$target"
      python3 - "$2" <<'PY'
import hashlib, json, sys
from pathlib import Path

def verify(name, expected):
    h = hashlib.sha256()
    with Path(name).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise SystemExit(f"{name}: SHA256 mismatch")
    print("Verified", name, expected)

if sys.argv[1] == "m2":
    report = json.loads(Path("metrics.json").read_text())
    verify("best.pt", report["best_sha256"])
    verify("latent_stats.pt", report["cache"]["stats_sha256"])
else:
    report = json.loads(Path("best_a_metrics.json").read_text())
    verify("best_a.pt", report["best_sha256"])
PY
      exit 0
    fi
    if [[ ${2:-} == m1 || ${2:-} == m1_v2 ]]; then
      target="$dest/$2"
      mkdir -p "$target"
      run=stage1_vae
      files=()
      limit=200m
      if [[ $2 == m1_v2 ]]; then
        run=stage1_vae_v2
        files+=(data/stage1_unlabeled/unlabeled_manifest.json
                data/stage1_unlabeled/vocab_selfies_v2.json runs/stage1_vae/v1_diag.json)
      fi
      if [[ $2 == m1_v2 && ${3:-} == metadata ]]; then
        limit=100k
      else
        files+=("runs/$run/metrics.json" "checkpoints/$run/best.pt")
      fi
      # Colab permits one SSH connection. Transfer the explicit allowlist together.
      sources=()
      for file in "${files[@]}"; do sources+=("$COLAB_SSH:$WORK_ROOT/$file"); done
      rsync -av --partial-dir=.partial --max-size="$limit" -e "${ssh_cmd[*]}" "${sources[@]}" "$target/"
      cd "$target"
      python3 - "$2" "$limit" <<'PY'
import hashlib, json, sys
from pathlib import Path

if sys.argv[1] == "m1_v2":
    meta = json.loads(Path("unlabeled_manifest.json").read_text())
    if any(meta["overlap"].values()) or meta["vocab_sha256"] != hashlib.sha256(
            Path("vocab_selfies_v2.json").read_bytes()).hexdigest():
        raise SystemExit("Check split overlap and vocabulary hash")
    print("Verified vocabulary and overlap", meta["rows"], meta["overlap"])
    if sys.argv[2] == "100k":
        raise SystemExit(0)
report = json.loads(Path("metrics.json").read_text())
if sys.argv[1] == "m1_v2" and report["data"]["cache"]["union"] != meta:
    raise SystemExit("Mismatched corpus manifest")
with Path("best.pt").open("rb") as f:
    checksum = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        checksum.update(chunk)
if report["best_sha256"] != checksum.hexdigest():
    raise SystemExit("Incomplete run or mismatched best.pt")
print("Verified best.pt", checksum.hexdigest())
PY
      exit 0
    fi
    [[ $# == 1 ]] || { echo "Usage: $0 runs [m1|m1_v2 [metadata]|m1_v2_a|m2|m3|m4|m5_align]" >&2; exit 1; }
    rsync -av -e "${ssh_cmd[*]}" --prune-empty-dirs --include='*/' \
      --include=metrics.json --include='*manifest*.json' --include=best.pt --exclude='*' \
      "$COLAB_SSH:$WORK_ROOT/" "$dest/"
    ;;
  *) echo "Usage: $0 [m0|runs [m1|m1_v2 [metadata]]]" >&2; exit 1 ;;
esac
