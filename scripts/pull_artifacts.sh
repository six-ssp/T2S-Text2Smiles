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
mkdir -p "$dest"
case "${1:-m0}" in
  m0)
    mkdir -p "$dest/m0"
    for name in data_stats vocab_selfies vocab_smiles; do
      echo "$name.json"
    done | rsync -av --files-from=- --max-size=1m -e "${ssh_cmd[*]}" \
      "$COLAB_SSH:$WORK_ROOT/data/chebi20/" "$dest/m0/"
    ;;
  runs)
    if [[ ${2:-} == m6_fold || ${2:-} == m6_1b ]]; then
      # m6_fold can run immediately after B3. Only this sealed training bank
      # leaves Colab; the teacher and both validation banks are hash-only.
      [[ $WORK_ROOT =~ ^/content/[a-zA-Z0-9_./-]+$ && $WORK_ROOT != *..* ]]
      mkdir -p "$dest/m6_1"
      cd "$dest/m6_1"
      files=(runs/stage6_hybrid_v3/fold_d_beams.pt)
      names=(fold_d_beams.pt)
      remote_only=(checkpoints/stage6_hybrid_v3/broad_ep3_ema.pt)
      if [[ $2 == m6_1b ]]; then
        files+=(checkpoints/stage6_hybrid_v3/best.pt runs/stage6_m6_1/metrics.json)
        names+=(hybrid_v3_best.pt metrics.json)
        remote_only+=(runs/stage6_m6_1/val_512_beams.pt runs/stage6_m6_1/val_512_beams16.pt
                      data/m6/splits.json data/m6/m6_negatives.json)
      fi
      seal=$("${ssh_cmd[@]}" "$COLAB_SSH" "cat '$WORK_ROOT/runs/stage6_hybrid_v3/fold_d_seal.json'")
      hashes=$("${ssh_cmd[@]}" "$COLAB_SSH" "cd '$WORK_ROOT' && sha256sum ${files[*]} ${remote_only[*]}")
      for i in "${!files[@]}"; do
        rsync -tv --checksum --partial-dir=.partial --max-size=550m -e "${ssh_cmd[*]}" \
          "$COLAB_SSH:$WORK_ROOT/${files[i]}" "${names[i]}.new"
      done
      python3 - "$seal" "$hashes" "${names[@]}" <<'PY'
import hashlib, json, sys
from pathlib import Path

seal = json.loads(sys.argv[1])
hashes = [line.split()[0] for line in sys.argv[2].splitlines()]
names = sys.argv[3:]
if (len(names), len(hashes)) not in ((1, 2), (3, 8)):
    raise SystemExit("Invalid M6-1B SHA-256 response")
for name, expected in zip(names, hashes):
    h = hashlib.sha256()
    with Path(name + ".new").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise SystemExit("Digest mismatch: " + name)
    print("Verified", name, expected)

identity = seal["identity"]
source = identity["source"]
if (seal["bank_sha256"] != hashes[0] or seal["count"] != 3072 or identity["count"] != 3072
        or not hashes[len(names)] == seal["teacher_sha256"] == identity["teacher_sha256"]
        or identity["split"] != "fold_d" or identity["broad_epoch"] != 3
        or identity["beam_size"] != 10 or identity["length_penalty"] != .6
        or source["prior_lineage"] != "m5_v2"
        or source["align_sha256"] != "d0ff70e9f7ec740453ad27cfbbde3481b028fcee5a0ef7bd09a3d45adcd7fe32"
        or source["mlp_sha256"] != "06c9d3f851766e25979131daf17634440992842e3ac58c73e533502e7495c66d"
        or source["metrics_sha256"] != "f164aa9b4293f0d1fa8d63c92d347cb81de377f5f4d79d9beeb8ede9ab20277e"):
    raise SystemExit("Wrong M5-1 provenance, teacher or Fold D seal")
if len(names) == 3:
    r = json.loads(Path("metrics.json.new").read_bytes())
    h, val = r["hybrid"], r["val_512"]
    if (not r["complete"] or not r["validation_only"] or r["prior_lineage"] != "m5_v2"
            or not h["training_complete"] or len(h["history"]) != 38 or h["source"] != source
            or not h["fold_d"] == r["fold_d"] == seal or h["teacher_sha256"] != seal["teacher_sha256"]
            or not h["best_sha256"] == h["leaders"]["deep"]["sha256"] == hashes[1]
            or r["checkpoint_sha256"] != {"hybrid_v3_best.pt": hashes[1]}
            or val["count"] != 512 or val["split"] != "val_len256"
            or [val["banks"][b]["bank_sha256"] for b in ("beam10", "beam16")] != hashes[4:6]
            or not r["splits_sha256"] == source["splits_sha256"] == hashes[6]
            or r["negatives_sha256"] != hashes[7] or r["negatives"]["overlap"]
            or any(r["splits"]["overlap"].values())):
        raise SystemExit("M6-1B incomplete, inconsistent or leaking")
elif Path("metrics.json").exists() and json.loads(Path("metrics.json").read_bytes())["fold_d"] != seal:
    raise SystemExit("Refusing to mix a new Fold D bank with an earlier backup")
# Publish metrics last, after all hashes and cross-file bindings have passed.
for name in names:
    Path(name + ".new").replace(name)
PY
      exit 0
    fi
    if [[ ${2:-} == m6_1 ]]; then
      # No split IDs, score shards, beam banks, latest states or caches go to Windows.
      mkdir -p "$dest/m6_1"
      cd "$dest/m6_1"
      files=(checkpoints/stage6_align_v3/best.pt checkpoints/stage6_mlp_v3/best.pt
             checkpoints/stage6_flow_control/best.pt checkpoints/stage6_hybrid_v3/best.pt
             runs/stage6_m6_1/metrics.json)
      names=(align_v3_best.pt mlp_v3_best.pt flow_v3_best.pt hybrid_v3_best.pt metrics.json)
      hashes=$("${ssh_cmd[@]}" "$COLAB_SSH" "cd '$WORK_ROOT' && sha256sum ${files[*]}")
      for i in "${!files[@]}"; do
        rsync -tv --checksum --partial-dir=.partial --max-size=550m -e "${ssh_cmd[*]}" \
          "$COLAB_SSH:$WORK_ROOT/${files[i]}" "${names[i]}.new"
      done
      python3 - "$hashes" "${names[@]}" <<'PY'
import hashlib, json, sys
from pathlib import Path

hashes = [line.split()[0] for line in sys.argv[1].splitlines()]
names = sys.argv[2:]
if len(hashes) != 5 or len(names) != 5:
    raise SystemExit("Invalid M6-1 transfer")
for name, expected in zip(names, hashes):
    h = hashlib.sha256()
    with Path(name + ".new").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise SystemExit("Digest mismatch: " + name)
    print("Verified", name, expected)
r = json.loads(Path("metrics.json.new").read_bytes())
if (not r["complete"] or not r["validation_only"] or r["val_512"]["count"] != 512
        or r["fold_d"]["count"] != 3072 or any(r["splits"]["overlap"].values())
        or r["negatives"]["overlap"] or r["checkpoint_sha256"] != dict(zip(names[:-1], hashes[:-1]))):
    raise SystemExit("M6-1 incomplete, inconsistent or leaking")
for name in names:
    Path(name + ".new").replace(name)
PY
      exit 0
    fi
    if [[ ${2:-} == m5_hybrid ]]; then
      # Only the EMA checkpoint and aggregate reports. Never pull PCDes rows, caches or beams.
      mkdir -p "$dest/m5_hybrid"
      cd "$dest/m5_hybrid"
      files=(checkpoints/stage5_hybrid_v2/best.pt
             runs/stage5_hybrid_v2/metrics.json
             runs/stage5_hybrid_v2/pcdes_zeroshot.json)
      names=(hybrid_v2_best.pt metrics.json pcdes_zeroshot.json)
      hashes=$("${ssh_cmd[@]}" "$COLAB_SSH" "cd '$WORK_ROOT' && sha256sum ${files[*]}")
      for i in "${!files[@]}"; do
        rsync -tv --checksum --partial-dir=.partial --max-size=550m -e "${ssh_cmd[*]}" \
          "$COLAB_SSH:$WORK_ROOT/${files[i]}" "${names[i]}.new"
      done
      python3 - "$hashes" "${names[@]}" <<'PY'
import hashlib, json, sys
from pathlib import Path

hashes = [line.split()[0] for line in sys.argv[1].splitlines()]
names = sys.argv[2:]
if len(hashes) != len(names):
    raise SystemExit("Invalid SHA-256 response")
for name, expected in zip(names, hashes):
    digest = hashlib.sha256()
    with Path(name + ".new").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit("Digest mismatch: " + name)
    print("Verified", name, expected)
report, pcdes = [json.loads(Path(name + ".new").read_bytes()) for name in names[1:]]
if not report["best_sha256"] == pcdes["best_sha256"] == hashes[0]:
    raise SystemExit("M5-2 reports disagree with the EMA checkpoint")
if pcdes["metrics_sha256"] != hashes[1] or pcdes["weights_sha256"] != report["weights_sha256"]:
    raise SystemExit("PCDes was evaluated against different ChEBI-20 metrics")
audit = pcdes["audit"]
if (pcdes["smoke"] or pcdes["retuned"] or any(audit["overlap"].values())
        or any(audit["strict_overlap"].values())):
    raise SystemExit("PCDes split or zero-shot protocol mismatch")
if (not report["evaluation_complete"] or len(report["probes"]) != 8
        or report["test_len256"]["beam10_weighted"]["count"] != 3273
        or report["test_rdkit"]["beam10_weighted"]["count"] != 3300
        or not 0 < pcdes["paired_disjoint"]["count"] == audit["selected"] <= 1500
        or not 0 <= pcdes["all_disjoint"]["count"] == audit["all_disjoint"] <= audit["selected"]):
    raise SystemExit("Incomplete M5-2 evaluation")
# Publish metrics last, after all three transfers have been validated.
for name in (names[0], names[2], names[1]):
    Path(name + ".new").replace(name)
PY
      exit 0
    fi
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
    [[ $# == 1 ]] || { echo "Usage: $0 runs [m1|m1_v2 [metadata]|m1_v2_a|m2|m3|m4|m5_align|m5_hybrid|m6_1|m6_fold|m6_1b]" >&2; exit 1; }
    # M5-2 must go through the dedicated verified three-file backup above.
    rsync -av -e "${ssh_cmd[*]}" --prune-empty-dirs --exclude='stage6_*/' --exclude='m6/' \
      --exclude='stage5_hybrid_v2/' --exclude='pcdes/' --include='*/' \
      --include=metrics.json --include='*manifest*.json' --include=best.pt --exclude='*' \
      "$COLAB_SSH:$WORK_ROOT/" "$dest/"
    ;;
  *) echo "Usage: $0 [m0|runs [m1|m1_v2 [metadata]|m1_v2_a|m2|m3|m4|m5_align|m5_hybrid|m6_1|m6_fold|m6_1b]]" >&2; exit 1 ;;
esac
