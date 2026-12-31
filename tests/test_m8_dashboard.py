"""Synthetic M8 telemetry and artifact verification. No daemon or SSH needed."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import dashboard_server as dash


def train(mode):
    baseline = dict(step=0, val_exact_256=.25, val_valid_256=1., val_morgan_256=.6,
                    val_nll_256=.5, retention=dict(val_exact_256=.2, val_nll_256=.4))
    rollout = dict(step=25, reward_total=.42, r_exact=.125, validity=.92, kl=.01, active_group_frac=.75)
    return dict(history=[baseline, rollout], best_step=0, status="running", total_steps=1500,
                config=dict(mode=mode, total_steps=1500))


def test_m8_live_both_arms_and_resume():
    tiered, control = dash.GRPO_RUNS
    data = train("tiered")
    data["history"].insert(1, dict(step=25, reward_total=.1))
    other = train("exact_only")
    other["history"][1]["reward_total"] = .125
    output = f"""__GPU__
A800, 92, 21000, 81920, 50, 250
__TMUX__
{tiered}: 1 windows
__LOGS__
__ACTIVE__
/logs/{tiered}.log
__ROWS__
{{"step":25,"kl":0.01}}
__TAIL__
__CHECKPOINTS__
__{tiered}__
{json.dumps(data, indent=2)}
__{control}__
{json.dumps(other)}
"""
    snapshot = dash.parse_remote(output)
    for state in (snapshot, dash.merge_snapshot(None, snapshot)):
        run = state["run"]
        assert run["grpo"] and run["running"] and run["best_step"] == 0
        assert [r["step"] for r in run["history"]] == [0, 25]
        assert run["history"][0]["validity"] is None
        assert run["history"][1]["validity"] == .92
        m = run["summary"]
        assert m["exact_match"] == .25 and m["validity"] == 1 and m["retention_exact"] == .2
        assert m["retention_limit"] == pytest.approx(.55) and m["eval_step"] == 0
        assert m["kl"] == .01 and m["reward_total"] == .42 and m["active_group_frac"] == .75
        assert state["grpo"][control]["summary"]["reward_total"] == .125
    # Missing or truncated atomic report: log telemetry alone still works.
    run = dash.parse_remote(output.split("__" + tiered + "__")[0])["run"]
    assert run["grpo"] and run["summary"]["kl"] == .01
    decoded = dash.parse_log('{"split":"val","model":"tiered","decoder":"raw16"}')
    assert decoded["summary"]["decoder"] == "raw16"


def artifact_tree(root):
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(data).encode())
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def row(n):
        return dict(count=n, exact_count=10, exact_match=10/n, inchi_exact_count=11)

    source = dict(smoke=False, reports={}, checkpoints={})
    for mode in ("tiered", "exact_only"):
        stage = "stage8_grpo_" + mode
        best = root / "checkpoints" / stage / "best.pt"
        sha = source["checkpoints"][mode] = write(best, mode)
        best.with_name("latest.pt").touch()
        report = root / "runs" / stage / "metrics.json"
        source["reports"][mode] = write(report, dict(train(mode), step=1500, status="completed",
                                                     training_complete=True, best_sha256=sha))
        report.with_name("train.lock").touch()
    folder = root / "runs" / dash.M81
    modes = ("sft", "tiered", "exact_only")
    decoders = ("greedy", "raw5", "raw10", "raw16", "space")
    val = dict(oracle={m: row(512) for m in modes},
               generation={m + "_" + d: row(512) for m in modes for d in decoders})
    prod = dict(model="exact_only", decoder="space", a=.9, b=.1)
    sha = write(folder / "weights.json", dict(source=source, production=prod,
                                              validation_sha256=write(folder / "validation.json", val)))
    (folder / "weights.lock.sha256").write_text(sha)
    (folder / "eval.lock").touch()
    header = dict(weights_sha256=sha, production=prod, complete=True)
    external = dict(header, retuned=False, paired_disjoint=dict(generation=dict(exact_only_space=row(583))),
                    all_disjoint=dict(generation=dict(exact_only_space=row(570))))
    report = dict(header, test_previously_seen=True, val_512=val, source=source,
                  pcdes_sha256=write(folder / "pcdes_zeroshot.json", external),
                  test_len256=dict(exact_only_space=row(3273)), test_rdkit=dict(exact_only_space=row(3300)))
    write(folder / "metrics.json", report)
    return folder


def test_m8_sealed_dashboard(tmp_path):
    folder = artifact_tree(tmp_path / "m8_1")
    found = dash.load_artifacts(tmp_path)
    assert not found["errors"]
    assert all(found["runs"][k]["complete"] for k in dash.GRPO_RUNS)
    run = found["runs"][dash.M81]
    assert run["summary"]["count"] == 3273 and run["summary"]["exact_count"] == 10
    assert run["val_512"]["sft"]["oracle"]["count"] == 512
    assert run["locked"]["all_disjoint"]["inchi_exact_count"] == 11
    for name in ("pcdes_zeroshot.json", "weights.json", "../stage8_grpo_tiered/metrics.json"):
        path = folder / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        damaged = dash.load_artifacts(tmp_path)
        assert damaged["errors"] and dash.M81 not in damaged["runs"]
        path.write_bytes(original)


def test_m8_pull_requires_reverified_sources_and_low_headroom(tmp_path, monkeypatch, capsys):
    # Exercise the exact remote-side verifier locally on synthetic byte strings.
    folder = artifact_tree(tmp_path)
    legacy = tmp_path / "checkpoints/stage7_hybrid_v4_clean/latest.pt"
    legacy.parent.mkdir()
    legacy.touch()
    program = Path("scripts/pull_m8_1.sh").read_text(encoding="utf8")
    body = program.split("<<'PY'\n")[1].split("\nPY\n")[0]
    body = body.replace('Path("/root/autodl-tmp/t2s_work")', 'Path.cwd()')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=lambda *_: None))

    def run(arg, free=14):
        monkeypatch.setattr(sys, "argv", ["-", arg])
        monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=free * 2**30))
        workspace = {}
        try:
            exec(compile(body, "inventory", "exec"), workspace)
        finally:
            for handle in workspace.get("locks", []):
                handle.close()

    run("inventory")
    manifest = capsys.readouterr().out
    assert len(manifest.splitlines()) == 7 and "latest" not in manifest
    seal = hashlib.sha256(manifest.encode()).hexdigest()
    run(seal, free=15)
    targets = list(tmp_path.glob("checkpoints/stage8_*/latest.pt"))
    assert len(targets) == 2
    with pytest.raises(ValueError, match="drift"):
        run("0" * 64)
    assert all(p.exists() for p in targets)
    run(seal)
    assert legacy.exists() and not any(p.exists() for p in targets)
    (folder / "weights.lock.sha256").write_text("0" * 64)
    with pytest.raises(ValueError, match="unsealed"):
        run("inventory")


def test_m8_frontend_labels():
    html = dash.INDEX.read_text(encoding="utf8")
    for label in (*dash.GRPO_RUNS, dash.M81, "总奖励", "空间余弦", "Tanimoto", "分子式", "手性",
                  "Exact", "KL 散度", "有效组占比", "验证集 Greedy Exact", "Retention R"):
        assert label in html
    if shutil.which("node"):
        js = html.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "--check"], input=js.encode(), check=True, capture_output=True)
