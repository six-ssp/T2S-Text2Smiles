"""Exercise the public commands without launching training or opening datasets."""
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

import pipelines
from scripts import mainline_backend as backend

ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted((ROOT / "pipelines").glob("*.py"))
CONFIGS = sorted((ROOT / "configs/mainline").glob("*.yaml"))
INTERNAL = re.compile(
    r"(?<![a-z0-9])m\d+(?![a-z0-9])|stage[\s_-]*9|autodl|colab|codex|seetacloud|pilot|\b(?:t4|a800)\b",
    re.I,
)


@pytest.mark.parametrize("path", MODULES, ids=lambda path: path.name)
def test_import_and_help(path, tmp_path):
    module = import_module("pipelines" if path.stem == "__init__" else "pipelines." + path.stem)
    assert Path(module.__file__).resolve() == path
    result = subprocess.run([sys.executable, str(path), "--help"], cwd=tmp_path, check=True,
                            capture_output=True, text=True)
    assert "usage:" in result.stdout and not result.stderr
    assert not INTERNAL.search(result.stdout)


def relative_targets(text):
    # Bracketed stereocenters in inline SMILES are not Markdown links.
    prose = re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.S)
    for href in re.findall(r"\[[^\]\n]*\]\(([^)\s]+)\)", prose):
        target = href.split("#")[0]
        if target and "://" not in target:
            yield target


def test_public_surface():
    docs = [ROOT / "README.md", *(ROOT / "docs" / (name + ".md")
                                   for name in ("ARCHITECTURE", "BENCHMARKS", "REPRODUCIBILITY", "UNIFIED_BACKBONE"))]
    for path in MODULES + CONFIGS + docs:
        text = path.read_text(encoding="utf8")
        assert not INTERNAL.search(text), path
        if path in docs:
            for target in relative_targets(text):
                assert (path.parent / target).exists(), (path, target)


def test_archive_index_and_ledger_links():
    archive = ROOT / "docs" / "archive"
    index = (archive / "README.md").read_text(encoding="utf8")
    for name in ("M10_PILOT_REPORT.md", "RESULTS.md"):
        assert f"]({name})" in index
    for name in ("README.md", "RESULTS.md", "M10_PILOT_REPORT.md"):
        text = (archive / name).read_text(encoding="utf8")
        for target in relative_targets(text):
            assert (archive / target).is_file(), (name, target)


@pytest.fixture
def calls(tmp_path, monkeypatch):
    """Inspect the actual interpreter, filenames and argv at the process boundary."""
    records = []
    monkeypatch.setenv("WORK_ROOT", str(tmp_path))
    monkeypatch.setattr(backend, "WORKSPACE", tmp_path)
    monkeypatch.setattr(backend, "check_backbone", lambda root: None)

    def launch(cmd, *, cwd, env, **kwargs):
        interpreter, script, *flags = cmd
        assert interpreter == sys.executable and cwd == ROOT
        assert Path(script).is_file() and Path(script).parent == ROOT / "scripts"
        assert str(ROOT / "src") in env["PYTHONPATH"]
        if "--smoke-test" in flags:
            assert env["CUDA_VISIBLE_DEVICES"] == "" and env["HF_HUB_OFFLINE"] == "1"
            assert "WORK_ROOT" not in env
        records.append((Path(script).stem, *flags))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(pipelines.subprocess, "run", launch)
    return records


def invoke(name, *args):
    import_module("pipelines." + name).main(list(args))


def test_shared_stages(calls):
    invoke("prepare_corpus")
    invoke("train_vae", "--auto-resume")
    invoke("train_align", "--benchmark", "chebi20", "--auto-resume", "--assess-and-cache")
    invoke("train_generator", "--benchmark", "chebi20", "--auto-resume")
    assert calls == [
        ("prepare_m9_corpus",), ("train_vae_m9", "--auto-resume"),
        ("m9_backbone",), ("train_align_v5", "--auto-resume"), ("eval_m9_1",),
        ("prepare_m9_2_enum",), ("train_m9_2", "--auto-resume"),
    ]


def test_pcdes_branch(calls, tmp_path):
    invoke("train_align", "--benchmark", "pcdes", "--auto-resume")
    invoke("train_generator", "--benchmark", "pcdes", "--resume", str(tmp_path / "latest.pt"))
    assert calls == [
        ("prepare_m9_3_pcdes",), ("train_m9_3_align", "--auto-resume"),
        ("train_m9_3", "--resume", str(tmp_path / "latest.pt")),
    ]


@pytest.mark.parametrize("bench,program,suffix", [
    ("chebi20", "m9_2_verifier", "v3"), ("pcdes", "m9_3_verifier", "pcdes"),
])
def test_oof_then_matched_arms(calls, bench, program, suffix):
    invoke("train_verifier", "--benchmark", bench, "--auto-resume")
    assert calls == [
        (program, "--mine", "A", "--auto-resume"), (program, "--mine", "B", "--auto-resume"),
        (program, "--arm", "neuro_symbolic_" + suffix, "--auto-resume"),
        (program, "--arm", "smiles_only_" + suffix, "--auto-resume"),
    ]


@pytest.mark.parametrize("bench,program,folder", [
    ("chebi20", "eval_m9_2", "stage9_m9_2"), ("pcdes", "eval_m9_3", "stage9_m9_3"),
])
def test_validation_lock(calls, tmp_path, capsys, bench, program, folder):
    run = tmp_path / "runs" / folder
    run.mkdir(parents=True)
    digest = hashlib.sha256(b"{}").hexdigest()
    for name in ("weights.json", "metrics.json"):
        (run / name).write_bytes(b"{}")
    for name in ("weights.lock.sha256", "metrics.sha256"):
        (run / name).write_text(digest)
    command = ("evaluate", "--benchmark", bench)
    invoke(*command, "--validate")
    assert capsys.readouterr().out.strip() == digest
    invoke(*command, "--locked", digest)
    invoke(*command, "--smoke-test")
    for bad in ([], ["--locked", "invalid"], ["--validate", "--locked", digest],
                ["--smoke-test", "--validate"], ["--locked", "0" * 64]):
        with pytest.raises(SystemExit):
            invoke(*command, *bad)
    (run / "weights.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="seal"):
        invoke(*command, "--locked", digest)
    assert calls == [(program, "--validate"), (program, "--locked", digest), (program, "--smoke-test")]


def test_public_recipes_match_effective_production(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import train_align_v5
    import train_m9_2
    import train_vae_m9
    import m9_2_verifier
    import m9_3_verifier

    recipes = {path.stem: yaml.safe_load(path.read_bytes()) for path in CONFIGS}
    import unified_train
    assert recipes.pop("unified_backbone") == unified_train.recipe()
    assert recipes.keys() == {"corpus_and_vae", "generator_chebi20", "verifier"}
    assert train_vae_m9.CONFIG == train_align_v5.CONFIG
    shared = yaml.safe_load(train_vae_m9.CONFIG.read_bytes())
    shared["project"]["name"] = "T2S"
    assert recipes["corpus_and_vae"] == shared
    assert recipes["generator_chebi20"] == train_m9_2.config()
    for impl in (m9_2_verifier, m9_3_verifier):
        for arm in impl.ARMS:
            actual = impl.config(arm)
            if impl is m9_3_verifier:
                assert actual.pop("max_text_len") == 384
            actual.pop("arm")
            assert actual.pop("export_arm") == arm
            assert recipes["verifier"] == {"verifier": actual}


def test_config_drift_stops_before_launch(calls, tmp_path):
    path = tmp_path / "drift.yaml"
    path.write_text("seed: 41\n")
    with pytest.raises(ValueError, match="locked"):
        invoke("train_generator", "--benchmark", "chebi20", "--config", str(path))
    assert not calls


def test_no_verifier_fit_after_failed_mining(calls, monkeypatch):
    def fail(cmd, **kwargs):
        calls.append(cmd[2:])
        return subprocess.CompletedProcess(cmd, 7)

    monkeypatch.setattr(pipelines.subprocess, "run", fail)
    with pytest.raises(SystemExit) as error:
        invoke("train_verifier", "--benchmark", "pcdes", "--auto-resume")
    assert error.value.code == 7
    assert calls == [["--mine", "A", "--auto-resume"]]


def test_refuse_fallback_backbone(tmp_path):
    path = tmp_path / "runs/stage9_corpus/backbone.json"
    path.parent.mkdir(parents=True)
    info = dict(model=dict(text_in_dim=1024), layers=24, fallback_reason=None)
    path.write_text(json.dumps(info))
    backend.check_backbone(tmp_path)
    info.update(layers=12, fallback_reason="unavailable", model=dict(text_in_dim=768))
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="large"):
        backend.check_backbone(tmp_path)
