"""Offline verification of the M9-1 selection lock and compact text cache."""
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_m9_1

    return eval_m9_1


def test_m9_pcdes_subset_counts_occurrences_and_uses_matched_baselines(stage):
    a = dict(inchikey="alpha", text="A")
    b = dict(inchikey="alpha", text="B")
    assert stage._subset([a, a, b], [b, a]) == [2, 0]
    with pytest.raises(ValueError, match="PCDes"):
        stage._subset([a, b], [a, a])
    result = stage._comparison({k: {"t2m_r@1": .5, "m2t_r@1": .5} for k in stage.V4_R1})
    assert result["pcdes_570"]["delta_pp"]["t2m"] == pytest.approx(12.63)
    assert result["pcdes_583"]["delta_pp"]["t2m"] == pytest.approx(12.78)
    assert result["test_len256"]["delta_pp"]["m2t"] == pytest.approx(-21.40)


def test_m9_smoke_resume_export_without_reopening_heldout(stage, monkeypatch, tmp_path):
    folder, cache = tmp_path / "runs" / stage.RUN, tmp_path / stage.CACHE
    monkeypatch.setattr(stage, "SHARD_SIZE", 2)
    original = stage._vectors

    def interrupt(*args):
        if (cache / "progress.json").exists():
            raise InterruptedError
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(stage, "_vectors", interrupt)
        with pytest.raises(InterruptedError):
            stage.run(tmp_path, smoke=True)
    first = cache / "train_no_leak/00000.pt"
    stamp = first.stat().st_mtime_ns
    assert (folder / "scores.sha256").is_file() and not (folder / "eval_m9_1.json").exists()

    def no_reassessment(*args):
        pytest.fail("Held-out scoring was repeated on export resume")

    monkeypatch.setattr(stage, "_assess", no_reassessment)
    report = stage.run(tmp_path, smoke=True)
    assert report["complete"] and report["smoke"] and not report["retuned"]
    assert report["weights_sha256"] == stage.data.sha(folder / "weights.json")
    assert report["text_cache"]["sha256"] == stage.data.sha(cache / "manifest.json")
    assert report == json.loads((folder / "eval_m9_1.json").read_bytes())
    assert set(report["reconstruction"]) == set(stage.RECON)
    assert set(report["retrieval"]) == set(stage.RECON) | {"pcdes_583"}
    for panel in report["retrieval"].values():
        for direction in ("t2m", "m2t"):
            recalls = [panel[f"{direction}_r@{k}"] for k in (1, 5, 10)]
            assert 0 <= recalls[0] <= recalls[1] <= recalls[2] <= 1
    for name, panel in report["reconstruction"].items():
        assert panel["count"] == report["retrieval"][name]["count"]
        assert {"validity", "uniqueness", "novelty", "maccs_fts", "rdk_fts", "morgan_fts",
                "exact_match", "exact_count", "fcd"} <= panel.keys()
    manifest = json.loads((cache / "manifest.json").read_bytes())
    assert manifest["counts"] == {"train_no_leak": 4, "external": 4, "val": 3, "retention": 2}
    assert manifest["online_bit_exact_rows"] == 3 and first.stat().st_mtime_ns == stamp
    assert set(manifest["splits"]) == set(stage.CACHE_INPUTS)
    indices = []
    for key in ("train_no_leak", "external"):
        for shard in manifest["splits"][key]["shards"]:
            saved = stage.read_pt(cache / key / shard["file"])
            indices.extend(saved["row_index"].tolist())
            assert all((source == "chebi") == (key == "train_no_leak") for source in saved["source"])
            for feature in ("e_text", "pooled"):
                assert saved[feature].dtype == torch.float16 and saved[feature].shape == (2, 64)
    assert sorted(indices) == list(range(8))
    assert stage.run(tmp_path, smoke=True) == report
    with first.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="shard"):
        stage.run(tmp_path, smoke=True)
