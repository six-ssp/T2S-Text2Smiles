"""M7-1 source and identity checks use synthetic molecules, no network or sealed corpora."""
from pathlib import Path

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_m7_corpus
    return prepare_m7_corpus


def test_corpus_offline(m):
    m.smoke()


def test_all_firewalls_and_union(m):
    denied = {k: {k} for k in ("val", "test_rdkit", "pcdes", "retention")}
    good, more, train = (dict(inchikey=s) for s in ("P", "U", "T"))
    ok = m.audit([good], [good, more], [train], denied)
    assert all(not any(check.values()) for check in ok.values())
    with pytest.raises(ValueError, match="missing"):
        m.audit([good], [more], [train], denied)
    with pytest.raises(ValueError, match="Incomplete"):
        m.audit([good], [good], [train], dict(denied, pcdes=set()))
    for key in (*denied, "T", "P"):
        bad = dict(inchikey=key)
        for pairs, extra in (([good, bad], [good, more]), ([good], [good, bad])):
            with pytest.raises(ValueError, match="Duplicate or leaked"):
                m.audit(pairs, extra, [train], denied)


def test_full_key_and_caption_quality(m):
    s1 = m.molecule("C[C@H](O)F")
    s2 = m.molecule("C[C@@H](O)F")
    assert s1["inchikey"] != s2["inchikey"]
    assert s1["inchikey"][:14] == s2["inchikey"][:14]
    assert m.description("One two three four five.") is None
    assert m.description("No information is available for this molecule.") is None
    assert m.description("X  " * 250) is None
    assert len(m.description("one\n two\t three four five six. " * 100)[1].split()) == 200
    s2.update(description="The   Retained\n Text", quality=42)
    assert m.merge({}, [s1, s2], {"val": {s1["inchikey"]}}, {"the retained text"})["drops"] == {
        "blocked_val": 1, "retention_caption": 1}


def test_m7_sources_fail_closed(m, tmp_path, monkeypatch):
    import requests

    def unexpected(*args, **kwargs):
        pytest.fail("Changed cached files must not be silently re-fetched")

    monkeypatch.setattr(requests, "get", unexpected)
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in m.SOURCES:
        info = m.metadata(name)
        assert info["revision"] in info["url"]
        assert len(info["sha256"]) == 64
        (raw / Path(info["path"]).name).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Cached source changed"):
        m.fetch(tmp_path)
