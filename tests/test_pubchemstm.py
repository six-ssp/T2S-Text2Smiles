"""Offline PubChemSTM source, filtering and frozen latent checks."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import prepare_pubchemstm as pub


def test_pubchemstm_smoke():
    subprocess.run([sys.executable, str(Path(pub.__file__)), "--smoke-test"], check=True)


def test_pubchemstm_resumes_and_checks_pages(tmp_path, monkeypatch):
    import requests

    raw = b",CID,SMILES\n0,1,CCC\n"
    texts = ["A small molecule containing only three carbon atoms.",
             "A small molecule containing only three carbon atoms. Its chain is unbranched."]

    def page(i):
        rec = dict(LinkedRecords=dict(CID=[1]), Data=[
            dict(Value=dict(StringWithMarkup=[dict(String=texts[i-1])]))])
        return json.dumps(dict(Annotations=dict(Page=i, TotalPages=2, Annotation=[rec]))).encode()

    calls = []

    def get(self, url, **kwargs):
        calls.append(url)
        if len(calls) == 2:
            raise requests.Timeout()
        resp = requests.Response()
        resp.status_code = 200
        resp._content = raw if url == pub.STRUCTURES else page(int(url[-1]))
        return resp

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(pub, "CSV_SHA256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(pub.time, "sleep", lambda _: None)
    assert pub.fetch(tmp_path) == 2
    assert calls == [pub.STRUCTURES, pub.DESCRIPTIONS + "1", pub.DESCRIPTIONS + "1", pub.DESCRIPTIONS + "2"]
    assert pub.fetch(tmp_path) == 2 and len(calls) == 4
    pairs, counts, digest = pub.pairs(tmp_path, 2)
    assert digest == hashlib.sha256(page(1) + page(2)).hexdigest()
    assert pairs == [("1", "CCC", *pub.description(texts[1]))] and counts["paired_cids"] == 1
    with pytest.raises(ValueError):
        pub.page_info(page(2), 1, None)
    with pytest.raises(ValueError):
        pub.page_info(page(1), 1, 3)


def test_pubchemstm_stratified_quality():
    assert pub.description("The   text is too short.") is None
    assert pub.description("No description is available for this compound.") is None
    assert len(pub.description("These words form a long description. " * 100)[1].split()) <= 160
    rows = [dict(cid=i, length=length, quality=score)
            for i, (length, score) in enumerate([(10, 99), (40, 98), (41, 2), (80, 10)])]
    kept, _ = pub.select(rows, [40, 41], 2)
    assert [r["quality"] for r in kept] == [99, 10]
    kept, _ = pub.select(rows, [140], 2)
    assert [r["quality"] for r in kept] == [99, 98]
