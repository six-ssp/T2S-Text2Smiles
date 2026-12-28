from pathlib import Path

import pytest


def test_randomized_views(monkeypatch):
    pytest.importorskip("rdkit")
    pytest.importorskip("selfies")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_views as views

    row = dict(smiles="CCO", selfies="[C][C][O]")
    tok = views.MoleculeTokenizer().fit([row["selfies"]])
    assert views.enumerate_views(row, tok, 5, 42) == ["[O][C][C]"]
    assert not views.enumerate_views(row, tok, 4, 42)
