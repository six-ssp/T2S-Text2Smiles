"""Partition semantics and the held-out identity gate, without any real corpus."""
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m6_splits
    return m6_splits


def pairs(prefix, n):
    return [dict(inchikey=prefix + str(i), description=f"{prefix} Compound {i}") for i in range(n)]


def test_sealed_quotas_order_and_disjointness(m):
    c, p = pairs("C", 10), pairs("P", 12)
    params = dict(retention=3, fold_chebi=4, fold_pubchem=2)
    a = m.partition(c, p, {"external"}, **params)
    assert a == m.partition(c, p, {"external"}, **params)
    assert not any(a["overlap"].values())
    for n, names in [(10, ("train_no_D", "fold_chebi")),
                     (12, ("pubchem_train_no_D", "fold_pubchem", "retention"))]:
        assert sorted(i for name in names for i in a[name]) == list(range(n))
    def ranks(tag, rows):
        return sorted(range(len(rows)), key=lambda i: hashlib.sha256(
            (tag + ":" + rows[i]["inchikey"]).encode()).digest())
    assert a["retention"] == ranks("m6_ret:42", p)[:3]
    assert a["fold_chebi"] == ranks("m6_fold_d:42:chebi", c)[:4]
    assert a["fold_pubchem"] == [i for i in ranks("m6_fold_d:42:pubchem", p)
                                  if i not in a["retention"]][:2]


def test_conflicting_keys_captions_and_overlength_positives(m):
    c, p = pairs("C", 4), pairs("P", 5)
    c[0]["description"] = " Ｐ   COMpound\t０"
    c[1]["inchikey"] = c[2]["inchikey"]
    excluded = [dict(inchikey="long", description=p[1]["description"])]
    a = m.partition(c, p, set(), retention=2, fold_chebi=1, fold_pubchem=1, excluded=excluded)
    assert a["train_no_D"] == [0, 1, 2]
    assert a["pubchem_train_no_D"] == [0, 1]
    for key in ("long", "C0", "P2"):
        with pytest.raises(ValueError, match="leakage"):
            m.partition(c, p, {key}, excluded=excluded)
    with pytest.raises(ValueError, match="Not enough"):
        m.partition(c, p, set(), retention=1, fold_chebi=2, fold_pubchem=1)


def test_gate_z_and_split_seal(m, tmp_path):
    z = torch.zeros(2, 4, 16).half()
    m.verify_z(z, 2, (4, 16))
    with pytest.raises(ValueError):
        m.verify_z(z.float(), 2, (4, 16))
    z[0, 0, 0] = torch.inf
    with pytest.raises(ValueError):
        m.verify_z(z, 2, (4, 16))
    path = tmp_path / "data/m6/splits.json"
    m.vae.write_json(path, {})
    path.with_suffix(".sha256").write_text("stale")
    with pytest.raises(ValueError, match="seal"):
        m.load_splits(tmp_path)


def test_m6_splits_cli():
    subprocess.run([sys.executable, "scripts/m6_splits.py", "--smoke-test"], check=True)
