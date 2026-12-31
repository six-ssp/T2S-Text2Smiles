"""End-to-end identity and artifact invariants without archives, GPU, or network."""
import json
from pathlib import Path

import pytest


@pytest.fixture
def m9(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_m9_corpus
    return prepare_m9_corpus


def test_official_boundary_all_3000_and_connectivity(m9):
    panel = ["CCN"] * 2999 + ["CCO"]
    panel[72], panel[1119], panel[1717] = "O=Cl(=O)(=O)F", "*", "*"
    with pytest.raises(ValueError):
        m9.pcdes_block(panel[:-1])
    block = m9.pcdes_block(panel)
    assert len(block) == 3000 and block[72]["inchikey"] == "XHFXMNZYIKFCPN-UHFFFAOYSA-N"
    assert block[-1]["index"] == 14999
    assert m9.convert(("*", None, None, "zinc")) == "invalid"

    def row(smi, cid):
        return m9.convert((smi, "example", cid, "iupac"))

    held = dict(val=[row("F[C@H](Cl)Br", 17)], test_rdkit=[row("CCCl", 18)],
                retention_m7=[row("CO", 19)], retention_m9=[row("C=O", 20)])
    deny = m9.Deny(pcdes=block, **held)
    assert deny.export()["pcdes_undefined_indices"] == [13119, 13717]
    assert deny.hit(row("F[C@@H](Cl)Br", 902)) == "connectivity"
    assert deny.hit(row("CCC", 18)) == "cids"
    assert deny.hit(row("CCC", 21)) is None
    for r in [row("OCC", 22), row("CCN", 23), *[p[0] for p in held.values()]]:
        assert deny.hit(r) == "inchikeys"
        for unique in (True, False):
            with pytest.raises(ValueError, match="held identity"):
                m9.audit([r], deny, unique=unique)


def test_text_dedup_and_graph_budget(m9):
    r = m9.convert(("OCC", "ethanol", "44", "iupac"))
    assert r["source"] == "iupac" and r["text"] == "Systematic IUPAC name: ethanol"
    assert r["smiles"] == "CCO" and r["length"] == 5
    assert m9.convert(("C"*382, None, None, "pool"))["length"] == 384
    assert m9.convert(("C"*383, None, None, "pool")) == "overflow"
    d = m9.Deny(val=[m9.convert(("N", None, None, "pool"))])
    with pytest.raises(ValueError, match="Duplicate"):
        m9.audit([r, dict(r, text=" SYSTEMATIC   IUPAC NAME: ETHANOL ")], d)
    same = [r, dict(r, text="an alcohol compound", source="pubchem")]
    assert not any(m9.audit(same, d).values())
    with pytest.raises(ValueError, match="Duplicate"):
        m9.audit(same, d, unique=True)


def test_pubchem_oversized_symmetric_graph_prefilter(m9, monkeypatch):
    rows = [(170652618, "C", "name", "[C]"*904), (1, "CCO", "ethanol", "[C]"*382)]
    monkeypatch.setattr(m9, "parquet", lambda *args: iter(rows))
    a, b = map(m9.convert, m9.raw_rows("iupac", None))
    assert a == "archive_overflow" and b["length"] == 5


def test_compressed_export_deny_seal_train_only_vocab(m9, tmp_path):
    a = m9.convert(("CCO", "ethanol", 1, "iupac"))
    b = m9.convert(("CCCl", "chloroethane", 2, "iupac"))
    d = m9.Deny(val=[b])
    panels = {s: [b] for s in m9.SPLITS if s not in ("paired", "unlabeled")}
    saved = m9.export(tmp_path, panels, d, [a], [a], {}, production=False)
    assert saved["coverage"]["test_len384"]["unknown_tokens"] == 1
    assert saved["overlap"] == {s: dict(inchikeys=0, connectivity=0, cids=0)
                                for s in ("paired", "unlabeled")}
    assert list(m9.read_rows(tmp_path, "paired")) == [a]
    vocab = json.loads((tmp_path / m9.CORPUS / m9.VOCAB).read_bytes())
    assert vocab["special_token_ids"] == {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3}
    assert "[Cl]" not in vocab["token_to_id"]
    (tmp_path / m9.RUN / "deny_keys.json").write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        m9.verify(tmp_path)


def test_pinned_backbone_and_resumable_download(m9):
    import m9_backbone as model
    from t2s.utils.config import load_config
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/m9_1.yaml")
    assert cfg["alignment"]["text_model_revision"] == model.REV
    assert cfg["alignment"]["text_model_name"] == model.LARGE
    assert len(model.PINS["pytorch_model.bin"]) == 64
    model._smoke()
