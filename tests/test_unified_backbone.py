from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from unified_smoke import tiny, train_tiny
from t2s.models.unified_backbone import UnifiedModel, ROLES, count


def test_generation_and_zeros():
    text, tok, projection, cfg = tiny()
    ids = torch.arange(20).reshape(2, 10)
    mask = ids.ne(0).long()
    before = text(ids, mask)
    model = UnifiedModel(text, tok, projection, cfg)
    for role in (None, *ROLES):
        assert all(torch.equal(a, b) for a, b in zip(before, model.encode_text(ids, mask, role)))
    with pytest.raises(KeyError):
        model.encode_text(ids, mask, "unknown")
    assert torch.equal(before[1], model.encode_text(ids, mask)[1])


@pytest.mark.parametrize("role", ROLES)
def test_isolation(role):
    model = UnifiedModel(*tiny()).train()
    assert not model.anchor.training and not any(p.requires_grad for p in model.anchor.parameters())
    before = deepcopy(model.state_dict())
    ids = torch.arange(20).reshape(2, 10)
    mask = torch.ones_like(ids)
    opt = torch.optim.SGD(model.parameters(), .001)
    model.encode_text(ids, mask, role)[1][:, :, 0].sum().backward()
    opt.step()
    changed = {k for k,v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and all(k.startswith("roles."+role+".lora.") for k in changed)


def test_gate_and_counts():
    model = UnifiedModel(*tiny())
    a = model.accounting()
    assert a["triple"] == 3*count(model.anchor)
    assert a["gated"] + count(model.roles["verifier_smiles"]) == count(model)
    assert a["grid"] + count(model.gate) == a["gated"]
    pooled = torch.randn(3, 64)
    abstain = torch.tensor([True, False, False])
    w = model.gate(pooled, abstain)
    assert torch.equal(w, model.gate(pooled, abstain))
    assert w[0,3] == 0 and (w[1:] > 0).all() and (w[:,1] == 1).all()
    with pytest.raises(TypeError):
        model.gate(pooled, reference=pooled)


def test_training():
    model = train_tiny()
    for role in ROLES:
        assert any(l.b.weight.abs().sum() > 0 for l in model.roles[role]["lora"].values())


def test_split_and_duplicate_exclusion():
    from unified_ranking import partition
    rows = [dict(inchikey=k) for k in "abacdef"]
    idx, audit = partition(rows, {"d"}, n=3, panel=2)
    assert idx == [3,5,6] and audit["test_intersection"] == audit["val_intersection"] == 0
    with pytest.raises(ValueError):
        partition(rows, {"a"}, n=3, panel=2)
    with pytest.raises(ValueError):
        partition(rows, {"d"}, n=4, panel=2)


def test_sealed_cpu_pipeline(tmp_path):
    from unified_smoke import smoke
    from unified_eval import check, sealed
    key, source, report = smoke(tmp_path)
    assert len(report["paired"]) == 6
    assert sealed(tmp_path/"metrics.json")[0]["weights_sha256"] == key
    for bad, want in ((source,"0"*64), (dict(source,branch="other"),key)):
        with pytest.raises(ValueError):
            check(tmp_path,tmp_path,bad,want)
    (tmp_path/"gate.pt").write_bytes(b"wrong gate")
    with pytest.raises(ValueError):
        check(tmp_path,tmp_path,source,key)


def test_nullable_reference_preserves_prompt_and_smiles():
    from unified_heldout import reference_rows
    from t2s.data.tokenizer import MoleculeTokenizer
    tok = MoleculeTokenizer().fit(["[C]"])
    rows = [dict(description="a", smiles="C", selfies="[C]"),
            dict(description="b", smiles="N", selfies=None),
            dict(description="c", smiles="C"*400, selfies="[C]"*400)]
    rows, panels = reference_rows(rows, tok)
    assert panels == dict(test_len256=[0], test_rdkit=[0,1,2])
    assert rows[1]["text"] == "b" and rows[1]["smiles"] == "N"
    assert not rows[1]["eligible"] and not rows[2]["eligible"]
    assert rows[1]["ids"] == rows[2]["ids"] == []
