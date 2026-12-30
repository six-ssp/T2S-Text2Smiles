"""M7-2 matched-arms regression tests: synthetic molecules, no network or external splits."""
from pathlib import Path

import pytest
import torch

from t2s.models.verifier import (ARMS_V2, BIOMEDBERT, SCIBERT, TinyTokenizer, build_verifier,
                                 collate_pairs, token_hash)
from t2s.utils.symbolic import (MASK_ID, SCHEMA_HASH, STEREO_FIELDS, V2, V2_FIELDS, V2_SCHEMA_HASH,
                                V2_TOKEN_NAMES, encode_smiles_ascii, encode_symbolic_tokens, s, serialize)


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_verifier_v2
    torch.set_num_threads(2)
    return train_verifier_v2


def test_tag_free_schema_composition_stereo_and_masks():
    smi = r"C/C=C\C[C@H](O)c1ccc(Cl)cc1.[Na+]"
    old, obj = s(smi), s(smi, symbolic_schema="v2_comp_stereo")
    assert obj == {k: v for k, v in old.items() if k != "tags"}
    assert obj["sites"] and obj["bonds"] and obj["charge"] == 1 and obj["fragments"] == 2
    assert obj["aromR"] == 1 and obj["aromA"] == 6
    assert serialize(obj).startswith(V2 + " formula=")
    assert "tags" not in serialize(obj) and "tags" not in V2_TOKEN_NAMES
    assert V2_SCHEMA_HASH != SCHEMA_HASH and token_hash(V2) != token_hash()
    ids = encode_symbolic_tokens(obj)
    assert ids == encode_symbolic_tokens(old, symbolic_schema=V2)
    assert ids == encode_symbolic_tokens(old)[:-12]
    assert {V2_TOKEN_NAMES[i] for i in ids} >= set(V2_FIELDS) | {V2}
    for mask in (("formula", "elements", "chain"), STEREO_FIELDS):
        hidden = encode_symbolic_tokens(obj, mask)
        assert len(hidden) == len(ids) and MASK_ID in hidden
        assert all(v in (i, MASK_ID) for v, i in zip(hidden, ids, strict=True))
    with pytest.raises(ValueError, match="mask"):
        encode_symbolic_tokens(obj, ["tags"])
    with pytest.raises(ValueError, match="schema"):
        s(smi, symbolic_schema="v7")
    assert "tags" in s(smi)  # cache key includes the schema


def test_v2_arm_routing_and_freezing(trainer):
    a, b = ARMS_V2
    c = trainer.config(b)
    assert c["text_model_name"] == BIOMEDBERT and c["freeze_layers"] == 4
    assert c["epochs"] == 3 and c["batch_size"]*c["grad_accum"] == 16
    assert c["pair_weight"] == .2 and c["precision"] == "bf16" and c["dropout"] == .1
    c = trainer.config(b, smoke=True)
    tok = TinyTokenizer()
    with pytest.raises(ValueError, match="mismatch"):
        build_verifier(dict(c, text_model_name=SCIBERT), tok)
    torch.manual_seed(c["seed"])
    model = build_verifier(c, tok).eval()
    assert model.chemical.num_embeddings == len(V2_TOKEN_NAMES)
    assert not any(p.requires_grad for p in model.backbone.embeddings.parameters())
    assert not any(p.requires_grad for p in model.backbone.encoder.layer[0].parameters())
    assert all(p.requires_grad for p in model.backbone.encoder.layer[1].parameters())
    # Same text and SMILES, different descriptor. Only the symbol arm can see this difference.
    pairs = [([32], encode_smiles_ascii("CCC"), encode_symbolic_tokens(s(sm, V2)))
             for sm in ("CCC", "CCO")]
    control = model(**collate_pairs(pairs, tok, a, "cpu"))
    symbols = model(**collate_pairs(pairs, tok, b, "cpu"))
    torch.testing.assert_close(control[0], control[1])
    assert not torch.allclose(symbols[0], symbols[1])
    assert symbols.dtype == control.dtype == torch.float32


def test_v2_matched_training_reload_and_blind_scoring(trainer, tmp_path):
    from m7_verifier import MASKS, load_models, score, verify

    training = {arm: trainer.train(tmp_path, arm, smoke=True) for arm in ARMS_V2}
    trainer.check_matched(training)
    tok, models, reports = load_models(tmp_path, "cpu", smoke=True)
    assert reports == training
    assert all(r["global_step"] == 2 and r["best_epoch"] == 1 for r in reports.values())
    assert all(trainer.train(tmp_path, arm, smoke=True, auto=True) == reports[arm] for arm in ARMS_V2)
    bank = dict(groups=[["CCO", "CCC", "CCO"], ["", "", ""]],
                scorable=torch.tensor([[True, True, True], [False, False, False]]))
    signals, timing, prompts, chem = score(bank, ["alcohol", "none"], models, tok)
    for arm in ARMS_V2:
        v = signals[arm]
        assert v[0, 0] == v[0, 2] and v[0].sum().abs() < 1e-5 and not v[1].any()
        assert timing[arm]["abstained"] == 1 and timing[arm]["reused_draws"] == 1
        assert timing[arm]["causes"] == {"none_scorable": 1}
    arm = ARMS_V2[1]
    for mask in MASKS.values():
        v, _ = verify(bank, prompts, chem, models[arm], tok, arm, hidden=mask)
        assert v.isfinite().all() and v[0, 0] == v[0, 2]
    training[arm]["history"][0]["order_sha256"] = "changed"
    with pytest.raises(ValueError, match="order"):
        trainer.check_matched(training)
    path = tmp_path / "checkpoints" / trainer.RUN / arm / "best.pt"
    path.write_bytes(b"stale")
    with pytest.raises(ValueError, match="stale"):
        load_models(tmp_path, "cpu", smoke=True)
