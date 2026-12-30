"""No-download regression tests for the two matched verifier arms."""
from pathlib import Path

import pytest
import torch

from t2s.models.verifier import (ARMS, TinyTokenizer, build_verifier, collate_pairs, encode_prompt,
                                 group_loss, load_verifier)
from t2s.utils.config import enable_tf32, resolve_amp_dtype
from t2s.utils.symbolic import encode_smiles_ascii, encode_symbolic_tokens, s


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_verifier
    torch.set_num_threads(2)
    return train_verifier


def test_precision_is_opt_in_and_t4_guarded(monkeypatch):
    assert resolve_amp_dtype("bf16", "cpu") == (torch.float32, False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    assert resolve_amp_dtype("bf16", "cuda") == (torch.float16, True)
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        assert not enable_tf32("cuda")
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 0))
        assert resolve_amp_dtype("bf16", "cuda") == (torch.bfloat16, False)
        assert resolve_amp_dtype(device="cuda") == (torch.float16, True)
        assert enable_tf32("cuda")
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def test_segments_case_padding_and_overflow():
    tok = TinyTokenizer()
    assert len(encode_prompt(tok, "a"*250)) == 222
    a, b = ids = encode_smiles_ascii("Cc")
    assert a != b
    prompt = [6, 5]
    for arm in ARMS:
        batch = collate_pairs([(prompt, ids, [100])], tok, arm, "cpu")
        expected = [tok.cls_token_id, 6, 5, tok.sep_token_id, -1-a, -1-b, tok.sep_token_id]
        if arm == "neuro_symbolic":
            expected += [-101, tok.sep_token_id]
        length = len(expected)
        assert batch["ids"].size(1) % 8 == 0
        assert batch["ids"][0, :length].tolist() == expected
        assert batch["token_type_ids"][0, :length].tolist() == [0]*4 + [1]*(length-4)
        assert batch["attention_mask"].sum() == length
        collate_pairs([([5]*222, ids, [101]*284)], tok, arm, "cpu")
        with pytest.raises(ValueError, match="abstain"):
            collate_pairs([([5]*222, ids, [101]*285)], tok, arm, "cpu")


def test_list_and_margin_loss_exact():
    v = torch.tensor([[1, 2, 0, 0, 0, 1, 0, 1], [0]*8], dtype=torch.float16)
    labels = torch.tensor([0, 7])
    stats = group_loss(v, labels)
    assert stats["loss"].dtype == torch.float32
    assert stats["rank"].tolist() == [2, 1]
    assert stats["gap"].tolist() == [-1, 0]
    assert torch.allclose(stats["pair_loss"], torch.tensor([2.5/7, .5]))
    expected = torch.nn.functional.cross_entropy(v.float(), labels, reduction="none")
    assert torch.allclose(stats["loss"], expected+.2*stats["pair_loss"])
    with pytest.raises(ValueError):
        group_loss(v[:, 1:], labels)


def test_joint_attention_and_frozen_parameters(trainer):
    tok = TinyTokenizer()
    c = trainer.config("neuro_symbolic", True)
    trainer.vae.set_seed(c["seed"])
    model = build_verifier(c, tok).eval()
    assert not any(p.requires_grad for p in model.backbone.embeddings.parameters())
    assert not any(p.requires_grad for p in model.backbone.encoder.layer[0].parameters())
    assert all(p.requires_grad for p in model.backbone.encoder.layer[1].parameters())
    a, b = encode_smiles_ascii("Cc")
    assert not torch.equal(model.chemical.weight[a], model.chemical.weight[b])
    smiles = encode_smiles_ascii("CCC")
    pairs = [([4, 8], smiles, encode_symbolic_tokens(s(x))) for x in ("CCC", "CCO")]
    base = model(**collate_pairs(pairs, tok, "smiles_only", "cpu"))
    symbol = model(**collate_pairs(pairs, tok, "neuro_symbolic", "cpu"))
    assert torch.allclose(base[0], base[1])
    assert not torch.allclose(symbol[0], symbol[1])
    symbol.sum().backward()
    assert model.chemical.weight.grad.abs().sum() > 0
    assert model.head[-1].weight.grad.abs().sum() > 0
    assert model.backbone.embeddings.word_embeddings.weight.grad is None


def test_order_and_schedule_match(trainer, tmp_path):
    rows, _ = trainer.groups(tmp_path, True)
    c, alternate = [trainer.config(arm, True) for arm in ARMS]
    order = trainer.epoch_order(rows, 1, c)
    assert order == trainer.epoch_order(rows, 1, alternate)
    assert order != trainer.epoch_order(rows, 2, c)
    assert sorted(i for i, _ in order) == list(range(8))
    assert all(sorted(perm) == list(range(8)) for _, perm in order)
    real = trainer.config(ARMS[0], False)
    assert real["epochs"] == 3 and real["batch_size"] == 8 and real["grad_accum"] == 2
    assert real["freeze_layers"] == 4
    model = build_verifier(c, TinyTokenizer())
    opt, schedule = trainer.optimizer_for(model, real, 100, False)
    lrs = []
    for _ in range(100):
        lrs.append(schedule.get_last_lr())
        opt.step()
        schedule.step()
    assert lrs[4] == pytest.approx([2e-5, 2e-4])
    assert lrs[-1] == pytest.approx([2e-6, 2e-5])


def test_disconnect_and_identical_arms(trainer, monkeypatch, tmp_path):
    ref = tmp_path / "reference"
    arm, second = ARMS
    expected = trainer.train(ref, arm, smoke=True)
    symbolic = trainer.train(ref, second, smoke=True)
    assert expected["source"] == symbolic["source"]
    assert expected["history"][0]["order_sha256"] == symbolic["history"][0]["order_sha256"]
    assert expected["global_step"] == 2
    folder = Path("checkpoints") / trainer.RUN / arm
    orig = trainer.vae.save_checkpoint

    def interrupt(*args, **kwargs):
        orig(*args, **kwargs)
        raise ConnectionError

    with monkeypatch.context() as m:
        m.setattr(trainer, "INTERVAL", 1)
        m.setattr(trainer.vae, "save_checkpoint", interrupt)
        with pytest.raises(ConnectionError):
            trainer.train(tmp_path, arm, smoke=True)
    latest = tmp_path / folder / "latest.pt"
    assert torch.load(latest, weights_only=True)["extra"]["cursor"] == 1
    with pytest.raises(ValueError, match="resume"):
        trainer.train(tmp_path, second, resume=latest, smoke=True)
    result = trainer.train(tmp_path, arm, auto=True, smoke=True)
    assert result["training_complete"] and result["best_epoch"] == 1
    assert result["history"][0]["by_source"] == expected["history"][0]["by_source"]
    models = [load_verifier(path / folder / "best.pt", "cpu", arm=arm) for path in (ref, tmp_path)]
    assert all(torch.equal(a, b) for a, b in zip(*(m.parameters() for m in models), strict=True))
    assert trainer.train(tmp_path, arm, auto=True, smoke=True) == result
    with pytest.raises(ValueError, match="Mismatched"):
        load_verifier(tmp_path / folder / "best.pt", "cpu", arm=second)
