"""M9-1 XL: native context, unbiased microbatch weighting, EMA recovery and moments."""
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_vae_m9

    torch.set_num_threads(1)
    torch.manual_seed(42)
    return train_vae_m9


def test_native_384_kl_and_invariance(stage):
    cfg = stage._config(None, False)
    c = cfg["chem_vae"]
    assert (c["d_model"], c["n_heads"], c["n_enc_layers"], c["n_dec_layers"]) == (640, 8, 8, 8)
    assert c["d_ff"] == 2560 and c["validate"] == [2, 4, 6, 8, 10]
    assert [stage.repeats(is_chebi, length, c) for is_chebi in (False, True)
            for length in (200, 201)] == [1, 2, 3, 6]
    # Only shrink the Transformer width/depth. The posterior and context are native.
    c.update(d_model=32, d_ff=64, n_enc_layers=1, n_dec_layers=1, dropout=0.)
    tok = stage.vae.tiny_data()[0]
    net = stage.PerceiverChemVAEXL(tok, cfg)
    x = torch.randint(4, tok.vocab_size, (2, 384))
    x[:, 0], x[:, -1] = tok.bos_id, tok.eos_id
    out = net(x, deterministic=True)
    assert net.max_len == net.pos_emb.num_embeddings == 384
    assert out["mu"].shape == out["logvar"].shape == (2, 64, 32)
    assert out["logits"].shape == (2, 383, tok.vocab_size)
    assert torch.equal(out["mu"], out["z"])
    with pytest.raises(ValueError, match="exceeds"):
        net.encode(torch.cat([x, x[:, -1:]], dim=1))
    loss = net.compute_loss(x, aug_input_ids=x.flip(0), kl_beta=1e-5, inv_weight=.05)
    assert loss["kl_raw"] > 0 and 0 < loss["inv_loss"] <= 2
    torch.testing.assert_close(loss["loss"], loss["recon_loss"] + 1e-5*loss["kl_loss"] + .05*loss["inv_loss"])
    loss["loss"].backward()
    for p in (net.to_mu.weight, net.to_logvar.weight, net.latent_queries):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_fast_causal_matches_padding_mask_on_all_valid_logits_and_gradients(stage):
    tok = stage.vae.tiny_data()[0]
    cfg = stage._config(None, True)
    net = stage.PerceiverChemVAEXL(tok, cfg)
    baseline = stage.encoder(tok, cfg, "cpu").train()
    baseline.load_state_dict(net.state_dict())
    ids = torch.tensor([[1, 4, 5, 2, 0, 0], [1, 5, 8, 6, 4, 2], [1, 4, 2, 0, 0, 0]])
    z = torch.randn(len(ids), net.num_latents, net.latent_dim, requires_grad=True)
    reference = baseline.decode_logits(z, ids)[ids.ne(0)]
    fast = net.decode_logits(z, ids)[ids.ne(0)]
    torch.testing.assert_close(fast, reference)
    grad = torch.autograd.grad(fast.sum(), z)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(reference.sum(), z)[0])


def test_token_budget_preserves_objective_with_sparse_pairs(stage):
    tok, train, _, _ = stage.vae.tiny_data()
    cfg = stage._config(None, True)
    samples, _ = stage.vae.encode_rows(tok, train, [], 32)
    batch = next(iter(stage.vae.loader(samples, 8, .4, 42, 1., False)))
    pick = torch.tensor([0, 1, 7])
    batch.update(aug_input_ids=batch["aug_input_ids"][pick], pair_indices=pick)
    net = stage.PerceiverChemVAEXL(tok, cfg)
    net.reparameterize = lambda mu, lv: mu  # compare the same posterior draw
    parts = list(stage.microbatches(batch, token_budget=24))
    assert len(parts) > 1 and any(not aug for _, _, _, aug in parts)
    total = sum(ce * net.compute_loss(**part, kl_beta=1e-5*kl/ce, inv_weight=.05*aug/ce)["loss"]
                for part, ce, kl, aug in parts)
    torch.testing.assert_close(total, net.compute_loss(**batch)["loss"])


def test_resume_before_best_promotion_and_population_stats(stage, tmp_path, monkeypatch):
    from stage2_data import encode

    folder = tmp_path / "checkpoints" / stage.RUN
    best = folder / "best.pt"
    replace = Path.replace

    def interrupt(path, dest):
        if dest == best:
            raise InterruptedError
        return replace(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(InterruptedError):
            stage.run(tmp_path, smoke=True)
    state = stage.read_pt(folder / "latest.pt")
    assert {"model", "ema", "optimizer", "scheduler", "scaler", "epoch", "global_step",
            "best_metric", "config"} <= state.keys()
    result = stage.run(tmp_path, smoke=True, auto_resume=True)
    assert result["training_complete"] and result["global_step"] == 2
    assert result["winner"]["score"] == [result["val_len384"][k] for k in ("exact_match", "morgan_fts")]
    assert result["best_sha256"] == stage._sha(best)
    assert stage.run(tmp_path, smoke=True, auto_resume=True) == result
    tok, train, val, _ = stage.vae.tiny_data()
    net = stage.encoder(tok, result["config"], "cpu", best)
    samples, _ = stage.vae.encode_rows(tok, train, val, 32)
    mu = encode(net, [ids for ids, _ in samples], "cpu", nullcontext).double()
    path = tmp_path / stage.CACHE / "latent_stats.pt"
    stats = stage.read_pt(path)
    assert stats["count"] == len(train) and stats["stage1_sha256"] == result["best_sha256"]
    torch.testing.assert_close(stats["z_mean"], mu.mean(0, keepdim=True).float())
    torch.testing.assert_close(stats["z_std"], mu.std(0, correction=0, keepdim=True).float())
    assert stats["active_dims"] == int((mu.var(0, correction=0) > .01).sum())
    # Unknown eligibility must not silently shorten the evaluation denominator.
    rows = val + [dict(smiles="C"*32, selfies="[C]"*32)]
    scores = stage.evaluate(net, tok, rows, "cpu", nullcontext, {r["smiles"] for r in train}, compute_fcd=False)
    assert scores["count"] == len(rows) and scores["overflow_as_failures"] == 1
    with path.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        stage.run(tmp_path, smoke=True, auto_resume=True)
