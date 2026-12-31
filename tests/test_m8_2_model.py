"""Offline tests for the M8-2 live bridge and shared-prompt preference scorer."""

import torch
from torch import nn
from torch.nn import functional as F

from t2s.models import DualSpaceChemGenerator, PerceiverChemVAE


class TinyText(nn.Embedding):
    def forward(self, ids, attention_mask):
        seq = super().forward(ids)
        return seq.mean(1), seq


def _fixture():
    torch.set_num_threads(2)
    torch.manual_seed(672)
    vae = PerceiverChemVAE(21, d_model=16, max_len=256, n_heads=2, d_ff=32,
                           num_latents=4, latent_dim=6, n_enc_layers=1, n_dec_layers=2)
    vae.eval().requires_grad_(False)
    mean = torch.randn(1, 4, 6)
    std = torch.rand(1, 4, 6) + .5
    net = DualSpaceChemGenerator(vae, TinyText(19, 12), 12, mean, std).eval()
    ids = torch.tensor([[1, 2, 3, 0], [1, 4, 5, 6]])
    return vae, net, ids, ids.ne(0)


def test_extended_decoder_and_mode_isolation():
    vae, net, ids, mask = _fixture()
    assert len(net.bridge.blocks) == 2 and net.bridge.mol_queries.shape == (1, 4, 16)
    assert net.max_len == 384 and net.pos_emb.weight.shape == (384, 16)
    assert torch.equal(net.pos_emb.weight[:256], vae.pos_emb.weight)
    extra = net.pos_emb.weight[256:]
    assert len(extra.unique(dim=0)) == 128
    torch.testing.assert_close(extra.mean(), vae.pos_emb.weight[-16:].mean())
    torch.testing.assert_close(extra.std(unbiased=False), vae.pos_emb.weight[-16:].std(unbiased=False))
    for attr in ("lm_head", "token_emb"):
        old, new = getattr(vae, attr).weight, getattr(net, attr).weight
        assert torch.equal(old, new) and new.data_ptr() != old.data_ptr()
        assert not old.requires_grad and new.requires_grad

    mem, pad, z = net.memory(ids, mask, return_latents=True)
    mixed, _, z2 = net.memory(ids, mask, torch.tensor([1, 0]), return_latents=True)
    assert mem.shape == (2, 1+4+4, 16) and z.shape == (2, 4, 6)
    assert torch.equal(pad, F.pad(~mask, (5, 0)))
    assert torch.equal(mem[:, 1:], mixed[:, 1:]) and torch.equal(z, z2)
    assert torch.equal(mixed[:, 0], net.mode_emb.weight.flip(0))
    expected = net.from_latent(z*net.z_std + net.z_mean) + net.latent_pos_emb + net.chem_type_emb
    torch.testing.assert_close(mem[:, 1:5], expected)
    dropped, _ = net.memory(ids, mask, drop_bridge=True)
    assert torch.equal(dropped[:, 1:5], net.null_chem_mem.expand(2, -1, -1))
    assert torch.equal(dropped[:, 5:], mem[:, 5:])
    # Padding keys must not leak into the learned slots.
    edited = ids.masked_fill(~mask, 18)
    torch.testing.assert_close(net.memory(edited, mask)[0][:, :5], mem[:, :5])
    logits = net(ids, mask, ids)
    assert not torch.allclose(logits, net(ids, mask, ids, mode_id=1))
    assert not torch.allclose(logits, net(ids, mask, ids, drop_bridge=True))
    assert net(ids, mask, ids.new_ones((2, 384))).shape == (2, 384, 21)
    net.chem_drop_prob = 1.
    assert torch.equal(net.train().memory(ids, mask)[0][:, 1:5], dropped[:, 1:5])


def test_canonical_only_anchors_mixed_and_empty_eligibility():
    vae, net, ids, mask = _fixture()
    canon = ids.new_full((2, 257), 4)
    canon[:, 0] = 1
    canon[0, -2:] = torch.tensor([2, 0])  # exactly 256 tokens including BOS/EOS
    canon[1, -1] = 2                      # 257: still receives CE, never truncated
    seen = []
    hook = vae.encoder.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[:2]))
    target, valid = net.canonical_targets(vae, canon)
    empty_target, empty_mask = net.canonical_targets(vae, canon[1:])
    hook.remove()
    assert seen == [(1, 256)] and valid.tolist() == [True, False]
    assert not empty_mask.any() and not empty_target.any()
    assert not target.requires_grad and not target[1].any()
    mu = vae.encode(canon[:1, :256])[0]
    torch.testing.assert_close(target[:1], (mu - net.z_mean)/net.z_std)
    target[1] = torch.nan  # sentinel: invalid rows must not contaminate the reduction
    mode = torch.tensor([1, 0])
    aug = canon.clone()
    aug[0, 1] = 7
    losses = net.compute_loss(ids, mask, aug, target, valid, mode)
    pred = net.memory(ids, mask, return_latents=True)[2]
    cosine = F.cosine_similarity(pred[:1].mean(1), target[:1].mean(1)).mean()
    expected = F.smooth_l1_loss(pred[:1], target[:1], beta=.5) + .5*(1-cosine)
    torch.testing.assert_close(losses["bridge_cos"], cosine)
    torch.testing.assert_close(losses["loss_anchor"], expected)
    torch.testing.assert_close(losses["loss"], losses["loss_ce"] + .20*expected)
    losses["loss"].backward()
    assert all(p.grad is None for p in vae.parameters())
    for parameter in (net.bridge.mol_queries, net.text.weight, net.mode_emb.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    losses = net.compute_loss(ids[1:], mask[1:], aug[1:], empty_target, empty_mask)
    assert losses["loss_anchor"] == losses["bridge_cos"] == 0.
    assert losses["loss_ce"] == losses["loss"] > 0


def test_shared_prompt_gradients_match_independent_forward():
    _, net, ids, mask = _fixture()
    seq = torch.tensor([[[1, 8, 2, 0, 0], [1, 4, 5, 6, 2]],
                        [[1, 7, 3, 2, 0], [1, 6, 2, 0, 0]]])
    modes = torch.tensor([0, 1])
    calls = []
    hooks = [layer.register_forward_hook(lambda module, inp, out: calls.append(len(inp[0])))
             for layer in (net.text, net.bridge)]
    lp, keep, pred = net.sequence_logprobs(ids, mask, seq, modes)
    for hook in hooks:
        hook.remove()
    assert calls == [2, 2] and pred.shape == (2, 4, 6)
    assert keep.sum(1).tolist() == [2, 4, 3, 2]
    params = (net.text.weight, net.bridge.mol_queries, net.lm_head.weight)
    shared_grad = torch.autograd.grad(((lp*keep).sum(1)/keep.sum(1)).mean(), params)
    flat = seq.flatten(0, 1)
    logits = net(ids.repeat_interleave(2, 0), mask.repeat_interleave(2, 0),
                 flat[:, :-1], modes.repeat_interleave(2))
    ind = logits.log_softmax(-1).gather(-1, flat[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(lp, ind)
    ref_grad = torch.autograd.grad(((ind*keep).sum(1)/keep.sum(1)).mean(), params)
    for actual, ref in zip(shared_grad, ref_grad):
        torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-6)


def test_cached_search_matches_teacher_forcing():
    _, net, ids, mask = _fixture()
    seq, scores, trace = net.decode_beam(ids, mask, 1, 2, beam_size=3, mode_id=1,
                                          max_len=11, return_trace=True)
    lp, keep, _ = net.sequence_logprobs(ids, mask, seq, mode_id=1)
    summed = (lp*keep).sum(1).view_as(scores)
    lengths = keep.sum(1).view_as(scores)
    torch.testing.assert_close(trace["raw_logp"], summed)
    torch.testing.assert_close(trace["lengths"], lengths)
    torch.testing.assert_close(scores, summed / lengths.float().pow(.6))
    greedy = net.decode_greedy(ids, mask, 1, 2, max_len=8, drop_bridge=True)
    beam1 = net.decode_beam(ids, mask, 1, 2, beam_size=1, max_len=8, drop_bridge=True)
    assert torch.equal(greedy, beam1[0][:, 0])
