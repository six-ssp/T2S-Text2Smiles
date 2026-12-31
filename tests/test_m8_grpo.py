"""Offline tests of M8 chemistry and the actual hybrid decoder, including autograd."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from t2s.models import ChemicalLatentHybridDecoder, PerceiverChemVAE
from t2s.utils import rl_rewards as rl


GOLD = "C[C@@H](Cl)C(=O)O"
FLIP = "C[C@H](Cl)C(=O)O"
SWAP = "C[C@@H](Br)C(=O)O"


def test_chemical_order_and_matched_control():
    candidates = ["C1CC", "c1ccccc1", SWAP, FLIP, GOLD]
    tiered = [rl.score_reward(s, GOLD, .9) for s in candidates]
    totals = [r["reward_total"] for r in tiered]
    assert totals[0] == 0 and all(x < y for x, y in zip(totals, totals[1:]))
    assert tiered[2]["r_comp"] == pytest.approx(.60 * 10 / 12 + .15)
    assert tiered[3]["r_tanimoto"] == tiered[3]["r_comp"] == 1
    assert tiered[3]["r_stereo"] == .5
    assert tiered[4]["reward_total"] == pytest.approx(.98)
    for s, row in zip(candidates, tiered):
        control = rl.score_reward(s, GOLD, .9, "exact_only")
        assert control == dict(row, reward_total=float(s == GOLD))
        assert all(0 <= value <= 1 for value in row.values())


def test_selfies_canonicalization_invalid_zero_and_weights():
    for bad in ("", None, "C1CC", "C C", "C\x00"):
        assert not any(rl.score_reward(bad, GOLD, 1).values())
    assert not any(rl.score_reward("[not-a-token]", GOLD, 1, selfies=True).values())
    assert rl.score_reward("[C][C][O]", "OCC", 1.4, selfies=True)["reward_total"] == 1
    assert rl.score_reward("OCC", "CCO", -.4)["r_space"] == 0
    assert rl.score_reward("OCC", "CCO", .2)["r_space"] == .2
    assert rl.score_reward(FLIP, GOLD, .1, weights=rl.WEIGHTS["exact_only"])["reward_total"] == 0
    with pytest.raises(ValueError, match="weights"):
        rl.score_reward(GOLD, GOLD, 1, weights={"space": 1})
    with pytest.raises(ValueError, match="reference"):
        rl.score_reward(GOLD, "C1CC", 1)
    with pytest.raises(ValueError, match="cosine"):
        rl.score_reward(GOLD, GOLD, float("nan"))


def test_isotopes_explicit_h_charge_and_rings():
    assert rl.score_reward("[13CH3]CO", "CCO", .1)["r_comp"] == pytest.approx(.75)
    assert rl.score_reward("[NH4+]", "N", .1)["r_comp"] == pytest.approx(.6 * 4 / 5 + .075)
    assert rl.score_reward("C1CC1", "CC=C", .1)["r_comp"] == pytest.approx(.925)


def test_fast_stereo_multisets_and_cache(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Recursive CIP labelling must stay out of the RL loop")

    rl._chemical_scores.cache_clear()
    rl._signature.cache_clear()
    monkeypatch.setattr(rl.Chem, "AssignCIPLabels", forbidden)
    assert rl.score_reward(r"C/C=C\C", "C/C=C/C", .5)["r_stereo"] == .5
    assert rl.score_reward("CC=CC", "C/C=C/C", .5)["r_stereo"] == .5
    assert rl.score_reward("CC=CC", "CC(Cl)CO", .5)["r_stereo"] == 0  # double ? != tetra ?
    assert rl.score_reward("CC", "CCO", .5)["r_stereo"] == .5
    assert rl.score_reward("CC=CC", "CCO", .5)["r_stereo"] == 0
    assert rl.score_reward("C/C=C/C=C/C", "C/C=C/C", .5)["r_stereo"] == .25
    before = rl._signature.cache_info()
    assert rl.score_reward("C/C=C/C=C/C", "CCO", .5)["valid"]
    assert rl._signature.cache_info().hits == before.hits + 2


@pytest.fixture
def prompts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_align import TinyText

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(82)
        vae = PerceiverChemVAE(11, max_len=12, d_model=16, n_heads=2, n_enc_layers=1,
                               n_dec_layers=2, d_ff=32, dropout=.1, num_latents=3, latent_dim=4)
        model = ChemicalLatentHybridDecoder(vae, TinyText(16), 16, .1, 2.).eval()
        ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
        return model, ids, ids.ne(0), torch.randn(2, 3, 4)


@pytest.mark.parametrize("prior", [True, False])
def test_sequence_logprobs_matches_repeated_forward_and_gradients(prompts, prior):
    model, ids, mask, z = prompts
    naive = deepcopy(model)
    seen = []
    model.text.register_forward_pre_hook(lambda _, args: seen.append(len(args[0])))
    seq = torch.tensor([[[1, 4, 5, 2, 0], [1, 7, 2, 0, 0], [1, 5, 6, 7, 8]],
                        [[1, 2, 0, 0, 0], [1, 8, 2, 0, 0], [1, 5, 4, 3, 2]]])
    x = seq.flatten(0, 1)
    logp, keep, entropy = model.sequence_logprobs(ids, mask, z if prior else None, seq)
    assert seen == [2] and keep.dtype == torch.bool
    assert torch.equal(keep, x[:, 1:].ne(0)) and keep[3].sum() == 1
    assert logp.dtype == entropy.dtype == torch.float32
    logits = naive(ids.repeat_interleave(3, 0), mask.repeat_interleave(3, 0),
                   z.repeat_interleave(3, 0) if prior else None, x[:, :-1])
    raw = logits.float().log_softmax(-1)
    expected = raw.gather(-1, x[:, 1:, None]).squeeze(-1)
    expected_entropy = -(logits.float().softmax(-1) * raw).sum(-1)
    torch.testing.assert_close(logp, expected)
    torch.testing.assert_close(entropy, expected_entropy)
    ((logp + .01 * entropy) * keep).sum().backward()
    ((expected + .01 * expected_entropy) * keep).sum().backward()
    assert model.text.embedding.weight.grad.norm() > 0
    for a, b in zip(model.parameters(), naive.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=2e-5, rtol=2e-5)
    flat = model.sequence_logprobs(ids, mask, z if prior else None, x)
    torch.testing.assert_close(flat, (logp, keep, entropy))


def test_cached_top_one_matches_greedy_and_one_text_pass(prompts):
    model, ids, mask, z = prompts
    greedy = model.decode_greedy(ids, mask, z, 1, 2)
    seen = []
    model.text.register_forward_pre_hook(lambda _, args: seen.append(len(args[0])))
    sampled = model.sample_group(ids, mask, z, 1, 2, group_size=3, top_k=1)
    assert seen == [2]
    assert torch.equal(sampled, greedy[:, None, :].expand(-1, 3, -1))
    with pytest.raises(ValueError):
        model.sample_group(ids, mask, z, 1, 2, top_p=0)
    with pytest.raises(RuntimeError, match="eval"):
        model.train().sample_group(ids, mask, z, 1, 2)


def test_nucleus_and_top_k_seeded_eos_padding(prompts):
    model, ids, mask, _ = prompts
    with torch.no_grad():
        model.lm_head.weight.zero_()
        bias = model.lm_head.bias
        bias.fill_(-100.)
        bias[:2] = 100.  # PAD, BOS would dominate without suppression
        bias[2:5] = torch.tensor([.55, .35, .10]).log()

    def draw(top_p, top_k=0):
        return model.sample_group(ids, mask, None, 1, 2, group_size=32, temperature=1.,
                                  top_p=top_p, top_k=top_k, max_len=7,
                                  generator=torch.Generator().manual_seed(77))

    seq = draw(.8)
    assert torch.equal(seq, draw(.8))
    assert seq.shape[:2] == (2, 32) and 2 < seq.size(-1) <= 7
    assert seq[:, :, 0].eq(1).all()
    assert set(seq[:, :, 1:].unique().tolist()) == {0, 2, 3}
    assert torch.equal(seq[:, :, 1:].eq(0), seq[:, :, :-1].eq(2).cumsum(-1) > 0)
    assert draw(.5).size(-1) == 2 and draw(.6, top_k=2).size(-1) == 2
    assert draw(1., top_k=2).max() == 3
