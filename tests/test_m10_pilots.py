"""No artifacts, network, CUDA or held-out panels required."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from t2s.models import PerceiverChemVAE, DualSpaceChemGenerator
from t2s.models.dual_space_generator import EOSCalibration
from t2s.models.latent_flow_plan import SharedPlan, graph_log_mass


class Text(torch.nn.Embedding):
    def forward(self, ids, mask):
        x = super().forward(ids)
        return x.mean(1), x


@pytest.fixture
def tiny():
    torch.set_num_threads(2)
    torch.manual_seed(12)
    vae = PerceiverChemVAE(21, d_model=16, max_len=16, n_heads=2, d_ff=32,
                           num_latents=4, latent_dim=6, n_enc_layers=1, n_dec_layers=3)
    net = DualSpaceChemGenerator(vae, Text(20, 12), 12, 0., 1.).eval()
    return net, torch.tensor([[1, 5, 2, 0], [1, 6, 9, 2]])


def test_consumes_eos_and_never_calls_bridge(tiny):
    net, seq = tiny
    args = seq, seq.ne(0)
    mem, pad = net.memory(*args, drop_bridge=True)
    baseline = net.decode_beam(*args, 1, 2, 3, max_len=9, drop_bridge=True)
    original = set(net.state_dict())
    with patch.object(net.bridge, "forward", side_effect=AssertionError):
        actual = net.memory(*args, skip_bridge=True)
        assert all(torch.equal(a, b) for a, b in zip(actual, (mem, pad)))
        replay = net.decode_beam(*args, 1, 2, 3, max_len=9, skip_bridge=True)
        assert all(torch.equal(a, b) for a, b in zip(replay, baseline))
        with pytest.raises(ValueError):
            net.memory(*args, skip_bridge=True, return_latents=True)
    h = net.eos_hidden(mem, pad, seq, 2)
    logits = net._prefix_logits(mem, pad, seq)
    torch.testing.assert_close(net.lm_head(h), logits[[0, 1], [2, 3]])
    assert not torch.allclose(net.lm_head(h), logits[[0, 1], [1, 2]])
    for bad in ([1, 5, 0, 0], [1, 2, 2, 0], [1, 2, 4, 0], [1, 0, 4, 2]):
        with pytest.raises(ValueError):
            net.eos_hidden(mem[:1], pad[:1], torch.tensor([bad]), 2)
    head = EOSCalibration(16)
    b = torch.tensor([1., 3.])
    assert torch.equal(b, b + head(h)) and set(net.state_dict()) == original
    assert logits.size(-1) == 21
    long = torch.ones(1, 384, dtype=torch.long)
    long[0, -1] = 2
    assert net.eos_hidden(mem[:1], pad[:1], long, 2).shape == (1, 16)


def test_shared_no_suffix_gradient_and_full_width(tiny):
    net, seq = tiny
    plan = SharedPlan(net)
    # Probe connectivity rather than the exactly zero initial velocity.
    torch.nn.init.normal_(plan.out.weight, std=.02)
    context = net.memory(seq, seq.ne(0), skip_bridge=True)
    z = torch.randn(2, 4, 6, requires_grad=True)
    calls = []
    handle = net.decoder.register_forward_pre_hook(lambda _, a: calls.append(a[0].size(1)))
    v = plan.velocity(net, context, z, torch.tensor([0., .5]))
    # No causal path from molecule tokens to any latent, but last slot influences first.
    emb, dz = torch.autograd.grad(v[:, 0].sum(), (net.token_emb.weight, z), allow_unused=True)
    assert emb is None and dz[:, -1].abs().sum() > 0
    mem, pad = plan.memory(net, context, z)
    res = net._prefix_logits(mem, pad, seq)
    changed = seq.clone()
    changed[:, 2:] = 4
    torch.testing.assert_close(res[:, :2], net._prefix_logits(mem, pad, changed)[:, :2])
    assert net._prefix_logits(mem, pad, seq.new_ones(2, 384)).shape[1] == 384
    handle.remove()
    assert calls == [4, 4, 4, 384]
    assert mem.shape == context[0].shape and torch.equal(mem[:, -4:], context[0][:, -4:])


def test_marginalization_cross_scores_all_strings_once():
    lp = torch.tensor([[.01, .29], [.40, .04], [.12, .38]]).log()
    mass = graph_log_mass(["a", "a", "b"], lp)
    assert mass["a"].exp().item() == pytest.approx(.37)
    assert mass["b"].exp().item() == pytest.approx(.25)
    with pytest.raises(ValueError):
        graph_log_mass(["a"], lp)


@pytest.fixture
def pilots(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import m10_pilots
    return m10_pilots


def test_guard_rejects_protected_graph_connectivity_cid_and_collision(pilots):
    guard = pilots.Firewall({"ABC-X"}, {"DEF"}, {123})
    for key, cid in [("", 1), ("ABC-X", 2), ("DEF-Y", None), ("ZZZ", "123")]:
        assert not guard.allowed(key, cid)
    assert guard.allowed("AA-B", None)
    assert not guard.distinct(["AA-B", "AA-B"])
    assert not guard.distinct(["AA-B", "ABC-X"])


def test_gates_and_gradients(pilots):
    assert not pilots.gate1(110, 98, 10, 1)
    assert not pilots.gate1(110, 90, 98, 1)
    assert not pilots.gate1(110, 90, 90, 0)
    assert pilots.gate1(110, 97, 97, .0001)
    b = torch.tensor([2., 3., 1.], requires_grad=True)
    d = torch.zeros_like(b, requires_grad=True)
    val = pilots.list_loss(b, d, torch.tensor([True, False, True]))
    assert val.item() == pytest.approx(-b.softmax(0)[[0, 2]].sum().log().item())
    val.backward()
    assert b.grad is None and d.grad[1] > 0
    assert pilots.list_loss(b, d, torch.zeros(3, dtype=torch.bool)).item() == 0


def test_smoke(pilots):
    pilots.smoke()


def test_gate2_path_identity_and_matching(tiny, pilots):
    from m10_b import cross_score, first_loss, mixture_nll, unique_paths
    from m10_common import seq_lp
    net, ids = tiny
    f, m = SharedPlan(net), SharedPlan(net, point=True)
    assert sum(p.numel() for p in f.parameters()) == sum(p.numel() for p in m.parameters())
    ctx = net.memory(ids, ids.ne(0), skip_bridge=True)
    assert m.predict_point(net, ctx).shape == (2, 4, 6)
    a = f.memory(net, ctx, torch.randn(2, 4, 6))
    b = f.memory(net, ctx, torch.randn(2, 4, 6))
    seqs = [[1, 5, 2], [1, 5, 2, 0], [1, 4], [1, 7, 2]]
    paths = unique_paths(seqs, ["X", "X", "bad", "Y"], 2)
    assert list(paths.values()) == ["X", "Y"]
    assert cross_score(net, [a, b], [paths, {}])[1] == ""
    lp = seq_lp(net, a, ids)
    logits = net._prefix_logits(*a, ids[:, :-1]).log_softmax(2)
    torch.testing.assert_close(lp[0], logits[0, 0, 5]+logits[0, 1, 2])
    assert mixture_nll(torch.tensor([[.1, .5]]).log(), 1).item() == pytest.approx(-torch.tensor(.3).log().item())
    _, _, tr = net._beam_from_memory(ids, *ctx, 1, 2, 2, .6, 5, True, trace_tokens=True)
    edge = [tr[k][0].numpy() for k in ("parents", "emissions")]
    assert first_loss(edge, [1, 999]) == 1


def test_exact_length_shuffle_and_disjoint_ha(pilots):
    from types import SimpleNamespace
    from m10_b import panels
    val = [dict(ids=[0]*(i % 70+3), smiles="C"*32, inchikey=str(i), selfies="x") for i in range(512)]
    ix, heavy, perm = panels(SimpleNamespace(val=val, ids=bool))
    assert len(ix) == len(set(perm)) == 256 and len(heavy) == 64 and not set(ix) & set(heavy)
    assert all(i != j and len(val[ix[i]]["ids"]) == len(val[ix[j]]["ids"]) for i, j in enumerate(perm))


def test_forbidden_input_guard(pilots):
    for name in ("test_rdkit", "test_len256", "chebi_predictions", "pcdes_predictions", "/pcdes/",
                 "data/chebi20/test.jsonl", "runs/chebi_raw16.progress_0.pt"):
        with pytest.raises(PermissionError):
            pilots.guard_open("open", (name,))


def test_replay_precision_is_opt_in_a_only_and_exception_safe(pilots, monkeypatch):
    matmul = SimpleNamespace(allow_tf32=False)
    cudnn = SimpleNamespace(allow_tf32=False)
    backends = SimpleNamespace(cuda=SimpleNamespace(matmul=matmul), cudnn=cudnn)
    monkeypatch.setattr(pilots, "torch", SimpleNamespace(
        backends=backends, float16=torch.float16, cuda=SimpleNamespace(get_device_name=lambda: "A800"),
        amp=SimpleNamespace(autocast=lambda dev, dtype: (dev, dtype))))
    run = SimpleNamespace(pilot="a", dtype=torch.float16, data=SimpleNamespace(amp=lambda: "normal"))
    with pilots._replay_precision(run, False):
        assert run.data.amp() == "normal" and not matmul.allow_tf32
    monkeypatch.setattr(pilots, "resolve_amp_dtype", lambda *args: ("historical", False))
    with pytest.raises(RuntimeError):
        with pilots._replay_precision(run, True):
            assert run.data.amp() == ("cuda", "historical") and matmul.allow_tf32 and cudnn.allow_tf32
            assert run.dtype == torch.float16
            raise RuntimeError
    assert not matmul.allow_tf32 and not cudnn.allow_tf32 and run.data.amp() == "normal"
    run.pilot = "b"
    with pytest.raises(ValueError):
        with pilots._replay_precision(run, True):
            pytest.fail("B must not enter historical replay")


def test_fixed_bank_does_not_restore_a_nonexistent_shuffle(pilots, monkeypatch):
    from contextlib import nullcontext
    groups = [["CC", "CO"], ["C", "C"]]
    run = SimpleNamespace(align=SimpleNamespace(tokenize=lambda rows: [[1, 2], [1]]),
                          bank=dict(groups=groups, logp=torch.tensor([[-1., -2.], [-2., -3.]])),
                          pool=SimpleNamespace(map=lambda f, items, n: items), ids=bool,
                          context=lambda rows: None, amp=nullcontext)
    monkeypatch.setattr(pilots, "start_cost", lambda: 0)
    monkeypatch.setattr(pilots, "clock", lambda: 0)
    monkeypatch.setattr(pilots, "cost", lambda *args: {})
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(pilots, "reread", lambda run, head, ctx, lists, enc: [min(g) for g in lists])
    pred, bank, zero, shuffle, log = pilots.rescore(run, [{}, {}], None)
    assert bank == groups and pred == zero == ["CC", "C"] and shuffle is None and log["total"] == 3


def test_map_sums_raw_slot_mass_but_eos_uses_best_graph_score(pilots):
    row = ["CC", "CO", "CO"]
    assert pilots.free(row, [-1, -1.1, -1.2])[0] == "CO"
    assert pilots.bases(row, [-1, -1.1, -1.2]) == {"CC": -1, "CO": -1.1}
