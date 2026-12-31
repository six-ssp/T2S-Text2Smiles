"""Offline checks for M8 training invariants. No datasets or HF downloads."""
from pathlib import Path
import json

import pytest
import torch


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import train_m8_grpo
    torch.set_num_threads(2)
    return train_m8_grpo


def test_matched_rotation_and_scheduler(m):
    a, b = [m.config(k) for k in ("tiered", "exact_only")]
    for c in (a, b):
        assert c.pop("weights") == m.WEIGHTS[c.pop("mode")]
    assert a == b
    pool = list(range(1, 82764*2, 2))
    order, info = m.plan(26015, pool, a)
    assert (order, info) == m.plan(26015, pool, b)
    assert len(order) == 48000 and len(set(order[:30606])) == 30606
    assert sum(i >= 26015 for i in order[:30606]) == 4591
    assert all((i-26015) % 2 for i in order if i >= 26015)
    assert not set(i for i in order[:30606] if i >= 26015).intersection(order[30606:])
    assert m.lr_factor(0, a) == pytest.approx(1/75)
    assert m.lr_factor(74, a) == 1 and m.lr_factor(1499, a) == .1


def test_advantage_and_masked_k3(m):
    c = m.config("tiered")
    x, active = m.advantages(torch.tensor([[.5, .5], [.01, .03], [0., 1.], [0., .0001]]), c)
    assert active.tolist() == [False, True, True, False]
    torch.testing.assert_close(x, torch.tensor([[0., 0.], [-.2, .2], [-1., 1.], [0., 0.]]))
    new = torch.tensor([[-1., -2., -2.], [-2., -3., -4.]], requires_grad=True)
    mask = torch.tensor([[True, False, False], [True, True, False]])
    ref = new.detach() + torch.tensor([[1., 25., 0.], [-1., -1., 0.]])
    old = new.detach() - torch.tensor([[.5, 0., 0.], [-.5, -.5, 0.]])
    loss, stats = m.objective(new, old, ref, mask, torch.ones_like(new), torch.tensor([1., -1.]), c)
    assert stats.tolist()[1:] == pytest.approx([-.2, .54308063, 1., 1.], abs=1e-6)
    assert loss.item() == pytest.approx(-.2+.04*.54308063, abs=1e-6)
    loss.backward()
    assert new.grad[~mask].eq(0).all() and new.grad[mask].abs().min() > 0


def test_retention_is_a_guard_not_an_objective(m):
    def row(step, exact, morgan, nll):
        return dict(step=step, val_exact_256=exact, val_morgan_256=morgan, retention={"val_nll_256": nll})
    history = [row(0, .3, .6, .3), {"step": 25}, row(150, .5, .9, .46),
               row(300, .31, .6, .41), row(450, .31, .61, .44)]
    assert m.choose(history, m.config("tiered"))["step"] == 450


def test_space_deduplicates_without_truncating(m, tmp_path, monkeypatch):
    h = m.tiny_clean(tmp_path)
    d, sizes = h.data, []
    encoder = d.model()
    encode = encoder.encode

    def checked(seq):
        sizes.append(len(seq))
        return encode(seq)

    monkeypatch.setattr(encoder, "encode", checked)
    text = torch.randn(1, d.cfg["alignment"]["align_dim"])
    x = m.space_cosines(d, encoder, [["CC", "CC", "C"*80, None], ["CC", "O", "CC", None]],
                        torch.cat([text, -text]))
    assert sizes == [2]
    assert x[0, 0] == x[0, 1] == -x[1, 0]
    assert x[0, 2:].eq(0).all() and x[1, 3] == 0
    assert not x.requires_grad and not any(p.requires_grad for p in d.proj.parameters())
    d.deny.add(d.train[0]["inchikey"])
    with pytest.raises(ValueError, match="leakage"):
        m.provenance(h, m.config("tiered", True))


def test_resume_replays_identical_rollouts_and_rejects_tampering(m, tmp_path, monkeypatch):
    h = m.tiny_clean(tmp_path)
    saved = tmp_path/"checkpoints"/"stage8_grpo_tiered"
    saved_step = tmp_path/"first.pt"
    original = m.train_step

    def backup(*args):
        if args[-2] == 2:
            m.shutil.copyfile(saved/"latest.pt", saved_step)
        return original(*args)

    with monkeypatch.context() as mp:
        mp.setattr(m, "train_step", backup)
        report = m.fit(h, "tiered")
    assert report["training_complete"]
    assert [r["step"] for r in report["history"]] == [0, 1, 2]
    assert report["history"][0]["reward_total"] is None
    state = m.read_pt(saved/"latest.pt")
    assert {"generator", "history", "leader", "source"} <= state["extra"].keys()
    assert state["global_step"] == 2 and state["scheduler"]["last_epoch"] == 2
    assert {"model", "ema", "optimizer", "scaler", "best_metric", "config", "epoch"} <= state.keys()
    assert not any(p.requires_grad or p.grad is not None for p in h.net.parameters())
    assert any(not torch.equal(w, state["model"][k]) for k, w in h.net.state_dict().items())
    again = m.fit(h, "tiered", resume=saved_step)
    for k in ("reward_total", "active_group_frac", "pg_loss", "kl"):
        assert report[k] == again[k]
    for k, v in m.read_pt(saved/"latest.pt")["ema"].items():
        assert torch.equal(state["ema"][k], v)
    assert m.load_grpo(h, "tiered") == again
    with pytest.raises(ValueError, match="Stale"):
        m.fit(h, "exact_only", resume=saved_step)
    path = tmp_path/"runs/stage8_grpo_tiered/metrics.json"
    path.write_text(json.dumps(dict(again, best_step=999)))
    with pytest.raises(ValueError, match="selection"):
        m.load_grpo(h, "tiered")
