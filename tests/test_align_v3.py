"""M6 alignment objective, RNG/cursor resume and versioned feature cache; no downloads."""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import sys

import pytest
import torch


@pytest.fixture
def align(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_align_v3
    return train_align_v3


def test_broad_sampler_and_schedule(align):
    tokens = [[1]] * (118720 + 23967)
    batches = align.epoch_batches(tokens, 23967, 128, 42)
    assert len(batches) == 1301  # 256 retained rows removed from the M6-0 budget.
    assert all(len(set(b)) == 128 for b in batches)
    counts = Counter(i for batch in batches for i in batch)
    assert all(n <= 1 + (i < 23967) for i, n in counts.items())
    assert batches == align.epoch_batches(tokens, 23967, 128, 42)
    assert len(align.epoch_batches(tokens[:23967], 0, 128, 42)) == 187
    c = align.configuration()["alignment"]
    assert c["phases"]["broad"]["validate"] == [1, 3, 5, 6]
    assert c["phases"]["hard"]["validate"] == [1, 5, 10, 15, 18, 20, 22]
    assert c["epochs"] == 28 and c["batch_size"] == 128 and c["grad_accum"] == 1
    n = 3274
    a = {"count": n, "t2m_r@1": 1123/n, "m2t_r@1": 1200/n, "t2m_r@5": 2100/n, "m2t_r@5": 2100/n}
    b = dict(a, **{"t2m_r@1": 1122/n, "m2t_r@1": 1201/n})
    assert align.selection(a) == align.selection(b)
    b["t2m_r@5"] = 2101/n
    assert align.selection(a) < align.selection(b)


def test_masks_repeated_keys_conflicting_captions_stereo_and_rotation(align):
    rows = [dict(inchikey=k, description=t) for k, t in (
        ("A-1", "No hint"), ("A-1", "(2S)-compound"), ("A-2", "stereo mate"),
        ("B-1", "ＮＯ  HINT"), ("C-1", "other"), ("D-1", "other two"))]
    z = torch.arange(6.).view(-1, 1, 1).half()
    variants = [[dict(family="stereo", z_idx=0), dict(family="chain", z_idx=1)]] * 2 + [[]] * 4
    negatives = dict(variants=variants, connectivity=["A", "A", "A", "B", "C", "D"],
                     nearest=torch.tensor([[2, 4], [2, 4], [3, 4], [0, 4], [3, 5], [0, 3]]),
                     z_norm=z[:2] + 100)
    targets = align.Targets(rows, negatives, z)
    masks, hard, _ = targets.batch([0, 1, 2, 3], 2)
    assert masks["positive"][0].tolist() == [True, True, False, False]
    assert not masks["allowed"][0, 3] and not masks["allowed"][3, 1]
    assert not masks["allowed"][0, 2] and masks["allowed"][1, 2]
    assert not masks["rank"][0].any() and masks["rank"][1].all()
    assert not masks["extend"][1, 0] and masks["extend"][1, 1]
    assert hard[0, 1] == 100 and hard[2, 1] == 4  # Fallback to next real.
    masks, hard, _ = targets.batch([0, 1, 2, 3], 3)
    assert hard[0, 1] == 101 and masks["extend"][0, 1]
    for cue in ("(3Z,4E)", "(S)-enantiomer", "trans-1", "L-glutamate", "α-D", "beta"):
        assert align.STEREO.search(cue)
    for ambiguous in ("stereo", "alphabet", "transfer", "polycis"):
        assert not align.STEREO.search(ambiguous)


def test_multigold_ce_locality_and_empty_margin(align):
    text = torch.eye(3, requires_grad=True)
    mol = torch.eye(3)
    positive = torch.tensor([[1,1,0], [1,1,0], [0,0,1]]).bool()
    allowed = torch.ones_like(positive)
    allowed[1, 2] = False
    broad = align.objective(text, mol, torch.tensor(0.), positive, allowed)
    logits = text @ mol.T
    losses = []
    for dim in (0, 1):
        num = (logits.exp() * positive).sum(dim)
        den = (logits.exp() * allowed).sum(dim)
        losses.append(-(num/den).log().mean())
    torch.testing.assert_close(broad["loss"], sum(losses)/2)
    local = torch.ones((3, 2, 3), requires_grad=True)
    rank = torch.zeros((3, 2), dtype=torch.bool)
    hard = align.objective(text, mol, torch.tensor(0.), positive, allowed, local, rank, rank)
    assert hard["loss_rank"] == 0
    torch.testing.assert_close(hard["loss_hard"], losses[1])
    rank[1, 0] = True
    hard = align.objective(text, mol, torch.tensor(0.), positive, allowed, local, rank, rank)
    torch.testing.assert_close(hard["loss_rank"], torch.tensor(.1))
    hard["loss"].backward()
    assert local.grad[1, 0].abs().sum() > 0 and local.grad[~rank].abs().sum() == 0
    assert torch.isfinite(text.grad).all()


def test_one_autocast_per_feature_batch(align, tmp_path, monkeypatch):
    from cache_latents_v3 import features
    from stage2_data import ChemicalData

    data = ChemicalData(tmp_path, align.configuration(True), True)
    model = align.Alignment(data)
    tokens = model.tokenize(data.train)
    z = torch.randn(len(tokens), 4, 16).half()
    events = []

    @contextmanager
    def amp():
        events.append("enter")
        yield
        events.append("exit")

    monkeypatch.setattr(data, "amp", amp)
    stream = features(model, data, tokens, z, sequence=True)
    first = next(stream)
    assert events == ["enter", "exit"]
    second = next(stream)
    assert events == ["enter", "exit"] * 2
    online = list(features(model, data, tokens, z))
    for i, batch in enumerate((first, second)):
        assert batch["text_seq"].shape == (4, 16, 64)
        for k in ("e_text", "e_mol"):
            assert batch[k].dtype == torch.half and torch.equal(batch[k], online[i][k])


def test_selected_hard_only_resume_and_cache_contract(align, tmp_path):
    from cache_latents_v3 import export, CACHE, PAIRED, POOLED, checked_split
    from m6_splits import M6Data

    cfg = align.configuration(True)
    data = M6Data(tmp_path, cfg, True)
    assert align.run(data, stop_after_broad=True) == 1
    save = tmp_path / "checkpoints" / align.RUN
    assert not (save / "best.pt").exists()
    assert align.run(data, auto_resume=True) == 2
    state = align.read_pt(save / "latest.pt")
    assert state["extra"]["leaders"]["hard"]["epoch"] == 2
    assert state["extra"]["history"][-1]["loss_hard"] > 0
    assert state["scheduler"]["last_epoch"] == 1
    assert align.run(data, resume=save / "latest.pt") == 2
    meta = export(tmp_path, True)
    folder = tmp_path / CACHE
    assert meta == json.loads((folder / "manifest.json").read_text())
    assert set(meta["shards"]) == set(PAIRED)
    assert set(meta["splits"]) == set(PAIRED + POOLED)
    assert meta["splits"]["val_len256"]["online_bit_exact_rows"] == len(data.val)
    for name, info in meta["splits"].items():
        chunk = checked_split(folder, name, data.rows[name], cfg, info["sha256"])
        if name in POOLED:
            assert set(chunk) == {"e_text", "cids"}
        else:
            shards = meta["shards"][name]
            assert all(align.vae.digest(folder / p) == meta["shard_sha256"][p] for p in shards)
            for key in ("e_text", "z_norm"):
                assert torch.equal(chunk[key], torch.cat([align.read_pt(folder / p)[key] for p in shards]))
    with pytest.raises(ValueError, match="Reserved"):
        checked_split(folder, "test_len256", [], cfg, "none")
    (save / "best.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed phase"):
        align.run(data, auto_resume=True)


def test_interrupted_update_cursor_is_bit_reproducible(align, tmp_path):
    import m6_negatives
    from m6_splits import M6Data

    data = M6Data(tmp_path, align.configuration(True), True)
    cache = data.prepare()
    negatives, _ = m6_negatives.prepare(data, data.train, cache["stats"])
    rows = data.train + data.rows["pubchem_train_no_D"]
    cache["targets"] = align.Targets(rows, negatives, cache["train"])
    cache["all"] = torch.cat((cache["train"], data.pub_z()))
    path = tmp_path / "checkpoint.pt"

    def launch(resume=False):
        align.vae.set_seed(42)
        model = align.Alignment(data)
        tokens = model.tokenize(rows)
        batches = align.epoch_batches(tokens, len(data.train), 4, 43)[:3]
        optim = align.optimizer_for(model, data, "broad", len(batches))
        if resume:
            saved = align.vae.load_checkpoint(path, model, *optim)
            step, partial = saved["global_step"], saved["extra"]["partial"]
            assert partial["cursor"] == 1
            align._restore(saved["extra"]["rng"])
        else:
            step, partial = 499, {}

        def checkpoint(step, checkpointed, partial):
            assert not checkpointed and step == 500
            align.vae.save_checkpoint(path, model, *optim, global_step=step,
                                      extra=dict(partial=partial, rng=align._rng(False)))

        row = align.train_epoch(data, model, cache, batches, tokens, "broad", 1, step, optim,
                                False, partial, checkpoint)
        return row, model.state_dict()

    continuous, model_a = launch()
    resumed, model_b = launch(resume=True)
    assert continuous["global_step"] == resumed["global_step"] == 502
    assert continuous["loss"] == resumed["loss"]
    assert all(torch.equal(t, model_b[k]) for k, t in model_a.items())


@pytest.mark.parametrize("module", ["train_align_v3", "cache_latents_v3"])
def test_v3_cli_smoke(align, monkeypatch, module):
    import runpy

    monkeypatch.setattr(sys, "argv", [module, "--smoke-test"])
    runpy.run_module(module, run_name="__main__")
