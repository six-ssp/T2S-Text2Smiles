"""M5 offline aggregation must detect row drift and keep missing FCD distinct from zero."""
from pathlib import Path

import pytest
import torch


def test_eval_m5_replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_m5 import VAL, check_replay, delta, read_pt, smoke, v1_replay

    smoke(tmp_path)
    name = f"{VAL}/0.pt"
    batch = read_pt(tmp_path / "latent_cache" / name)
    rows = [dict(cid=i, description=i, smiles="C") for i in batch["cids"]]
    with pytest.raises(ValueError, match="order mismatch"):
        v1_replay(tmp_path, VAL, [name], rows[::-1], batch["z_norm"])
    with pytest.raises(ValueError, match="targets differ"):
        v1_replay(tmp_path, VAL, [name], rows, batch["z_norm"] + 1)
    with pytest.raises(ValueError, match="replay drift"):
        check_replay({"m2t_r@1": .5}, {"m2t_r@1": .50000001}, "test")
    assert delta(dict(fcd=None, exact_count=8), dict(fcd=.5, exact_count=9),
                 ("fcd", "exact_count")) == dict(fcd=None, exact_count=-1)


def test_v2_replay_matches_export_across_amp_batches(tmp_path, monkeypatch):
    """Compare the actual FP16 vectors, not just ranks that may survive a cast."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_m5
    from stage2_data import ChemicalData, vae
    from train_align import Alignment, features

    cfg = vae.load_config(vae.ROOT / "configs/smoke_cpu.yaml")
    data = ChemicalData(tmp_path, cfg, True)
    if torch.cuda.is_available():
        data.device = torch.device("cuda")
        data.dtype, data.enabled = vae.resolve_amp_dtype("fp16", data.device)
    else:
        # Exercise AMP on CPU for this inference-only regression probe.
        data.dtype, data.enabled = torch.float16, True
    vae.set_seed(42)
    model = Alignment(data).eval()
    rows = [dict(cid=str(i), description=str(i), smiles="C") for i in range(10)]
    z = torch.randn(len(rows), 4, 16).half()
    trace = []

    def record(module, inputs, output):
        trace.append((len(output), inputs[0].dtype, output.dtype))

    model.project.chem_proj.in_proj.register_forward_hook(record)
    chunks = list(features(model, data, model.tokenize(rows), z))
    text, mol = (torch.cat([x[key] for x in chunks]) for key in ("e_text", "e_mol"))
    expected = trace.copy()
    trace.clear()
    monkeypatch.setattr(eval_m5, "recalls", lambda t, m, rows: (t, m))
    actual_text, actual_mol = eval_m5.v2_replay(
        data, model.project.requires_grad_(False), dict(z_norm=z, e_text=text), rows)
    print(data.device, "export:", expected, "replay:", trace)
    assert [n for n, _, _ in expected] == [4, 4, 2]
    assert trace == expected
    assert actual_text is text
    assert torch.equal(actual_mol, mol)
