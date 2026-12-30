"""M7 production dimensions, hardware routing, interruption safety and split seal."""
from pathlib import Path

import pytest
import torch


@pytest.fixture
def m7(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m7_common
    torch.set_num_threads(2)
    return m7_common


def test_large_vae_architecture_and_ema(m7):
    cfg = m7.config()
    tok = m7.vae.tiny_data()[0]
    net = m7.encoder(tok, cfg, torch.device("cpu"))
    assert len(net.encoder.layers) == len(net.decoder.layers) == 8
    assert net.d_model == 512 and net.flat_latent_dim == 1536
    assert len(net.blocks) == 2 and net.decoder.layers[0].self_attn.num_heads == 8
    ids = torch.tensor([[1, 4, 5, 2]])
    with torch.inference_mode():
        out = net(ids, deterministic=True)
    assert out["mu"].shape == (1, 48, 32)
    assert torch.equal(out["mu"], out["z"])
    assert out["logits"].shape == (1, 3, tok.vocab_size)
    assert out["logvar"].min() >= -12 and out["logvar"].max() <= 0


def test_stage1_resume_and_train_only_stats(m7, tmp_path, monkeypatch):
    import train_chem_vae_v3 as stage

    folder = tmp_path/"checkpoints"/m7.VAE_RUN
    replace = Path.replace

    def interrupt(path, dest):
        if dest == folder/"best.pt":
            raise InterruptedError
        return replace(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(InterruptedError):
            stage.run(tmp_path, True)
    state = m7.read_pt(folder/"latest.pt")
    assert {"model", "ema", "optimizer", "scaler", "scheduler", "epoch", "global_step",
            "best_metric", "config"} <= state.keys()
    result = stage.run(tmp_path, True, auto_resume=True)
    assert result["global_step"] == 2 and result["training_complete"]
    data = m7.M7Data(tmp_path, True)
    net = m7.encoder(data.tok, data.cfg, data.device, folder/"best.pt")
    frozen = tmp_path/"latent_cache"/m7.VAE_RUN/"latent_stats.pt"
    stats = m7.read_pt(frozen)
    mu = stage.encode(net, [r["ids"] for r in data.train], data.device, data.amp)
    assert stats["count"] == len(data.train)
    assert torch.equal(stats["z_mean"], stage.fit_stats(mu)["z_mean"])
    assert result == stage.run(tmp_path, True, auto_resume=True)
    with frozen.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        stage.run(tmp_path, True, auto_resume=True)


def test_no_mock_download_aligner_hybrid_and_blocklist(m7, tmp_path):
    import prepare_m7_corpus as corpus
    from train_hybrid_v4 import data_v4, HybridV4
    from m7_backbone import FULL, SCI, PINS
    assert m7.config()["alignment"]["text_model_revision"] == PINS[FULL][0]
    assert SCI in PINS
    data = data_v4(tmp_path, True)
    assert set(data.rows) == {"train_no_leak", "val_len256", "external", "retention"}
    r = data.rows["external"]
    denied = {k: {k} for k in ("val", "test_rdkit", "pcdes", "retention")}
    for k in denied:
        with pytest.raises(ValueError):
            corpus.audit(r, r, data.train, dict(denied, **{k: {r[0]["inchikey"]}}))
    h = HybridV4(data)
    inputs = h.align.inputs(h.align.tokenize(data.train), [0, 1])
    text, _ = h.align.text(*inputs)
    vec = h.align.project.encode_text(text)
    pred = h.predict(vec)
    assert pred.shape == (2, 4, 16)
    target = torch.nn.utils.rnn.pad_sequence([r["ids"] for r in data.train[:2]], batch_first=True)
    loss = h.net.compute_loss(*inputs, pred.float(), target, .03)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None for p in h.mlp.parameters())


@pytest.mark.parametrize("cc,dtype,scale", [(7, torch.float16, True), (8, getattr(torch, "bfloat16"), False)])
def test_precision_routing(m7, monkeypatch, cc, dtype, scale):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (cc, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        assert m7.enable_tf32("cuda") == (cc >= 8)
        assert m7.vae.resolve_amp_dtype(m7.config()["project"]["precision"], "cuda") == (dtype, scale)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old
