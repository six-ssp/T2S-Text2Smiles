"""Zero-download CPU smoke tests for all T2S-Text2Smiles stages and utilities."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from t2s.data.tokenizer import MoleculeTokenizer
from t2s.utils import chemistry
from t2s.models import (
    ChemTextAligner,
    ConditionalRectifiedFlow,
    DirectMLPProjector,
    PerceiverChemVAE,
    compute_retrieval_metrics,
    select_best_by_alignment,
)
from t2s.utils.checkpoint import load_checkpoint, save_checkpoint
from t2s.utils.config import load_config, resolve_amp_dtype, set_seed


def test_tokenizer_smiles_and_selfies_roundtrip(tmp_path: Path) -> None:
    smiles_corpus = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"]
    tok_smi = MoleculeTokenizer(mode="smiles").fit(smiles_corpus)
    batch = tok_smi.batch_encode(smiles_corpus, max_len=32)
    assert batch.shape[0] == len(smiles_corpus)
    assert tok_smi.decode(batch[2].tolist()) == smiles_corpus[2]

    saved = tok_smi.save(tmp_path / "vocab.json")
    loaded = MoleculeTokenizer.load(saved)
    assert loaded.vocab_size == tok_smi.vocab_size
    assert loaded.decode(batch[0].tolist()) == "CCO"

    selfies_corpus = ["[C][C][O]", "[C][=C][C][=C][C][=C][Ring1][=Branch1]"]
    tok_sf = MoleculeTokenizer(mode="selfies").fit(selfies_corpus)
    ids = tok_sf.encode(selfies_corpus[1], max_len=32)
    assert tok_sf.decode(ids) == selfies_corpus[1]
    assert tok_sf.tokenize("[C].[O]") == ["[C]", ".", "[O]"]


def run_script(name, *args):
    script = Path(__file__).resolve().parents[1] / "scripts" / name
    subprocess.run([sys.executable, str(script), *args], check=True)


def test_stage2_standardization(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from stage2_data import fit_stats, normalize, denormalize

    mu = torch.randn(128, 32, 24) * 4.91 + 0.98
    stats = fit_stats(mu)
    assert stats["z_mean"].shape == stats["z_std"].shape == (1, 32, 24)
    z = normalize(mu, stats)
    torch.testing.assert_close(z.mean(0), torch.zeros_like(z[0]))
    torch.testing.assert_close(z.std(0, correction=0), torch.ones_like(z[0]))
    torch.testing.assert_close(denormalize(z, stats), mu)
    torch.testing.assert_close(denormalize(z.half(), stats), mu, atol=.01, rtol=.001)
    assert fit_stats(mu[:1])["z_std"].min().item() == pytest.approx(.001)


def test_stage2_alignment():
    run_script("train_align.py", "--smoke-test")


def test_hard_negative_loss():
    from torch.nn import functional as F

    set_seed(42)
    net = ChemTextAligner(8, 6, 12, 4, dropout=0.)
    z, text = torch.randn(3, 2, 4), torch.randn(3, 6)
    hard = torch.randn(3, 2, 2, 4, requires_grad=True)
    old = net.compute_loss(z, text)
    out = net.compute_loss(z, text, hard)
    # Only the two negatives belonging to each prompt augment its denominator.
    t, m = old["e_text"], old["e_mol"]
    pos = t @ m.T
    scores = torch.stack([net.encode_chem(neg) @ x for x, neg in zip(t, hard)])
    targets = torch.arange(3)
    extended = F.cross_entropy(torch.cat([pos, scores], 1)*old["logit_scale"], targets)
    rank = F.relu(.1 + scores - pos.diagonal()[:, None]).mean()
    torch.testing.assert_close(out["loss"], .5*(old["loss"] + extended) + .25*rank)
    torch.testing.assert_close(out["loss_rank"], rank)
    out["loss"].backward()
    assert hard.grad.isfinite().all() and hard.grad.norm() > 0
    assert net.text_proj.out_proj.weight.grad.norm() > 0 and net.logit_scale.grad.isfinite()
    with pytest.raises(ValueError, match="hard negatives"):
        net.compute_loss(z, text, hard[1:])


def test_stage2_v2_alignment():
    run_script("train_align_v2.py", "--smoke-test")


def test_v2_repeated_chebi_batches(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_align_v2 import epoch_batches

    set_seed(42)
    rows = [dict(inchikey=i) for i in range(128)] * 2
    tokens = [[1] * (i + 1) for i in range(128)] * 2
    batches = epoch_batches(rows, tokens, 16)
    assert sorted(i for b in batches for i in b) == list(range(256))
    assert all(len({rows[i]["inchikey"] for i in b}) == 16 for b in batches)


def test_stage2_cache():
    run_script("cache_latents.py", "--smoke-test")


def test_stage2_protocol(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from select_stage1 import winner
    from train_align import epoch_batches, retrieval

    def score(exact, morgan):
        return dict(val_len256=dict(exact_match=exact, morgan_fts=morgan))

    assert winner(score(.9, .7), score(.8, 1.)) == "best_a.pt"
    assert winner(score(.9, .7), score(.9, .8)) == "best.pt"
    set_seed(42)
    rows = [dict(inchikey=i//2, cid=i, description=str(i), smiles=str(i)) for i in range(130)]
    batches = epoch_batches(rows, [[1, 2]]*130, 16)
    assert len({i for b in batches for i in b}) == 128
    assert all(len({rows[i]["inchikey"] for i in b}) == 16 for b in batches)
    e = torch.eye(130).half()
    report = retrieval(e, e, rows)
    assert report["retrieval_64"]["queries"] == 128
    assert report["val_len256"]["m2t_r@1"] == 1
    assert report["val_len256"]["mean_neg_cos"] == 0
    assert len(report["samples"]) == 5 and all(r["rank"] == 1 for r in report["samples"])


@pytest.mark.skipif(not (chemistry.HAS_RDKIT and chemistry.HAS_SELFIES), reason="needs RDKit + SELFIES")
def test_prepare_no_leak(tmp_path):
    run_script("prepare_data.py", "--smoke-test", "--out-dir", tmp_path)
    stats = json.loads((tmp_path / "data_stats.json").read_text())
    assert stats["splits"]["train"]["drops"]["invalid_smiles"] == 1
    for split in ("val", "test"):
        assert stats["train_inchikey_overlap"][split] == {"raw": 1, "clean": 1, "after": 0}
        assert stats["manifest"][split + ".jsonl"]["rows"] == 2
    train = json.loads((tmp_path / "train_no_leak.jsonl").read_text())
    assert train["smiles"] == "CC"
    for mode in ("smiles", "selfies"):
        vocab = MoleculeTokenizer.load(tmp_path / f"vocab_{mode}.json")
        assert vocab.vocab_size == stats["vocab_sizes"][mode] == 5


@pytest.mark.skipif(not (chemistry.HAS_RDKIT and chemistry.HAS_SELFIES), reason="needs RDKit + SELFIES")
def test_heldout_conversion_failure(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_data as prep

    encode = prep.smiles_to_selfies
    monkeypatch.setattr(prep, "smiles_to_selfies", lambda s: None if s == "C.C" else encode(s))
    stats = prep.prepare(tmp_path, smoke=True)
    assert stats["splits"]["test"]["selfies_failed_cids"] == ["8"]
    assert stats["manifest"]["test.jsonl"]["rows"] == 1
    assert stats["manifest"]["test_rdkit.jsonl"]["rows"] == 2


@pytest.mark.skipif(not chemistry.HAS_RDKIT, reason="needs RDKit")
def test_metrics_chemistry():
    evaluate = chemistry.evaluate_smiles_predictions
    metrics = evaluate(["CCCO", "OCCC", "CC", ""], ["CCCO", "CCCO", "CC", "C"], ["CC"], compute_fcd=False)
    assert metrics["validity"] == metrics["exact_match"] == 0.75
    assert metrics["uniqueness"] == pytest.approx(2 / 3)
    assert metrics["novelty"] == 0.5
    assert metrics["levenshtein"] == 0.75
    for key in ("maccs_fts", "rdk_fts", "morgan_fts"):
        assert metrics[key] == 1.0
    assert 0 < metrics["bleu4"] < metrics["bleu2"] < 1
    bad = evaluate(["", "CCO garbage"], ["C", "N"])
    assert bad["validity"] == bad["morgan_fts"] == 0
    assert bad["novelty"] is bad["fcd"] is None
    with pytest.raises(ValueError, match="non-empty"):
        evaluate(["CC"], [])
    with pytest.raises(ValueError, match="Invalid reference"):
        evaluate(["CC"], ["?"])


@pytest.mark.skipif(not chemistry.HAS_RDKIT, reason="needs RDKit")
def test_eval_cli(tmp_path):
    pred = tmp_path / "pred.jsonl"
    ref = tmp_path / "ref.jsonl"
    out = tmp_path / "metrics.json"
    pred.write_text('{"cid":"1","pred_smiles":"CCOC"}\n')
    ref.write_text('{"cid":1,"smiles":"CCOC"}\n')
    run_script("eval_metrics.py", "--pred-jsonl", pred, "--ref-jsonl", ref, "--train-jsonl", ref, "--out-json", out)
    scores = json.loads(out.read_text())
    assert scores["bleu2"] == scores["bleu4"] == scores["exact_match"] == 1
    assert scores["levenshtein"] == scores["novelty"] == 0


def test_full_pipeline_forward_backward_and_sampling(tmp_path: Path) -> None:
    set_seed(42)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "smoke_cpu.yaml")
    amp_dtype, use_scaler = resolve_amp_dtype(cfg["project"]["precision"], device="cpu")
    assert amp_dtype == torch.float32 and use_scaler is False

    corpus = ["CCO", "CCN", "c1ccccc1", "CC(=O)O"]
    tok = MoleculeTokenizer(mode="smiles").fit(corpus)
    input_ids = tok.batch_encode(corpus, max_len=cfg["data"]["max_mol_len"])
    aug_ids = tok.batch_encode(["OCC", "NCC", "c1ccccc1", "O=C(O)C"], max_len=cfg["data"]["max_mol_len"])

    # Stage 1: Perceiver-Bottleneck Chemical VAE
    vae_cfg = cfg["chem_vae"]
    vae = PerceiverChemVAE(
        vocab_size=tok.vocab_size,
        pad_id=tok.pad_id,
        max_len=cfg["data"]["max_mol_len"],
        d_model=vae_cfg["d_model"],
        n_heads=vae_cfg["n_heads"],
        n_enc_layers=vae_cfg["n_enc_layers"],
        n_dec_layers=vae_cfg["n_dec_layers"],
        d_ff=vae_cfg["d_ff"],
        dropout=vae_cfg["dropout"],
        num_latents=vae_cfg["num_latents"],
        latent_dim=vae_cfg["latent_dim"],
    )
    vae_losses = vae.compute_loss(input_ids, aug_input_ids=aug_ids, kl_beta=1e-3, inv_weight=0.1)
    assert torch.isfinite(vae_losses["loss"])
    vae_losses["loss"].backward()

    # Atomic checkpoint save / reload roundtrip
    ckpt_path = save_checkpoint(tmp_path / "latest.pt", model=vae, epoch=1, global_step=2, best_metric=0.5)
    meta = load_checkpoint(ckpt_path, model=vae)
    assert meta["epoch"] == 1 and meta["global_step"] == 2

    with torch.no_grad():
        mu, _ = vae.encode(input_ids)
        assert mu.shape == (len(corpus), vae_cfg["num_latents"], vae_cfg["latent_dim"])
        decoded = vae.decode_greedy(mu, bos_id=tok.bos_id, eos_id=tok.eos_id, max_len=16)
        assert decoded.shape[0] == len(corpus)

    # Stage 2: Chemical <-> Text Contrastive Alignment (using dummy text embeddings, zero download)
    align_cfg = cfg["alignment"]
    text_seq_dim = cfg["flow_prior"]["text_seq_dim"]
    text_seq = torch.randn(len(corpus), 10, text_seq_dim)
    text_pad_mask = torch.zeros(len(corpus), 10, dtype=torch.bool)
    text_pad_mask[:, -2:] = True
    text_pooled = text_seq[:, :8, :].mean(dim=1)

    aligner = ChemTextAligner(
        chem_in_dim=vae.flat_latent_dim,
        text_in_dim=text_seq_dim,
        proj_hidden_dim=align_cfg["proj_hidden_dim"],
        align_dim=align_cfg["align_dim"],
        dropout=0.0,
    )
    align_out = aligner.compute_loss(mu.detach(), text_pooled)
    assert torch.isfinite(align_out["loss"])
    align_out["loss"].backward()
    retr = compute_retrieval_metrics(align_out["e_text"], align_out["e_mol"])
    assert "t2m_r@1" in retr and "m2t_r@1" in retr

    # Stage 3A: Direct MLP Baseline
    mlp = DirectMLPProjector(
        text_dim=align_cfg["align_dim"],
        num_latents=vae_cfg["num_latents"],
        latent_dim=vae_cfg["latent_dim"],
        hidden_dim=cfg["mlp_baseline"]["hidden_dim"],
        num_blocks=cfg["mlp_baseline"]["num_blocks"],
        dropout=0.0,
    )
    mlp_out = mlp.compute_loss(align_out["e_text"].detach(), mu.detach())
    assert torch.isfinite(mlp_out["loss"])
    mlp_out["loss"].backward()

    # Stage 3B: Conditional Rectified Flow Prior + CFG Heun ODE Sampling + Best-of-N Reranking
    flow_cfg = cfg["flow_prior"]
    flow = ConditionalRectifiedFlow(
        num_latents=vae_cfg["num_latents"],
        latent_dim=vae_cfg["latent_dim"],
        d_model=flow_cfg["d_model"],
        n_heads=flow_cfg["n_heads"],
        n_layers=flow_cfg["n_layers"],
        d_ff=flow_cfg["d_ff"],
        text_seq_dim=text_seq_dim,
        global_cond_dim=align_cfg["align_dim"],
        dropout=0.0,
        cfg_drop_prob=0.5,  # high drop prob to exercise CFG masking path in smoke test
    )
    flow_out = flow.compute_loss(
        z_1=mu.detach(),
        global_cond=align_out["e_text"].detach(),
        text_seq=text_seq,
        text_pad_mask=text_pad_mask,
    )
    assert torch.isfinite(flow_out["loss"])
    flow_out["loss"].backward()

    flow.eval()
    n_cand = flow_cfg["rerank_num_candidates"]
    g_rep = align_out["e_text"].detach().repeat_interleave(n_cand, dim=0)
    seq_rep = text_seq.repeat_interleave(n_cand, dim=0)
    mask_rep = text_pad_mask.repeat_interleave(n_cand, dim=0)
    sampled = flow.sample(
        global_cond=g_rep,
        text_seq=seq_rep,
        text_pad_mask=mask_rep,
        num_steps=flow_cfg["sample_steps"],
        cfg_scale=flow_cfg["cfg_scale"],
        solver="heun",
    )
    assert sampled.shape == (len(corpus) * n_cand, vae_cfg["num_latents"], vae_cfg["latent_dim"])
    assert torch.isfinite(sampled).all()

    cand_z = sampled.view(len(corpus), n_cand, vae_cfg["num_latents"], vae_cfg["latent_dim"])
    best_z, best_idx, scores = select_best_by_alignment(cand_z, align_out["e_text"].detach(), aligner.chem_proj)
    assert best_z.shape == mu.shape
    assert best_idx.shape == (len(corpus),)
    assert scores.shape == (len(corpus), n_cand)


def test_vae_paired_loss_and_cached_decode():
    set_seed(123)
    model = PerceiverChemVAE(9, max_len=16, d_model=16, n_heads=2, n_enc_layers=1,
                             n_dec_layers=2, d_ff=32, dropout=0, num_latents=3, latent_dim=4).eval()
    assert len(model.blocks) == 2
    enc = torch.tensor([[1, 5, 6, 2], [1, 6, 2, 0]])
    target = torch.tensor([[1, 6, 5, 4, 2], [1, 6, 2, 0, 0]])
    mu, lv = model.encode(enc)
    losses = model.compute_loss(enc_input_ids=enc, dec_target_ids=target, aug_input_ids=target,
                                kl_free_bits=10, inv_weight=0.1, kl_beta=0.01)
    other = model.encode(target)[0]
    distance = 1 - torch.cosine_similarity(mu.flatten(1), other.flatten(1))
    torch.testing.assert_close(losses["inv_loss"], distance.mean())
    masked = model.compute_loss(enc, target, pair_mask=torch.tensor([True, False]))
    compact = model.compute_loss(enc, target[:1], pair_indices=torch.tensor([0]))
    torch.testing.assert_close(masked["inv_loss"], distance[0])
    torch.testing.assert_close(compact["inv_loss"], distance[0])
    assert model.compute_loss(enc, target, pair_mask=torch.zeros(2))["inv_loss"] == 0
    assert losses["kl_loss"] == 10
    assert model.kl_per_dim(mu.half(), lv.half()).dtype == torch.float32
    losses["loss"].backward()
    assert model.blocks[0].attn.in_proj_weight.grad is not None
    cached = model.decode_greedy(mu, 1, 2)
    model.train()  # with zero dropout this recomputes each prefix for comparison
    torch.testing.assert_close(cached, model.decode_greedy(mu, 1, 2))
    with torch.no_grad():
        model.to_logvar.bias.copy_(torch.tensor([-100., 100., -100., 100.]))
    lv = model.encode(enc)[1]
    assert lv.min() == -12 and lv.max() == 0


@pytest.mark.skipif(not (chemistry.HAS_RDKIT and chemistry.HAS_SELFIES), reason="needs RDKit + SELFIES")
def test_stage1_training_resume(tmp_path, monkeypatch):
    from argparse import Namespace

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import train_chem_vae as train

    cfg = load_config(root / "configs/default_t4.yaml")
    c = cfg["chem_vae"]
    assert train.weights(2, c) == (0., 0.)
    assert train.weights(3, c) == pytest.approx((2e-6, 0.01))
    assert train.weights(7, c) == (1e-5, 0.05)
    assert cfg["alignment"]["chem_in_dim"] == c["num_latents"] * c["latent_dim"] == 768
    assert all(cfg["flow_prior"][k] == c[k] for k in ("num_latents", "latent_dim"))
    tok, rows, val, _ = train.tiny_data()
    rows.append(dict(selfies="[C]" * 31, views=[]))
    samples, _ = train.encode_rows(tok, rows, val, 32)
    assert len(samples) == 8
    batch = next(iter(train.loader(samples, 8, 1., 42, True, False)))
    assert batch["enc_input_ids"].size(1) < 32
    assert torch.equal(batch["aug_input_ids"], batch["dec_target_ids"])
    assert not torch.equal(batch["enc_input_ids"], batch["dec_target_ids"])
    cfg = load_config(root / "configs/smoke_cpu.yaml")
    args = Namespace(smoke_test=True, resume=None, auto_resume=True)
    assert train.run(cfg, tmp_path, args) == 2
    latest = tmp_path / "checkpoints/stage1_vae/latest.pt"
    state = torch.load(latest, map_location="cpu", weights_only=True)
    assert {"model", "ema", "optimizer", "scheduler", "scaler", "best_metric"} <= state.keys()
    assert not latest.with_suffix(".pt.tmp").exists()
    assert train.run(cfg, tmp_path, args) == 2
    stats = json.loads((tmp_path / "runs/stage1_vae/metrics.json").read_text())
    assert stats["val_all"]["count"] == 3 and stats["invariance"]["count"] == 3
    assert len(stats["history"]) == 1


@pytest.mark.parametrize("script", ["train_mlp_baseline.py", "train_flow_prior.py"])
def test_m3_training(script):
    run_script(script, "--smoke-test")


def test_m3_aux_and_integrators():
    from importlib.util import find_spec
    from torch import nn
    flow = ConditionalRectifiedFlow(4, 16, 64, 4, 2, 128, 64, 64, 0., 0.)
    for block in flow.blocks:
        for attn in (block.self_attn, block.cross_attn):
            assert isinstance(attn.q_norm, nn.LayerNorm)
            assert isinstance(attn.k_norm, nn.LayerNorm)
    proj = nn.Linear(64, 64).eval().requires_grad_(False)
    z, g, seq = torch.randn(4, 4, 16), torch.randn(4, 64), torch.randn(4, 8, 64)
    mask = torch.zeros(4, 8, dtype=torch.bool)
    losses = flow.compute_loss(z, g, seq, mask, chem_proj=proj)
    assert torch.allclose(losses["loss"], losses["flow_loss"] + losses["align_aux_loss"])
    losses["align_aux_loss"].backward()
    assert flow.out_proj.weight.grad.norm() > 0 and proj.weight.grad is None
    flow.cfg_drop_prob = 1.
    assert flow.compute_loss(z, g, seq, mask, chem_proj=proj)["align_aux_loss"] == 0
    flow.eval()
    nn.init.constant_(flow.out_proj.bias, .25)
    for solver in ("heun", "diffusers_euler"):
        if solver == "diffusers_euler" and find_spec("diffusers") is None:
            with pytest.raises(ImportError):
                flow.sample(g, seq, mask, 3, 2., solver, z)
        else:
            assert torch.allclose(flow.sample(g, seq, mask, 3, 2., solver, z), z + .25, atol=1e-6)
    with pytest.raises(ValueError):
        flow.sample(g, seq, solver="unknown")


def test_m3_sealed_evaluation():
    run_script("sample_and_eval.py", "--smoke-test")


def test_m3_diversity_and_split_guard(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from sample_and_eval import diversity, strict_score, Stage3
    data = Stage3(tmp_path, True)
    with pytest.raises(ValueError, match="Reserved"):
        data.split("test_len256")
    assert diversity([["CCO", "CCO"]])["mean_pairwise_morgan_distance"] == 0
    assert diversity([["C", "O", ""]])["mean_pairwise_morgan_distance"] == 1
    score = strict_score(data, ["CO"], ["CO"], torch.zeros(1, 4, 16), torch.ones(1, 64), ["C"])
    assert score["validity"] == score["exact_match"] == score["morgan_fts"] == .5
    assert score["valid_only"]["morgan_fts"] == 1 and score["novelty"] == 0


def test_m4_metadata_restore(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cache_latents import restore_metadata
    from train_chem_vae import write_json

    runs = tmp_path / "runs"
    m2 = {"frozen": {"sha256": "a"}, "best_sha256": "b"}
    lock = {"provenance": {"stage1_sha256": "a", "stage2_sha256": "b"}}
    m3 = dict(lock=lock, training={"stage3a_mlp": {"epoch": 1}, "stage3b_flow": {"epoch": 2}},
              sweep=[], rerank={}, diversity={}, val_oracle={}, test_rdkit={"excluded": 27})
    write_json(runs / "stage2_align/metrics.json", m2)
    write_json(runs / "stage3_eval/metrics.json", m3)
    restore_metadata(tmp_path)
    restore_metadata(tmp_path)
    restored = json.loads((runs / "stage3_eval/lock.json").read_text())
    assert restored["lock"] == lock and "test_rdkit" not in restored
    assert json.loads((runs / "stage3b_flow/metrics.json").read_text()) == {"epoch": 2}
    write_json(runs / "stage1_vae_v2/frozen.json", {"sha256": "different"})
    with pytest.raises(ValueError, match="Refusing"):
        restore_metadata(tmp_path)


def test_m4_rerank(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_onmanifold_rerank import consensus, pick
    groups = [["CC", "CC", "O", ""]]
    mbr = consensus(groups)
    torch.testing.assert_close(mbr, torch.tensor([[1/3, 1/3, 0., 0.]]))
    cos = torch.tensor([[.1, .2, .8, 0.]])
    ok = cos.ne(0)
    assert pick(groups, cos, ok, mbr)[0] == ["CC"]
    assert pick(groups, cos, ok, cos)[0] == ["O"]
    run_script("eval_onmanifold_rerank.py", "--smoke-test")


def test_hybrid_decoder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_align import TinyText
    from t2s.models import ChemicalLatentHybridDecoder

    set_seed(123)
    vae = PerceiverChemVAE(11, max_len=12, d_model=16, n_heads=2, n_enc_layers=1,
                           n_dec_layers=2, d_ff=32, dropout=0, num_latents=3, latent_dim=4)
    model = ChemicalLatentHybridDecoder(vae.requires_grad_(False), TinyText(16), 16, .1, 2., 1.)
    ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
    mask = ids.ne(0)
    z = torch.randn(2, 3, 4)
    tgt = torch.tensor([[1, 4, 5, 2], [1, 7, 2, 0]])
    mem, pad = model.memory(ids, mask, z)
    assert pad.dtype == torch.bool and not pad[:, :3].any() and torch.equal(pad[:, 3:], ~mask)
    torch.testing.assert_close(mem[:, :3], model.null_chem_mem.expand(2, -1, -1))
    loss = model.compute_loss(ids, mask, z, tgt)
    loss.backward()
    assert loss.isfinite() and model.null_chem_mem.grad.norm() > 0
    assert model.token_emb.weight.grad is not None and vae.token_emb.weight.grad is None
    model.eval()
    chem = model.memory(ids, mask, z)[0][:, :3]
    torch.testing.assert_close(chem, vae.from_latent(2*z+.1)+vae.latent_pos_emb)
    torch.testing.assert_close(model.memory(ids, mask, None)[0][:, :3], mem[:, :3])
    greedy = model.decode_greedy(ids, mask, z, 1, 2)
    torch.testing.assert_close(greedy, model.decode_beam(ids, mask, z, 1, 2, 1)[0][:, 0])
    seq, scores = model.decode_beam(ids, mask, z, 1, 2, beam_size=8)
    assert scores.shape == (2, 8) and (scores[:, :-1] >= scores[:, 1:]).all()
    for j in range(8):
        tokens = seq[:, j, 1:]
        logits = model(ids, mask, z, seq[:, j, :-1])
        lp = logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        expected = (lp*tokens.ne(0)).sum(1)/tokens.ne(0).sum(1).float().pow(.6)
        torch.testing.assert_close(scores[:, j], expected, atol=1e-5, rtol=1e-5)


def test_hybrid_training():
    run_script("train_hybrid_decoder.py", "--smoke-test")


def test_three_signals(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_hybrid import choose, grid_search, GRID
    from eval_onmanifold_rerank import consensus, oracle_metrics

    groups = [["CO", "CC", "CC", "N", ""]]
    cos = torch.tensor([[.1, .2, .2, .9, 10.]])
    bank = (groups, cos, torch.tensor([[True]*4+[False]]),
            torch.tensor([[-.1, -.2, -.3, -.4, -.5]]), consensus(groups))
    assert choose(bank)[0] == ["CO"]
    assert choose(bank, dict(lm=.1, align=1, mbr=.1))[0] == ["N"]
    assert choose(bank, dict(lm=.1, align=.1, mbr=1))[0] == ["CC"]
    assert choose(bank, dict(lm=10, align=.1, mbr=.1))[0] == ["CO"]
    sweep = grid_search(bank, ["N"])
    assert len(sweep) == len(GRID) and max(r["exact_count"] for r in sweep) == 1
    oracle = oracle_metrics(groups, ["N"])
    assert oracle["exact_count"] == oracle["morgan_fts"] == oracle["maccs_fts"] == 1


def test_hybrid_evaluation():
    run_script("eval_hybrid.py", "--smoke-test")
