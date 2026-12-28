"""Zero-download CPU smoke tests for all T2S-Text2Smiles stages and utilities."""

from __future__ import annotations

from pathlib import Path

import torch

from t2s.data.tokenizer import MoleculeTokenizer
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
