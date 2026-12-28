# T2S-Text2Smiles Technical Design Specification

## 1. Problem Formulation

Given a natural-language chemical description $T$, generate valid, diverse, semantically faithful canonical SMILES strings $S$ by explicitly building and aligning a continuous chemical space $\mathcal{Z}_{\text{chem}}$ with a scientific text space $\mathcal{Z}_{\text{text}}$ encoded by **SciBERT**.

---

## 2. Four-Stage Architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1: Chemical Space (ChemVAE)"]
        M1["SMILES / SELFIES (with SMILES Aug)"] --> Enc["6L Transformer Encoder + K=32 Latent Queries"]
        Enc --> Z["Latent z_mol (K=32 x d=24 = 768d)"]
        Z --> Dec["6L Causal Transformer Decoder (Cross-Attn)"]
        Dec --> Out1["Reconstructed SELFIES -> Canonical SMILES"]
    end

    subgraph S2["Stage 2: Cross-Modal Alignment"]
        Z2["Frozen z_mol (768d)"] --> P1["Chem Projector -> e_mol (256d, L2-norm)"]
        Txt["Text Prompt"] --> SB["SciBERT (768d)"]
        SB --> P2["Text Projector -> e_text (256d, L2-norm)"]
        P1 <-->|"Symmetric InfoNCE"| P2
    end

    subgraph S3["Stage 3B: Conditional Rectified Flow Prior"]
        Noise["z_0 ~ N(0, I) (32 x 24)"] --> RF["8L Flow Transformer (AdaLN + Cross-Attn)"]
        SB2["SciBERT Seq + Aligned e_text"] --> RF
        RF -->|"32-50 ODE Steps + CFG"| Zhat["Generated z_hat (32 x 24)"]
        Zhat --> Dec2["Frozen Stage-1 Decoder -> SMILES"]
        Dec2 -->|"Optional Best-of-N"| Rank["Stage-2 Cosine Reranker"]
    end
```

---

## 3. Stage-by-Stage Specification

### Stage 1: Perceiver-Bottleneck Chemical VAE (`src/t2s/models/chem_vae.py`)

- **Why Perceiver-Bottleneck ($K=32$ slots $\times$ $d=24$)?**
  - A single pooled vector often struggles to preserve exact branch/ring topology on complex ChEBI-20 molecules, whereas LDMol's $127 \times 64$ latent (8,128 floats) ties latent slots to SMILES token positions and needs 8×A100 to diffuse.
  - Two pre-LN blocks apply cross-attention, slot self-attention and FFN to 32 learned queries. The decoder attends to $32 \times 24=768$ latent coordinates. Slot order is learned; enumeration invariance is a training objective, not a guarantee.
- **Internal representation**: SELFIES with a fixed train-only vocabulary and 256 positions including BOS and EOS. Encoder inputs randomly alternate between canonical and randomized views; decoder targets are always canonical.
- **Training Objective**:
  $$\mathcal{L}_{\text{VAE}} = \mathcal{L}_{\text{CE}}(\hat{y}, y) + \beta(t)\, D_{\text{KL}}\!\left(q(z \mid x)\,\|\,\mathcal{N}(0, I)\right) + \lambda_{\text{inv}}\, (1 - \cos(\mathrm{vec}\,\mu(x_{\text{canon}}), \mathrm{vec}\,\mu(x_{\text{aug}})))$$
  - Clamp log variance to $[-12,0]$. Average FP32 KL across coordinates with zero free bits. KL and paired cosine distance weights are zero in epochs 1-2, then ramp to $10^{-5}$ and $0.05$ at epoch 7. Both stay at full weight in Phase B. Cosine distance removes the incentive to shrink both means uniformly, but does not enforce a particular latent scale.
  - In Phase A mix unlabeled canonical inputs with two copies of ChEBI training rows. In Phase B specialize on ChEBI only. Fit the vocabulary once on the training union; keep the same v2 mapping for later stages.

### Stage 2: Chemical ↔ SciBERT Contrastive Alignment (`src/t2s/models/alignment.py`)

- **Text Encoder**: `allenai/scibert_scivocab_uncased` (768-dim). Freeze embeddings and layers 0–3; fine-tune layers 4–11 and pooler. Sum masked mean and pooler output before projection. Use at most 224 WordPieces including special tokens.
- **Chemical Representation**: Frozen Stage-1 posterior mean $\mu_{\text{mol}} \in \mathbb{R}^{32 \times 24}$ flattened to 768-d, passed through a 2-layer residual MLP projector to L2-normalized $e_{\text{mol}} \in \mathbb{R}^{256}$.
- **Objective**: Symmetric InfoNCE (CLIP loss) with learnable logit scale $\exp(\alpha)$ clamped to $\le 100$.
- **Outputs**:
  1. Bidirectional retrieval metrics on full eligible validation and fixed 64-way batches; test is reserved for M3.
  2. Offline FP16 shards (`z_norm`, `e_mol`, `e_text`, first 160 SciBERT states and boolean padding mask) in `$WORK_ROOT/latent_cache`. Fit each of the 768 means and population standard deviations on canonical eligible train_no_leak only. All M2/M3 projectors and priors use standardized coordinates. Undo this transformation only at the VAE decoder.

### Stage 3A: Direct Alignment-to-Chemical MLP Baseline (`DirectMLPProjector`)

- **Purpose**: Directly tests the naive hypothesis *"encode text with SciBERT → project into chemical space → decode"*.
- **Model**: Residual MLP mapping $e_{\text{text}} \in \mathbb{R}^{256} \to \hat{z}_{\text{mol}} \in \mathbb{R}^{32 \times 24}$, trained with MSE + cosine loss.
- **Expected Diagnostic Outcome**: High speed, decent coarse neighborhood recovery, but visibly lower exact match / Morgan FTS and poor diversity due to **Modality Gap** and **One-to-Many Mean Collapse**.

### Stage 3B: Conditional Rectified Flow Prior (`ConditionalRectifiedFlow`)

- **Formulation (Rectified Flow / Optimal-Transport Flow Matching)**:
  - Sample $z_0 \sim \mathcal{N}(0, I)$ and data latent $z_1 = z_{\text{mol}}$ (standardized per-channel using training-set mean/std).
  - Linear interpolation at $t \sim \text{LogitNormal}(0, 1)$ (or $\mathcal{U}[0,1]$):
    $$z_t = (1 - t)\, z_0 + t\, z_1, \qquad u_{\text{target}} = z_1 - z_0$$
  - Velocity network $v_\theta(z_t, t, c_{\text{global}}, C_{\text{seq}})$: 8-layer DiT/SiT-style Transformer (`d_model=512`, 8 heads, 39.18M params) over the $K=32$ latent tokens, modulated by **AdaLN-Zero** from `(timestep + aligned e_text)` and **Cross-Attention** to SciBERT token features `C_seq`.
  - Loss: $\mathcal{L}_{\text{FM}} = \mathbb{E}\left[\|v_\theta(z_t, t, c) - (z_1 - z_0)\|_2^2\right]$.
  - **Classifier-Free Guidance (CFG)**: Drop text conditioning with probability $p_{\text{drop}} = 0.10$ during training; sample via 32–50 step **Heun (2nd-order) or Euler ODE** with guidance scale $w \in [1.5, 3.0]$:
    $$v_{\text{cfg}} = v_\theta(z_t, t, \varnothing) + w \cdot \left(v_\theta(z_t, t, c) - v_\theta(z_t, t, \varnothing)\right)$$
- **Architecture:** independently implemented [DiT](https://github.com/facebookresearch/DiT) / [SiT](https://github.com/willisma/SiT) modulation for chemical slots. Use three zero-initialized gates, shared SciBERT KV projection, per-block query/key normalization, a 256-wide modulation bottleneck and timm Mlp. Cache normalized text keys during sampling. There is no image patchifier or pretrained image checkpoint.
- **Endpoint objective:** add 0.05 times the batch mean of `t² * keep * (1 - cosine(chem_proj(flatten(z_t + (1-t)*v)), e_text))`. Project in FP32 with a frozen head; preserve derivatives to the velocity field.
- **Integration:** Heun uses two field evaluations per step. For FlowMatchEulerDiscreteScheduler the noise fraction decreases: `sigma = 1-t`, so pass `-v`. Guidance combines conditional and learned null branches.
- **Best-of-N:** score standardized candidates directly by frozen chemical projector cosine before greedy decoding. This is a latent-space score, not a measure of decoded graph correctness. Compare candidate one against the winner of the same eight draws. Only validation diversity and the coverage diagnostic require decoding every candidate.

---

## 4. T4 Memory & Runtime Budget

| Stage | GPU Models Loaded | Precision | Batch Size (eff.) | Est. VRAM on T4 |
| :--- | :--- | :--- | :--- | :--- |
| Stage 1: ChemVAE | 6L Enc + 2 latent blocks + 6L Dec (~30M) | FP16 AMP | A: 96, B: 64 | see peak_vram_mb in metrics.json |
| Stage 2: SciBERT Align | SciBERT (top 8L) + Projectors | FP16 AMP | 128, no accumulation | see peak_vram_mb |
| Stage 3A: MLP Baseline | MLP (~2M, cached latents) | FP16 AMP | 256 | < 1 GB |
| Stage 3B: Flow Prior | 8L Flow Transformer (~39M, cached) | FP16 AMP | 64–128 | ~10 GB incl. cached training shards |
