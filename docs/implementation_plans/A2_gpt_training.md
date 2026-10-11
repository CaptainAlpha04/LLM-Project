# Implementation plan: Assignment 2 (GPT on our Urdu corpus)

Evidence for every choice is in `docs/research/02_small_lm_training_research.md`.

## 0. Environment

| Item | Choice | Notes |
|---|---|---|
| OS | WSL2 Ubuntu 24.04, or native Windows | WSL's virtual disk lives on C: (only ~15 GB free) → **move the WSL distro to D:** (`wsl --export` / `--import`) or use a native Windows venv on D: |
| PyTorch | 2.14.x, CUDA 13 wheels | Blackwell sm_120 needs CUDA ≥ 12.8 builds |
| Compile | `torch.compile` (Linux Triton, or `triton-windows<3.9` natively) | |
| Attention | `F.scaled_dot_product_attention(is_causal=True)` | FA3/FA4 do not run on sm_120 |
| Precision | bf16 autocast, fp32 master weights | |

## 1. Data loader

* `np.memmap` over `train.bin` / `val.bin` (uint16).
* Random windows of `T+1` tokens; optionally **BOS-aligned** windows (start right after an `<|endoftext|>`, id 256).
* **Source-weighted sampling**: `data/final/manifest.json` gives each source's byte range in `train.txt`. `encode_corpus.py` preserves order, so token ranges follow from EOT counts. The phase-2 (decay) mix can then upweight curated sources without re-encoding.

## 2. Model (nanochat-style GPT)

```
vocab 50,000 (padded to 50,048)  ·  RoPE (θ=10k)  ·  pre-norm RMSNorm (no params)  ·  QK-norm
ReLU² MLP (4×)  ·  no biases  ·  zero-init output projections  ·  logit softcap 15 (fp32 logits)
untied embedding / head (tie only if params are capped)  ·  MHA, head_dim 128
```

| Config | L × d | heads | params (matrices) | params (emb + head) |
|---|---|---|---|---|
| S | 12 × 768 | 6 | 85M | 77M |
| M | 14 × 896 | 7 | 135M | 90M |

Memory: chunked cross-entropy (the 50k-vocab logits are the largest activation); micro-batch 4–8 × 1024 tokens with gradient accumulation; activation checkpointing if needed.

## 3. Optimiser and schedule

* **Muon** (Polar-Express/Newton–Schulz, Nesterov 0.95, lr ≈ 0.02) on 2-D block matrices.
* **AdamW** (β = 0.8/0.95, eps 1e-10) on embeddings (lr ≈ 0.3·(d/768)^-0.5, no WD), head (≈ 0.004), scalars.
* Batch ≈ 262k tokens/step.
* **WSD**: ~100 warmup steps → constant → **linear decay to ~5% over the last 50–60%**; EMA of weights during decay.
* Baseline to beat: AdamW lr 3e-3, cosine, same tokens.

## 4. Data mix

| Phase | Share of steps | Mix |
|---|---|---|
| Stable | ~45% | full train corpus by natural size (FineWeb-2 dominant) |
| Decay | ~55% | upweight curated (Wikipedia, Wikisource, Makhzan, own news ×2–3), FineWeb docs with high FineTranslations `edu_score` |

Keep ≤ 4 epochs on any slice (Muennighoff 2023).

## 5. Evaluation

* **Val bits-per-byte** = Σ NLL / (ln 2 · UTF-8 bytes of the val text): comparable across tokenizers.
* Val loss per token (for our own curves only).
* Generation samples on fixed Urdu prompts (temperature 0.8, top-p 0.9).

## 6. Experiment protocol

1. **Throughput benchmark** (1 h): S and M configs, measure tokens/s and peak memory.
2. **Ablations** (~1 h each, d=512, L=8, 200M tokens, full decay): Muon vs AdamW; LR ×{0.5, 1, 2}; untied vs tied; with and without decay-phase upweighting. Judge on **end-of-run val BPB**.
3. **Main run**: best config, 1.5–2.5B tokens, checkpoint every 30–60 min, resumable.
4. Optional: 2–3 short anneals from the end-of-stable checkpoint with different data orders, then weight-average them.
