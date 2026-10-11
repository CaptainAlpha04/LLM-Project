# Research: The best small GPT under tight compute (for Assignment 2)

> Compiled 2026-10-11 from a literature sweep. Throughput and wall-clock numbers are **estimates** to be replaced by measurements. Items marked **UNVERIFIED** could not be confirmed from a primary source.

Target: GPT-style model trained from scratch on our Urdu corpus with our 50k byte-level BPE, on one **RTX 5070 Laptop (8 GB, Blackwell sm_120)**.

## 1. Speedrun-style training

### modded-nanogpt (Keller Jordan et al.), [github](https://github.com/KellerJordan/modded-nanogpt)
Record #92: **~40 s on 8×H100** to 3.28 FineWeb val loss (llm.c baseline: 45 min). Current config: 11 layers × 768, staged seq-len/batch schedules, **LR linear cooldown over the last 80%**.

| Technique | Use on 8 GB laptop? |
|---|---|
| RoPE, tuned LR | ✅ |
| **Muon optimizer** | ✅ big win |
| ReLU², zero-init output projections, **QK-norm** | ✅ |
| Untied embedding/head | ✅ if no parameter cap |
| x0/embedding skips, momentum warmup, **logit softcap 15** | ✅ cheap |
| bf16 activations | ✅ |
| U-net skips, value embeddings | ⚠️ VEs cost V×d params each but no FLOPs |
| FlexAttention sliding windows | ⚠️ sm_120 support UNVERIFIED; use SDPA causal |
| FP8 LM head | ⚠️ UNVERIFIED on sm_120 |
| EoS-aligned batches, longer cooldown, batch-size schedule | ✅ |
| Polar Express (Newton-Schulz replacement), NorMuon, cautious WD | ✅ |
| Smear / backout | ✅ cheap |
| Multi-token prediction, bigram hash embedding | ⚠️ phase-2 experiments |
| FA3, CUDA graphs, distributed tricks | ❌ |
| Tail weight averaging / EMA | ✅ |

### Muon and follow-ups
* **Muon** (Keller Jordan, 2024, [blog](https://kellerjordan.github.io/posts/muon/)): Nesterov momentum + 5 Newton–Schulz orthogonalisation steps in bf16; **only for 2D hidden matrices** (embeddings/head/scalars use AdamW). 1.35× on the speedrun. Built into PyTorch as `torch.optim.Muon` (2.14 docs).
* **Muon is Scalable for LLM Training** (Moonshot AI, Feb 2025, [arXiv:2502.16982](https://arxiv.org/abs/2502.16982)): add weight decay and scale updates by 0.2·√max(A,B) to match AdamW RMS → reuse AdamW LR/WD; ~2× compute efficiency.
* **NorMuon** (Li, Liu et al., Oct 2025, [arXiv:2510.05491](https://arxiv.org/abs/2510.05491)): per-neuron second moment after orthogonalisation; +11.3% efficiency over Muon at 1.1B.
* **AdaMuon** ([arXiv:2507.11005](https://arxiv.org/abs/2507.11005)), **Dion** ([arXiv:2504.05295](https://arxiv.org/abs/2504.05295), multi-GPU oriented), **Polar Express** (ICLR 2026, [arXiv:2505.16932](https://arxiv.org/abs/2505.16932): better polynomial than Newton–Schulz).

### Optimizer benchmarks
* **Fantastic Pretraining Optimizers and Where to Find Them** (Wen, Hall, Ma, Liang, Sep 2025, [arXiv:2509.02046](https://arxiv.org/abs/2509.02046)): against well-tuned AdamW, matrix optimizers (Muon, SOAP) give **~1.4× at 0.1B**, ~1.1× at 1.2B. **Compare at end of training**: rankings flip during LR decay.
* **Benchmarking Optimizers for LLM Pretraining** (Semenov, Pagliardini, Jaggi, Sep 2025, [arXiv:2509.01440](https://arxiv.org/abs/2509.01440)): ~2,900 runs, 124M–720M; AdEMAMix strong; Muon prefers WD 0.1.

### nanochat (Karpathy, 2025–26), [github](https://github.com/karpathy/nanochat): best single-GPU reference
RoPE, QK-norm, untied embedding/head, ReLU² MLP, parameter-free RMSNorm, no biases, per-layer residual/x0 lambdas, smear, backout, value embeddings on alternating layers, **softcap 15**, fp32 logits. Width = depth × 64, head_dim 128. Muon (Polar Express, lr 0.02, cautious WD) + AdamW (embedding lr 0.3, head 0.008, betas 0.8/0.95). Schedule: 40 warmup steps, constant, **linear warmdown over the last 65% to 5%**. Rule of thumb: **tokens ≈ 12 × (matrix + head params)**. Metric: **val bits-per-byte**. On non-Hopper GPUs it falls back to SDPA (use `--window-pattern L`), which applies to sm_120.

### Parameter Golf: What Really Works? (Paudel, Sheshappanavar, Jul 2026, [arXiv:2607.01517](https://arxiv.org/abs/2607.01517))
Analysis of 2,037 PRs to OpenAI's 16 MB / 10-min challenge scored in bpb: most single tricks give < 1%; robust wins are **SWA/EMA**, value residuals; **sliding-window evaluation** alone gave −0.032 bpb. → Learn exactly how the competition evaluates.

## 2. Scaling laws for small budgets

* **Chinchilla** (Hoffmann et al., 2022, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)): ~20 tokens/param; C ≈ 6ND.
* **Resolving Discrepancies in Compute-Optimal Scaling** (Porian et al., NeurIPS 2024, [arXiv:2406.19146](https://arxiv.org/abs/2406.19146)): count the head FLOPs (≈30% of FLOPs at V = 50k, d = 768); **tune AdamW β2 at small batch**.
* **Scaling Data-Constrained LMs** (Muennighoff et al., 2023, [arXiv:2305.16264](https://arxiv.org/abs/2305.16264)): **up to ~4 epochs ≈ unique data**; beyond that returns decay.
* **Pre-training under infinite compute** (Kim, Kotha, Liang, Hashimoto, ICLR 2026, [arXiv:2509.14786](https://arxiv.org/abs/2509.14786)): with many epochs, optimal **WD is far above 0.1** (0.8 at 150M); ensembles beat single models.
* **Scaling Laws Beyond Fixed Training Durations** (Hägele et al., NeurIPS 2024, [arXiv:2405.18392](https://arxiv.org/abs/2405.18392)): constant LR + cooldown (WSD) matches cosine; SWA helps for free.
* **Straight to Zero** (Bergsma et al., ICLR 2025, [arXiv:2502.15938](https://arxiv.org/abs/2502.15938)): **linear decay to zero beats cosine-to-10%**.
* **MiniCPM** (Hu et al., 2024, [arXiv:2404.06395](https://arxiv.org/abs/2404.06395)): WSD with ~10% decay; **high-quality data mixed into the decay** gives big gains.

### Size for our laptop (estimates, measure tok/s first)
Assumes ~15–30 sustained bf16 TFLOPS (UNVERIFIED), V padded to 50,048, T = 1024.

| Config | L × d | Matrix params | Emb/head each | GFLOP/token | Est. tok/s | 2B tokens |
|---|---|---|---|---|---|---|
| S | 12 × 768 | 84.9M | 38.4M | 0.85 | ~29k | ~19 h |
| **M** | 14 × 896 | 134.9M | 44.8M | 1.23 | ~20k | ~27 h |
| L | 16 × 1024 | 201.3M | 51.2M | 1.72 | ~14.5k | ~38 h |

**M on ~2–2.5B tokens** is the sweet spot for a 1–1.5-day run; **S** is the safe fallback.

## 3. Data quality

* **FineWeb / FineWeb-Edu** (Penedo et al., 2024, [arXiv:2406.17557](https://arxiv.org/abs/2406.17557)): LLM-annotated educational-value classifier; keeping score ≥ 3 sharply improves knowledge benchmarks.
* **FineWeb-2** (Penedo et al., 2025, [arXiv:2506.20920](https://arxiv.org/abs/2506.20920); [card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)): **`urd_Arab`: 2,733,266,493 words, 4,809,542 docs, 19.93 GB UTF-8**. GlotLID language ID, global MinHash dedup, per-language heuristic thresholds. Keeps `minhash_cluster_size` for **rehydration** (upsampling). **For low-resource languages, over-filtering hurt** (Swahili: filtered ~1B tokens did worse than unfiltered ~3B).
* **FineWeb2-HQ** (Messmer et al., 2025, [arXiv:2502.10361](https://arxiv.org/abs/2502.10361)): XLM-R-embedding classifier keeps top 10%; **no Urdu subset**.
* **JQL** (Ali, Brack et al., EMNLP 2025, [arXiv:2505.22232](https://arxiv.org/abs/2505.22232)): LLM annotators distilled into heads on Snowflake Arctic Embed v2; **percentile thresholds** (keep above 0.6–0.7) beat absolute ones; zero-shot transfer to unseen languages incl. Arabic.
* **DCLM** (Li et al., 2024, [arXiv:2406.11794](https://arxiv.org/abs/2406.11794)): "model-based filtering is key"; fastText classifier is a cheap CPU option.
* **SmolLM2** (Ben Allal et al., 2025, [arXiv:2502.02737](https://arxiv.org/abs/2502.02737)): **small models are more sensitive to noisy data**; keep repetition ≤ 4–5 epochs; save the best data for the decay.
* **Annealing**: *Does your data spark joy?* (Blakeney et al., 2024, [arXiv:2406.03476](https://arxiv.org/abs/2406.03476)): upsample high-quality data in the last 10–20%; **OLMo 2** ([arXiv:2501.00656](https://arxiv.org/abs/2501.00656)): mid-training with LR→0, **souping** of several anneals, no WD on embeddings, z-loss.
* **Synthetic / translated data**: **TinyStories** (Eldan & Li, 2023, [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)): tiny models become coherent on simple stories; Urdu MT version `codewithdark/tinystories-urdu` (quality UNVERIFIED). **TransWeb-Edu** ([arXiv:2410.23956](https://arxiv.org/abs/2410.23956)): translated FineWeb-Edu matches much larger models. **Translationese for Indic LMs** ([arXiv:2403.13638](https://arxiv.org/abs/2403.13638)): translated data costs only ~1–2% vs clean.
* **UrduLM** ([arXiv:2601.17664](https://arxiv.org/abs/2601.17664)): 33 GB, 12L×768, 32k BPE, 3 epochs on 4×V100 fp32 (~66 h); no gain past 3 epochs. **Our Muon/WSD/bf16 recipe should beat it on loss per FLOP.**

## 4. Small-model architecture

* **MobileLLM** (Liu et al., ICML 2024, [arXiv:2402.14905](https://arxiv.org/abs/2402.14905)): deep-and-thin beats wide at fixed params; tied embeddings save 11.8% params for −0.2 pts. (Fixed params, not fixed wall-clock.)
* **SmolLM2/3**, **Qwen3-0.6B**, **Gemma 3 270M**: all **tie** embeddings (on-device size targets); Gemma 270M is ~170M embedding + 100M transformer.
* Speedruns (loss per time) found **untied helps** when there is no parameter cap.
* **GQA** only saves inference KV cache → use MHA for training loss.
* ReLU² (Primer) vs SwiGLU: both fine; ReLU² is simpler and fast.

## 5. Evaluation

* **BPB = Σ NLL (nats) / (ln 2 × Σ UTF-8 bytes)**, on raw validation bytes; comparable across tokenizers. Per-token perplexity is not.
* Loss falls with more context; train at least at the evaluation context length. Sliding-window eval lowers bpb.
* Urdu benchmarks: **Belebele**, **UrduMMLU** (2026, [arXiv:2606.07167](https://arxiv.org/abs/2606.07167)), **UrduBench** (2026, [arXiv:2601.21000](https://arxiv.org/abs/2601.21000)), XNLI-ur. A 100–300M model will be near chance on most; useful signals are **val bpb** and **LLM-as-judge on generations**.

## 6. Practical: Windows + RTX 50-series

* **PyTorch 2.14.1** (Sep 2026); CUDA 13 wheels default since 2.12. Blackwell consumer GPUs need CUDA ≥ 12.8 builds.
* **FA3 is Hopper-only; FA4 doesn't run on sm_120** → use PyTorch **SDPA**.
* **Recommendation: WSL2 Ubuntu 24.04** with the Windows NVIDIA driver only; keep data on the WSL ext4 filesystem. Native Windows + `triton-windows` is a fallback for `torch.compile`.
* Memory: the **logits tensor is the killer** (8×1024 tokens × 50k vocab fp32 ≈ 1.6 GB plus grad) → **chunked/fused cross-entropy**; micro-batch 4–8 × 1024 with gradient accumulation; activation checkpointing if needed.
* Laptop hygiene: plugged in, performance mode, watch throttling, checkpoint every 30–60 min with resumable data position.

## 7. Recommended recipe (draft, to be validated by ablations)

* **Stack**: WSL2, PyTorch 2.14, `torch.compile`, bf16 autocast, SDPA, chunked CE, memmap uint16 loader, BOS/EOT-aligned batches.
* **Architecture (M)**: 14 × 896, 7 heads × 128, ReLU² 4×, RoPE, parameter-free RMSNorm, QK-norm, no biases, zero-init projections, softcap 15, untied embedding/head (tie if params are capped), vocab padded to 50,048, x0/residual lambdas, smear.
* **Optimizer**: Muon/NorMuon (lr 0.02, momentum 0.95, cautious WD) on hidden matrices; Adam (betas 0.8/0.95) on embeddings/head/scalars, no WD on embeddings.
* **Batch**: ~262k tokens/step via gradient accumulation.
* **Schedule (WSD)**: short warmup, constant to ~45%, **linear decay to ~0–5% over the last 55%**, EMA of weights during decay.
* **Budget**: S ~1.5–2B tokens (~15–20 h) or M ~2–2.5B tokens (~27–35 h). Spend 10–15% on short ablations with full decay, compared on **val bpb at the end**.
* **Data**: full cleaned corpus in the stable phase (mild FineWeb-2 rehydration ≤ 2–3×), then upweight the top-quality bucket (Wikipedia, curated news, books, model-scored top 20%) plus 5–15% translated educational text / stories during the decay. ≤ 4 epochs per bucket.

## 8. Highest-leverage items, ranked

1. More clean, deduplicated, val-decontaminated Urdu tokens (FineWeb-2 + our sources).
2. Right model size for **measured** throughput.
3. Muon/NorMuon on matrices + Adam on embeddings/head.
4. WSD with a long linear decay to ~0, plus EMA.
5. Annealing on the best data during the decay (optionally souping).
6. The speedrun architecture (QK-norm, ReLU², zero-init, softcap, untied head, skips).
7. Throughput engineering (WSL2, compile, bf16, SDPA, chunked CE, no GPU idle).
8. Moderate, percentile-based model quality filtering (keep ~50–70%).
9. Disciplined ablations on small proxies, judged at the end of decay in bpb.
10. Evaluation fit: train at the judged context; good decoding settings for generation.
