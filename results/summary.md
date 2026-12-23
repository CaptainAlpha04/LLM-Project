### Perplexity and multiple-choice accuracy

| Model | PPL ur ↓ | PPL en ↓ | Belebele ur | Belebele en | UrduMMLU | MMLU en |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 12.49 | 14.14 | 30.1 | 56.6 | 31.2 | 45.6 |
| Qwen2.5-0.5B-Instruct | 13.22 | 14.86 | 30.5 | 58.4 | 27.2 | 46.5 |
| Ours: CPT only | 3.86 | 16.53 | 33.3 | 45.4 | 32.2 | 39.6 |
| Ours: CPT → SFT | 4.19 | 20.13 | 33.8 | 48.4 | 32.4 | 40.6 |
| Ablation: SFT only (no CPT) | 5.82 | 18.22 | 37.2 | 56.1 | 33.5 | 45.4 |
| Qwen2.5-1.5B-Instruct | – | – | 45.5 | 81.9 | 27.8 | 60.7 |
| Qwen2.5-3B-Instruct | – | – | 58.4 | 90.5 | 39.7 | 66.4 |

### Generation tasks (chat template, greedy)

| Model | chrF++ en→ur | chrF++ ur→en | chrF++ XL-Sum ur | GSM8K | Lang. consistency (judge set) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 4.3 | 19.8 | 16.5 | 27.2 | 76.6 |
| Qwen2.5-0.5B-Instruct | 9.5 | 26.5 | 27.2 | 46.4 | 98.4 |
| Ours: CPT → SFT | 37.7 | 50.0 | 28.6 | 29.6 | 96.9 |
| Ablation: SFT only (no CPT) | 35.3 | 47.1 | 26.2 | 40.4 | 96.9 |
| Qwen2.5-1.5B-Instruct | 11.3 | 37.9 | 27.8 | 74.8 | 93.8 |
| Qwen2.5-3B-Instruct | 21.6 | 46.7 | 28.9 | 86.8 | 100.0 |

### LLM-as-a-judge (qwen_qwen3-8b, 1–10, 64 prompts)

| Model | Overall | Helpful | Fluency | Language | QA | Summ. | Transl. | Urdu prompts | English prompts |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 2.58 | 2.31 | 4.02 | 6.11 | 3.03 | 3.19 | 1.06 | 1.06 | 4.09 |
| Qwen2.5-0.5B-Instruct | 4.20 | 3.91 | 5.73 | 7.58 | 4.94 | 5.62 | 1.31 | 1.38 | 7.03 |
| Ours: CPT → SFT | 7.34 | 6.47 | 8.36 | 9.44 | 7.88 | 7.31 | 6.31 | 6.75 | 7.94 |
| Ablation: SFT only (no CPT) | 7.06 | 6.19 | 8.28 | 9.45 | 7.72 | 6.94 | 5.88 | 5.75 | 8.38 |
| Qwen2.5-1.5B-Instruct | 5.58 | 5.19 | 6.70 | 8.62 | 5.69 | 7.56 | 3.38 | 2.50 | 8.66 |
| Qwen2.5-3B-Instruct | 6.67 | 6.14 | 7.31 | 8.80 | 6.84 | 7.94 | 5.06 | 4.09 | 9.25 |

### Q1 ablation: Urdu share of CPT tokens (20M tokens each)

| Urdu share | PPL ur ↓ | PPL en ↓ | Belebele ur | Belebele en | UrduMMLU | MMLU en |
|---|---|---|---|---|---|---|
| 0% (base, no CPT) | 12.49 | 14.14 | 30.1 | 56.6 | 31.2 | 45.6 |
| 50% | 5.34 | 15.07 | 33.0 | 54.8 | 31.2 | 45.5 |
| 75% | 5.03 | 15.43 | 32.3 | 54.6 | 30.3 | 45.7 |
| 90% | 4.90 | 15.95 | 34.6 | 54.8 | 31.3 | 44.8 |
| 100% | 4.81 | 19.46 | 36.1 | 55.0 | 32.6 | 44.8 |

### Compute (single RTX 5070 Laptop GPU, 8 GB)

| Run | Steps | Tokens (M) | Train time (h) | Throughput (tok/s) | Peak VRAM (GiB) |
|---|---|---|---|---|---|
| abl_ur0.5 | 305 | 20 | 1.06 | 5,227 | 6.5 |
| abl_ur0.75 | 305 | 20 | 1.10 | 5,030 | 6.7 |
| abl_ur0.9 | 305 | 20 | 1.09 | 5,094 | 6.5 |
| abl_ur1.0 | 305 | 20 | 1.04 | 5,342 | 6.5 |
| cpt_main | 2288 | 150 | 8.15 | 5,113 | 5.1 |
| sft_base | 1688 | – | 5.93 | 5,389 | 7.4 |
| sft_cpt | 1688 | – | 5.98 | 5,105 | 6.8 |
| sweep_lr1e-4 | 91 | 6 | 0.32 | 5,143 | 6.5 |
| sweep_lr2e-4 | 91 | 6 | 0.33 | 5,086 | 6.5 |
| sweep_lr5e-5 | 91 | 6 | 0.33 | 5,093 | 6.5 |

GPU telemetry, sampled every 15 s (gaps while the laptop was asleep or off are excluded):

| Stage | Wall time (h) | GPU-busy (h) | Avg power (W) | Energy (kWh) |
|---|---|---|---|---|
| gen:base | 0.71 | 0.06 | 33 | 0.02 |
| gen:instruct | 0.65 | 0.06 | 34 | 0.02 |
| gen:instruct_1.5b | 0.72 | 0.12 | 36 | 0.03 |
| gen:instruct_3b | 1.79 | 0.49 | 38 | 0.07 |
| gen:sft_base | 0.54 | 0.05 | 33 | 0.02 |
| gen:sft_cpt | 0.54 | 0.04 | 31 | 0.02 |
| judge | 0.72 | 0.49 | 37 | 0.03 |
| mcq:abl_ur0.75 | 0.04 | 0.03 | 64 | 0.00 |
| mcq:abl_ur0.9 | 0.05 | 0.03 | 60 | 0.00 |
| mcq:abl_ur1.0 | 0.05 | 0.03 | 62 | 0.00 |
| mcq:cpt_main | 0.05 | 0.04 | 51 | 0.00 |
| mcq:instruct_1.5b | 0.12 | 0.11 | 73 | 0.01 |
| mcq:instruct_3b | 0.75 | 0.72 | 49 | 0.04 |
| mcq:sft_base | 0.05 | 0.03 | 61 | 0.00 |
| mcq:sft_cpt | 0.04 | 0.03 | 72 | 0.00 |
| ppl:abl_ur0.75 | 0.03 | 0.01 | 40 | 0.00 |
| ppl:abl_ur0.9 | 0.03 | 0.02 | 52 | 0.00 |
| ppl:abl_ur1.0 | 0.03 | 0.02 | 52 | 0.00 |
| ppl:base | 0.03 | 0.02 | 52 | 0.00 |
| ppl:cpt_main | 0.03 | 0.02 | 47 | 0.00 |
| ppl:instruct | 0.02 | 0.02 | 58 | 0.00 |
| ppl:sft_base | 0.03 | 0.02 | 59 | 0.00 |
| ppl:sft_cpt | 0.03 | 0.03 | 48 | 0.00 |
| train:abl_ur0.75 | 0.76 | 0.67 | 72 | 0.06 |
| train:abl_ur0.9 | 1.11 | 1.01 | 71 | 0.08 |
| train:abl_ur1.0 | 1.06 | 1.00 | 75 | 0.08 |
| train:cpt_main | 8.23 | 7.62 | 75 | 0.62 |
| train:sft_base | 6.51 | 5.78 | 71 | 0.46 |
| train:sft_cpt | 6.22 | 5.54 | 72 | 0.45 |
| **Total** | 30.94 | | | 2.02 |
