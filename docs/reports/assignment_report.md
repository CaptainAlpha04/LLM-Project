**Code:** [github.com/CaptainAlpha04/LLM-Project](https://github.com/CaptainAlpha04/LLM-Project) · **Model:** [CaptainAlpha04/qwen2.5-0.5b-urdu-chat](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-chat) · **CPT checkpoint:** [CaptainAlpha04/qwen2.5-0.5b-urdu-cpt](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-cpt) · A longer research report with more figures accompanies this one.

## 1. Summary

We adapted Qwen2.5-0.5B [1] into a bilingual Urdu–English assistant in two stages, training all 494M parameters on one 8 GB laptop GPU (RTX 5070):

1. **Continual pre-training (CPT)** on 150M tokens: 75% Urdu from our Assignment 1 corpus and 25% English replay, which limits forgetting [2].
2. **Supervised fine-tuning (SFT)** in ChatML on 123,309 bilingual conversations.

| What the brief asked for | What we delivered |
|---|---|
| Urdu CPT corpus with a 20–30% English replay buffer | 235M-token Urdu pool from the A1 corpus; FineWeb-Edu replay at 25% |
| Bilingual SFT set | 123,309 chats: 53% Urdu, 11% translation, 36% English |
| CPT with loss curves | 2,288 steps, full-parameter; Urdu perplexity 12.49 → 3.86 |
| SFT in ChatML with language consistency | 1,688 steps; 96.9% of answers in the requested language |
| Perplexity before and after CPT | Section 5.1 |
| LLM judge on 50+ prompts (QA, summaries, translation) | 64 prompts, Qwen3-8B judge: 7.34/10 against 4.20 for Qwen2.5-0.5B-Instruct |
| Q1 (Urdu share) and Q2 (CPT→SFT against SFT-only) | Five CPT mixes and two matched SFT runs (Sections 5.3 and 5.4) |
| Code, Hub weights, live demo | GitHub repo, two Hub models, Gradio app (`sp/demo/app.py`) |

## 2. Data

**CPT corpus.** The Urdu pool is drawn from the *train* split of our cleaned, deduplicated and normalized Assignment 1 corpus. The A1 *validation* split is the held-out Urdu perplexity set, so no evaluation text is seen in training. We kept every curated document (news crawl, Makhzan, Wikisource, Wikibooks, Wikiquote) and Wikipedia articles of at least 1,500 bytes. We then added FineWeb-2 pages ranked best first by an educational-quality score until the budget was met. The English replay buffer is FineWeb-Edu.

| CPT pool | Documents | Qwen tokens | Used in CPT |
|---|---:|---:|---:|
| Urdu | 111,974 | 235.0M | 112.5M (75%) |
| English replay (FineWeb-Edu) | 70,000 | 73.4M | 37.5M (25%) |

**SFT set.** Every response is in the language of the request unless the request asks for the other language, which teaches language consistency. English math and code examples from SmolTalk [5] keep the model general.

| SFT source | Language | Examples |
|---|---|---:|
| Urdu-Instruct (Alif), Aya (Urdu), translated Alpaca, XL-Sum (train) | ur | 65,791 |
| FineTranslations and "answer in the other language" pairs | ur↔en | 13,899 |
| SmolTalk: chat, rewriting, summaries, constraints, system prompts | en | 31,724 |
| SmolTalk: MetaMathQA, NuminaMath, self-OSS-instruct (code) | en | 11,895 |
| **Total** (plus 1,000 held-out chats for validation) | | **123,309** |

## 3. Training setup and hyperparameters

Hugging Face's Trainer overflowed 8 GB on Windows and spilled into system RAM, which made it about 12× slower. We therefore wrote a lean training loop (`sp/loop.py`) on top of `transformers`, which trains all parameters. Pure-bf16 weights with 8-bit AdamW [8] and stochastic rounding replace fp32 master weights. A fused linear and cross-entropy kernel (Liger [7]) avoids the 1.2 GB logit tensor, and activation checkpointing saves the rest. Atomic checkpoints every 15 minutes let training survive three overnight shutdowns.

| | CPT | SFT |
|---|---|---|
| Initialization | Qwen2.5-0.5B (base) | CPT checkpoint, or base for the SFT-only arm |
| Sequence / batch | 2048 tokens; 65,536 tokens per step | conversations ≤ 2048 tokens; ≤ 65,536 padded tokens per step |
| Steps | 2,288 (150M tokens) | 1,688 (2 epochs) |
| Peak learning rate | 5e-5, chosen from {5e-5, 1e-4, 2e-4} | 3e-5 |
| Schedule | WSD [6]: 3% warmup, constant, linear decay over the last 25% | 3% warmup, cosine to 10% |
| Optimizer | AdamW 8-bit, β = (0.9, 0.95), weight decay 0.1, clipping 1.0 | same |
| Loss | all tokens | assistant tokens only, including `<|im_end|>` |
| Training time | 8.2 h at 5.1k tokens/s | 6.0 h per run |

![Figure 1: CPT training loss (left) and held-out perplexity (right). The shaded band is the learning-rate decay.](results/figures/paper/cpt_curves.png)

## 4. Evaluation setup

We compare against Qwen2.5-0.5B, Qwen2.5-0.5B-Instruct and, as stronger references, Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct. All chat models use the same ChatML prompt and greedy decoding.

- **Perplexity:** 614,400 held-out tokens each of Urdu (A1 validation split) and English (FineWeb-Edu).
- **LLM judge** [3]: Qwen3-8B grades each answer to 64 prompts from 1 to 10, without seeing model names. The prompts are 32 QA (half Urdu), 16 summaries and 16 translations.
- **Automatic metrics:** chrF++ [9] on 150 FLORES passages per translation direction and on 150 XL-Sum Urdu summaries.
- **Knowledge and math:** Belebele [4] (Urdu and English), MMLU-en, UrduMMLU and GSM8K, to measure forgetting.

## 5. Results

### 5.1 Main results

| Model | PPL ur ↓ | PPL en ↓ | Judge (ur / en) | chrF++ en→ur | chrF++ ur→en | Belebele ur | MMLU en | GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 12.49 | 14.14 | 1.1 / 4.1 | 4.3 | 19.8 | 30.1 | 45.6 | 27.2 |
| Qwen2.5-0.5B-Instruct | 13.22 | 14.86 | 1.4 / 7.0 | 9.5 | 26.5 | 30.5 | 46.5 | 46.4 |
| Ours: CPT only | **3.86** | 16.53 | – | – | – | 33.3 | 39.6 | – |
| **Ours: CPT→SFT** | 4.19 | 20.13 | **6.8** / 7.9 | **37.7** | **50.0** | 33.8 | 40.6 | 29.6 |
| Ours: SFT only | 5.82 | 18.22 | 5.8 / 8.4 | 35.3 | 47.1 | 37.2 | 45.4 | 40.4 |
| Qwen2.5-3B-Instruct | – | – | 4.1 / **9.2** | 21.6 | 46.7 | **58.4** | **66.4** | **86.8** |

CPT cut Urdu perplexity by a factor of 3.2. Our final model gives the best Urdu answers of all models tested, including the 3B model, which is six times larger. On knowledge and math, size wins, and CPT cost 5–8 points of English accuracy.

![Figure 2: Judge scores on Urdu and English prompts.](results/figures/paper/judge_dumbbell.png)

### 5.2 Qualitative results

Asked in Urdu for three sentences about Allama Iqbal, the model answers in fluent, well-formed Urdu (*علامہ اقبال ایک عظیم شاعر، فلسفی، مفکر اور سیاستدان تھے...*). Asked to translate "Education is the key to a better future", it produces a correct translation (*تعلیم ایک بہتر مستقبل کی کلید ہے۔*). Qwen2.5-0.5B-Instruct often answers Urdu prompts in English or broken Urdu, and the 3B model sometimes loops on one word until it hits the length limit.

### 5.3 Q1: does more Urdu improve Urdu at the expense of English?

We trained five CPT mixes on 20M tokens each, at the same learning rate and on the same documents in the same order.

| Urdu share | PPL ur ↓ | PPL en ↓ | Belebele ur | MMLU en |
|---|---:|---:|---:|---:|
| 0% (base) | 12.49 | 14.14 | 30.1 | 45.6 |
| 50% | 5.34 | 15.07 | 33.0 | 45.5 |
| **75% (chosen)** | 5.03 | 15.43 | 32.3 | 45.7 |
| 90% | 4.90 | 15.95 | 34.6 | 44.8 |
| 100% | 4.81 | 19.46 | 36.1 | 44.8 |

**Yes, but not linearly.** More Urdu always lowers Urdu perplexity, but the first 50% gives most of the gain. English perplexity rises gently up to 90% Urdu (+13%) and jumps by 38% once the replay is removed. We chose 75%: it keeps 97% of the Urdu perplexity gain of 100% Urdu with a quarter of the English cost.

At 20M tokens, English knowledge (MMLU) is unaffected. In the 150M-token main run it fell by 6 points, so forgetting grows with training length even with replay.

### 5.4 Q2: does CPT→SFT beat SFT-only?

The two SFT runs share data, order and hyperparameters and differ only in their starting weights. CPT→SFT reaches lower validation loss throughout (0.943 against 0.956, Figure 3). It is better on every Urdu generation measure:

- Urdu perplexity: 4.19 against 5.82.
- chrF++: +2.4 English→Urdu, +2.9 Urdu→English, +2.4 on summaries.
- Judge score on Urdu prompts: 6.75 against 5.75.

SFT-only is better at knowledge and English:

- Belebele-ur: +3.4.
- MMLU-en: +4.8.
- GSM8K: +10.8.
- Judge score on English prompts: 8.38 against 7.94.

**CPT→SFT wins for an Urdu-first assistant; SFT-only is safer for a general one.**

![Figure 3: SFT validation loss from the CPT checkpoint (blue) and from the base model (orange).](results/figures/paper/sft_curves.png)

## 6. Failure analysis

- **Hallucination.** Asked who wrote Pakistan's national anthem, the model fluently names the wrong person (میر ظفراللہ خان) and the wrong year (1970). The correct answer is Hafeez Jalandhari, with the anthem first broadcast in 1954. A 0.5B model has little world knowledge, and some summaries invent officials and policies.
- **The judge misses Urdu factual errors.** Qwen3-8B gave the wrong anthem answer 10 out of 10. The Urdu judge scores therefore measure fluency and instruction following more than truth; UrduMMLU and Belebele-ur are the better guide to factual accuracy.
- **Forgetting.** CPT lowered English MMLU from 45.6 to 40.6 and Belebele-en from 56.6 to 48.4, and math stayed near the base model's level (29.6% against 27.2%). A larger English share in long CPT runs would reduce this.
- **Code-switching.** This is rare in our model (96.9% of answers are in the right language) but common in the general Qwen models. The 1.5B model scores 2.5 out of 10 on Urdu prompts, mostly for mixed or English replies.

## 7. Conclusion

CPT with a 25% English replay buffer, followed by bilingual SFT, makes a 0.5B model a better Urdu assistant than Qwen's 3B chat model, at the cost of some English knowledge. The model runs at 27 tokens/s on a laptop CPU in 1.8 GB of memory, so it suits local, offline use. The full pipeline took 26 GPU-hours on one laptop.

## References

1. Qwen Team (2024). [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).
2. Ibrahim et al. (2024). [Simple and Scalable Strategies to Continually Pre-train Large Language Models](https://arxiv.org/abs/2403.08763). TMLR.
3. Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS.
4. Bandarkar et al. (2024). [The Belebele Benchmark](https://arxiv.org/abs/2308.16884). ACL.
5. Allal et al. (2025). [SmolLM2](https://arxiv.org/abs/2502.02737).
6. Hu et al. (2024). [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395).
7. Hsu et al. (2024). [Liger Kernel: Efficient Triton Kernels for LLM Training](https://arxiv.org/abs/2410.10989).
8. Dettmers et al. (2022). [8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861). ICLR.
9. Popović (2017). [chrF++: words helping character n-grams](https://aclanthology.org/W17-4770/). WMT.
