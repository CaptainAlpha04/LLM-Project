## Abstract

We adapt Qwen2.5-0.5B, a 494M-parameter model trained mostly on English and Chinese, into a bilingual Urdu–English instruction assistant on a single 8 GB laptop GPU. The pipeline has two stages. First, full-parameter continual pre-training (CPT) on 150M tokens: 75% cleaned Urdu from our Assignment 1 corpus and 25% FineWeb-Edu English replay. Second, two epochs of ChatML supervised fine-tuning (SFT) on 123k bilingual instructions. CPT cuts held-out Urdu perplexity from 12.49 to 3.86, while English perplexity rises by 17%. Graded by a Qwen3-8B judge on 64 prompts, the final model scores 7.34 out of 10, against 4.20 for Qwen2.5-0.5B-Instruct and 6.67 for Qwen2.5-3B-Instruct, a model six times larger. On Urdu prompts alone the gap is wider: 6.75 against 4.09 for the 3B model. English→Urdu translation chrF++ rises from 9.5 for the official 0.5B chat model to 37.7, against 21.6 for the 3B model. Two ablations answer the brief's research questions. A mix sweep (Q1) shows that more Urdu monotonically lowers Urdu perplexity and raises English perplexity, with the steepest English cost above 90% Urdu. CPT→SFT beats SFT-only on Urdu generation (Q2) but loses 4–8 points on English knowledge benchmarks. We report the cost of every stage (26 GPU-hours, about 2 kWh) and show that the model runs at reading speed on a laptop CPU in under 2 GB of memory, making it a practical candidate for on-device Urdu assistants.

**Code:** [github.com/CaptainAlpha04/LLM-Project](https://github.com/CaptainAlpha04/LLM-Project). **Model:** [CaptainAlpha04/qwen2.5-0.5b-urdu-chat](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-chat) on the Hugging Face Hub.

## 1. Introduction

Urdu has more than 230 million speakers, but it is a small share of the web text that open models are trained on. Small open models, the kind that can run on a phone, are the most affected. Qwen2.5-0.5B-Instruct answers most Urdu questions in broken Urdu, in English, or in a loop of repeated words, and scores 1.4 out of 10 on our Urdu judge prompts. The same model is fluent in English (7.0 out of 10).

The usual recipe for adding a language to a pretrained model is continual pre-training on that language followed by instruction tuning [2, 3, 21, 22]. Two questions remain open at this scale, and the semester brief asks both:

- **Q1.** Does more Urdu in the CPT mix improve Urdu at the expense of English, and where is the balance?
- **Q2.** Does the two-stage pipeline (CPT→SFT) beat instruction tuning alone (SFT-only) on the same data?

Our contributions are:

1. A reproducible two-stage pipeline that trains all 494M parameters on one 8 GB consumer GPU. It uses pure-bf16 training with stochastic rounding, 8-bit AdamW and a fused loss kernel, and survives laptop shutdowns through 15-minute checkpoints (Section 4).
2. A controlled answer to Q1 from five CPT mixes, each trained on 20M tokens, and to Q2 from two SFT runs that differ only in their starting weights (Section 6).
3. A broad evaluation: perplexity, four multiple-choice benchmarks in both languages, translation, summarization, math, and an LLM judge. It compares against the base model, the official 0.5B chat model, and the 1.5B and 3B chat models (Section 6).
4. An on-device analysis covering memory, speed and a deployment path (Section 7), together with released weights ([CaptainAlpha04/qwen2.5-0.5b-urdu-chat](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-chat)), the full code ([github.com/CaptainAlpha04/LLM-Project](https://github.com/CaptainAlpha04/LLM-Project)) and a live demo (Appendix A).

## 2. Related work

**Continual pre-training for new languages.** Further pre-training on in-domain text reliably improves a model on that domain [2]. For new languages the main risk is catastrophic forgetting [4]. Ibrahim et al. [3] show that mixing in a small share of the original pre-training data (replay) and re-warming the learning rate recovers most of the lost ability at a fraction of the cost of training from scratch. Chinese LLaMA [21] and work on adapting models to Hungarian and Thai [22] use the same recipe. We follow it with an explicit English replay buffer, and we measure the forgetting it is meant to prevent.

**Learning-rate schedules.** The warmup–stable–decay (WSD) schedule [16, 17] holds the learning rate constant and decays it only at the end. That suits CPT, where the total budget may change and the decay phase recovers much of the loss. We use WSD for CPT and cosine decay for SFT.

**Instruction tuning for small models.** Supervised fine-tuning on instruction–response pairs turns a pretrained model into an assistant [5]. SmolLM2 [14] showed that small models benefit from data written for their capacity, so our English portion comes from its SmolTalk mixture. For Urdu we use Urdu-Instruct (Alif) [23], the human-written Aya dataset [13], translated Alpaca and XL-Sum [12].

**Evaluation.** We use Belebele [7], which asks the same reading-comprehension questions in 122 languages. English knowledge is measured with MMLU [8], taken from the parallel Global-MMLU release [9], and Urdu knowledge with UrduMMLU, native Urdu exam questions [24]. We also report GSM8K math [10], chrF++ [11] on FLORES-200 [19], and XL-Sum Urdu [12]. For open-ended answers we follow the LLM-as-a-judge protocol [6], which agrees with human preferences about 80% of the time on English chat. Section 8 shows that it is much less reliable on Urdu facts.

## 3. Data

### 3.1 Continual pre-training corpus

The Urdu pool comes from the 23.4 GB corpus we cleaned and deduplicated in Assignment 1, restricted to its *train* split. The A1 *validation* split is the held-out Urdu perplexity set, so no evaluation document is seen during training. We selected documents by quality rather than at random:

- every curated document: our news crawl, Makhzan, Wikisource, Wikibooks and Wikiquote;
- Urdu Wikipedia articles of 1,500 bytes or more, which drops templated stubs;
- FineWeb-2 pages [15], ranked best first by the FineWeb-Edu educational-quality score of their English translation [15], until the budget was met.

The English replay pool is FineWeb-Edu [15]. Both pools are tokenized with the unchanged Qwen2.5 tokenizer, so every model in this paper shares one vocabulary and token-level perplexities are directly comparable.

| Pool | Documents | Qwen tokens | Bytes per token | Used in CPT |
|---|---:|---:|---:|---:|
| Urdu (curated, Wikipedia, FineWeb-2 by quality) | 111,974 | 235.0M | 2.68 | 112.5M (75%) |
| English replay (FineWeb-Edu) | 70,000 | 73.4M | 4.64 | 37.5M (25%) |

The Qwen tokenizer packs 2.68 bytes into an Urdu token against 4.64 for English. Since an Urdu letter takes two bytes, that is about 1.3 Urdu letters per token, so Urdu text costs about three times as many tokens per character. The Assignment 1 tokenizer would have been far more efficient, but replacing the vocabulary would discard the pretrained embeddings and is out of scope for a 0.5B adaptation.

### 3.2 Instruction data

The SFT set has 123,309 training and 1,000 validation conversations in ChatML. Urdu text receives the same normalization as the CPT corpus. Language consistency is taught by construction: every response is in the language of the request unless the request asks for the other language. We kept English math and code from SmolTalk [14] so that the model stays general rather than becoming an Urdu-only translator.

![Figure 1: Token mix of continual pre-training (top) and example mix of supervised fine-tuning (bottom).](results/figures/paper/data_mix.png)

| SFT source | Language | Examples | Licence |
|---|---|---:|---|
| Urdu-Instruct (Alif) [23] | ur | 51,280 | CC BY-SA 4.0 |
| Alpaca, machine-translated to Urdu | ur | 9,930 | CC BY-NC 4.0 |
| XL-Sum Urdu, train split [12] | ur | 3,971 | CC BY-NC-SA 4.0 |
| Aya dataset, Urdu rows [13] | ur | 610 | Apache 2.0 |
| FineTranslations, both directions | ur↔en | 9,924 | ODC-By |
| Alpaca, "answer in the other language" | ur↔en | 3,975 | CC BY-NC 4.0 |
| SmolTalk: chat, rewrite, summarize, constraints, system prompts [14] | en | 31,724 | Apache 2.0 |
| SmolTalk: MetaMathQA, NuminaMath CoT, self-OSS-instruct [14] | en | 11,895 | Apache 2.0 |

No evaluation source enters training. FLORES and Belebele passages, the XL-Sum *test* split and the held-out FineWeb-Edu file are used only for evaluation.

## 4. Method

### 4.1 Model and training system

We start from Qwen2.5-0.5B [1]: 24 layers, hidden size 896, 14 query heads sharing 2 key–value heads, tied embeddings, and a 151,936-token vocabulary. All parameters are trained in both stages; we use no adapters.

Fitting full-parameter training into 8 GB took four choices. Hugging Face's Trainer reserved enough extra memory to spill into shared system RAM on Windows, which made it about 12× slower, so we wrote a lean training loop.

1. **Pure-bf16 weights and gradients with 8-bit AdamW** [18] and bf16 stochastic rounding, so updates stay unbiased without fp32 master weights. This saves about 2 GB and doubles the micro-batch.
2. **A fused linear and cross-entropy kernel** (Liger [20]). It computes the loss in chunks and never materializes the 2048 × 151,936 logit tensor (1.2 GB in fp32).
3. **Activation checkpointing** [25].
4. **Fault tolerance.** Checkpoints are written atomically every 15 minutes, and the loop retries a step by splitting the batch if it runs out of GPU memory. Training survived three overnight shutdowns and one out-of-memory crash with at most 15 minutes lost each time.

Throughput was 5.0–5.4k tokens per second at 75 W average GPU power, with 5.1–7.4 GiB peak memory.

### 4.2 Stage 1: continual pre-training

Training sequences are 2048-token windows from the packed streams. Each window is drawn from the Urdu stream with probability equal to the Urdu share, so the mix ratio is exact and every run sees the same Urdu documents in the same order. Each step processes 65,536 tokens (micro-batch 8 × 2048 × 4 accumulation steps). The 150M-token main run takes 2,288 steps with a WSD schedule: 3% warmup, a constant peak learning rate, and linear decay to zero over the last 25%. AdamW uses β = (0.9, 0.95), weight decay 0.1 on matrices only, and gradient clipping at 1.0.

The peak learning rate came from a 6M-token sweep over {5e-5, 1e-4, 2e-4}. The higher rates lowered Urdu loss slightly faster, but at 5e-5 English loss rose least (Figure 11), so we chose 5e-5.

### 4.3 Stage 2: supervised fine-tuning

We use Qwen's own ChatML template, identical to Qwen2.5-0.5B-Instruct, so baselines and our models receive byte-identical prompts. The loss covers only assistant tokens, including each turn's closing `<|im_end|>` so that the model learns when to stop. Conversations of up to 2048 tokens are grouped by length into micro-batches of at most 16,384 padded tokens, with 4 accumulation steps per update. Training runs for 2 epochs (1,688 steps) at a peak learning rate of 3e-5 with cosine decay to 10%. The two SFT runs share the data, order and hyperparameters and differ only in their starting weights:

- **CPT→SFT** starts from the CPT checkpoint;
- **SFT-only** starts from the original Qwen2.5-0.5B.

## 5. Experimental setup

**Models.** We compare our CPT-only, CPT→SFT and SFT-only models against Qwen2.5-0.5B (base), Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct [1]. The two larger models test whether a targeted 0.5B model can match general models 3× and 6× its size.

**Perplexity.** Measured on 614,400 tokens of held-out Urdu (the A1 validation split) and 614,400 tokens of held-out English (FineWeb-Edu), in 2048-token windows.

**Multiple choice.** Belebele in English and Urdu [7] (897 questions each), MMLU-en from Global-MMLU [9] and UrduMMLU [24], each a stratified 1,500-question sample. We use 3-shot prompts and pick the answer letter with the highest log-likelihood. All models get the same raw-text prompt, so differences come from the weights.

**Generation.** All generations use greedy decoding with Qwen's ChatML template:

- **Translation:** 150 FLORES passages in each direction, scored with chrF++ [11].
- **Summarization:** 150 XL-Sum Urdu test articles, scored with chrF++.
- **Math:** 250 GSM8K problems [10], scored by exact-match accuracy.
- **Language consistency:** the share of answers written in the expected script.

**LLM judge.** Qwen3-8B, running locally in LM Studio, grades every answer to 64 fixed prompts from 1 to 10 for helpfulness, fluency, language and overall quality, one answer at a time and without model names [6]. The prompts are 16 Urdu and 16 English questions (hand-written: facts, explanations, reasoning, advice), 16 summaries (8 per language) and 16 translations (8 per direction).

## 6. Results

### 6.1 Main results

| Model | PPL ur ↓ | PPL en ↓ | Belebele ur | UrduMMLU | Belebele en | MMLU en | GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 12.49 | 14.14 | 30.1 | 31.2 | 56.6 | 45.6 | 27.2 |
| Qwen2.5-0.5B-Instruct | 13.22 | 14.86 | 30.5 | 27.2 | 58.4 | 46.5 | 46.4 |
| Ours: CPT only | **3.86** | 16.53 | 33.3 | 32.2 | 45.4 | 39.6 | – |
| **Ours: CPT→SFT** | 4.19 | 20.13 | 33.8 | 32.4 | 48.4 | 40.6 | 29.6 |
| Ours: SFT only | 5.82 | 18.22 | 37.2 | 33.5 | 56.1 | 45.4 | 40.4 |
| Qwen2.5-1.5B-Instruct | – | – | 45.5 | 27.8 | 81.9 | 60.7 | 74.8 |
| Qwen2.5-3B-Instruct | – | – | **58.4** | **39.7** | **90.5** | **66.4** | **86.8** |

*Table 1. Perplexity (lower is better) and accuracy in %. Perplexity is shown only for models that share the 0.5B tokenizer and size.*

| Model | chrF++ en→ur | chrF++ ur→en | chrF++ summary ur | Same-language answers | Judge overall |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 4.3 | 19.8 | 16.5 | 76.6% | 2.58 |
| Qwen2.5-0.5B-Instruct | 9.5 | 26.5 | 27.2 | 98.4% | 4.20 |
| **Ours: CPT→SFT** | **37.7** | **50.0** | 28.6 | 96.9% | **7.34** |
| Ours: SFT only | 35.3 | 47.1 | 26.2 | 96.9% | 7.06 |
| Qwen2.5-1.5B-Instruct | 11.3 | 37.9 | 27.8 | 93.8% | 5.58 |
| Qwen2.5-3B-Instruct | 21.6 | 46.7 | **28.9** | 100.0% | 6.67 |

*Table 2. Generation quality.*

Two patterns run through both tables. On tasks that require *producing* Urdu (translation, summaries, open answers), our 0.5B models beat every Qwen model up to 3B. On tasks that require *knowledge and reasoning* (MMLU, Belebele, GSM8K), size wins: the 3B model leads every column, and our CPT costs 5–8 points of English accuracy.

![Figure 2: LLM-judge scores on Urdu and English prompts. Our models lead on Urdu; the larger Qwen models lead on English.](results/figures/paper/judge_dumbbell.png)

![Figure 3: Urdu quality against model size. Grey points are the official Qwen chat models; our 0.5B models sit well above that line.](results/figures/paper/size_vs_urdu.png)

![Figure 4: Multiple-choice and math accuracy. The dashed line is chance for four options.](results/figures/paper/benchmarks.png)

### 6.2 Continual pre-training

Urdu perplexity falls fastest in the first 15M tokens and keeps improving through the decay phase (Figure 5). English perplexity rises steadily during the constant-rate phase, peaking at 17.3, and recovers to 16.35 during decay, which matches the role of the decay phase in WSD [16]. Gains are largest on curated text (11.75 → 3.14) and smallest on web text (13.00 → 4.01).

![Figure 5: Continual pre-training. Left: training loss (light: raw, dark: smoothed). Right: held-out perplexity; the shaded band is the learning-rate decay.](results/figures/paper/cpt_curves.png)

### 6.3 Q1: does more Urdu help Urdu at the expense of English?

Yes, and the trade-off is not linear. Each mix trains on the same 20M tokens (Figure 6, Table 3).

- **Urdu perplexity** keeps improving as the Urdu share grows, but most of the gain comes from the first 50%: 12.49 → 5.34. Going from 50% to 100% Urdu adds only 5.34 → 4.81.
- **English perplexity** rises gently up to 90% Urdu (+13%) and then jumps once replay is removed: 19.46 at 100%, a 38% rise.
- **Accuracy:** Urdu reading comprehension rises from 30.1 to 36.1, while English MMLU stays within 1 point, so 20M tokens is too little to damage English knowledge.

| Urdu share | PPL ur ↓ | PPL en ↓ | Belebele ur | UrduMMLU | Belebele en | MMLU en |
|---|---:|---:|---:|---:|---:|---:|
| 0% (base, no CPT) | 12.49 | 14.14 | 30.1 | 31.2 | 56.6 | 45.6 |
| 50% | 5.34 | 15.07 | 33.0 | 31.2 | 54.8 | 45.5 |
| 75% (chosen) | 5.03 | 15.43 | 32.3 | 30.3 | 54.6 | 45.7 |
| 90% | 4.90 | 15.95 | 34.6 | 31.3 | 54.8 | 44.8 |
| 100% | 4.81 | 19.46 | 36.1 | 32.6 | 55.0 | 44.8 |

*Table 3. Q1 ablation, 20M CPT tokens per mix.*

We chose 75% Urdu for the main run because it keeps 97% of the Urdu perplexity gain of 100% Urdu, while its English perplexity rise is about a quarter as large (+9% against +38%). The 150M-token main run then shows that forgetting grows with training length even with replay: English MMLU fell 6 points, against 0 at 20M tokens. With a larger budget, the English share should rise with the token count.

![Figure 6: Q1 ablation. More Urdu lowers Urdu perplexity and raises English perplexity, most sharply without any replay.](results/figures/paper/ablation_mix.png)

### 6.4 Q2: does CPT→SFT beat SFT-only?

On the target task, yes. CPT→SFT has lower SFT validation loss at every checkpoint (0.943 against 0.956, Figure 7) and lower Urdu perplexity (4.19 against 5.82). It translates better in both directions (+2.4 and +2.9 chrF++), summarizes Urdu better (+2.4), and scores higher with the judge on Urdu prompts (6.75 against 5.75) and on translation (6.31 against 5.88).

SFT-only wins on knowledge and English: Belebele-ur +3.4, English MMLU +4.8, GSM8K +10.8, and judge score on English prompts 8.38 against 7.94. The CPT stage bought Urdu fluency with some English knowledge and math. SFT alone does not restore it, because the SFT data teaches format rather than facts.

The pipeline to choose depends on the use. For an Urdu assistant whose main job is fluent Urdu, CPT→SFT is better. For a general assistant that sometimes speaks Urdu, SFT-only is the cheaper and safer choice.

![Figure 7: SFT from the CPT model (blue) and from the base model (orange). The step near 850 is the start of the second epoch.](results/figures/paper/sft_curves.png)

![Figure 8: Judge score by task type.](results/figures/paper/judge_tasks.png)

## 7. On-device deployment

A 0.5B model is small enough to run where Urdu speakers are: on phones and low-cost laptops, offline, without sending text to a server. We measured the released model at batch size 1 with plain PyTorch, without any inference engine or quantization (Figure 9).

| Setting | Memory | First token | Decode speed |
|---|---:|---:|---:|
| Weights on disk (bf16 safetensors) | 942 MB | – | – |
| Laptop CPU (Intel i9-14900HX), bf16, 8 threads | 1.8 GB RSS | 0.96 s | 27 tok/s |
| Laptop CPU, fp32, 8 threads | 2.7 GB RSS | 0.24 s | 22 tok/s |
| Laptop GPU (RTX 5070), bf16 | 0.99 GB VRAM | 0.02 s | 70 tok/s |

Even this unoptimized setup decodes three times faster than reading speed on a CPU. The architecture is also cheap to run at long context. Grouped-query attention with 2 key–value heads needs only 12 KB of fp16 KV cache per token, so a 4,096-token conversation adds 48 MB.

The deployment path for phones uses standard tooling. Converting the checkpoint to GGUF with llama.cpp's converter [26] and quantizing to 8-bit (Q8_0) or 4-bit (Q4_K_M) should shrink it to roughly 0.5 GB or 0.4 GB. That is an estimate from bits per weight; we have not converted the model yet. A file of that size runs in llama.cpp on Android and iOS, in LM Studio or Ollama on laptops, and in MLC-LLM. AWQ or GPTQ [27, 28] are alternatives for GPU and NPU runtimes.

Quantization costs little quality at 8 bits but can hurt a low-resource language more than English at 4 bits, so Urdu perplexity should be re-measured after quantizing. The model inherits Qwen's ChatML template, so any runtime that supports Qwen2.5-Instruct runs it unchanged.

![Figure 9: Single-user decode speed of the chat model with PyTorch eager, before any quantization.](results/figures/paper/device_speed.png)

## 8. Failure analysis

**The judge rewards fluent Urdu more than correct Urdu.** Asked who wrote Pakistan's national anthem and when it was first broadcast, our model answered fluently that میر ظفراللہ خان wrote it and that it was first broadcast in 1970. The judge gave this a 10. The correct answer is Hafeez Jalandhari, with the full anthem first broadcast in August 1954. The 3B model's answer was garbled and received a 5. Qwen3-8B can check facts much better in English than in Urdu, so the Urdu judge scores mostly measure fluency, instruction following and language. The absolute Urdu scores therefore overstate factual quality, and our models' factual accuracy is closer to what UrduMMLU and Belebele-ur show: modest, and below the 3B model.

**Hallucination and weak reasoning.** The lowest-scored answers of our model are a summary that invents a minister and a policy, a syllogism answered with a confident but wrong argument, and a list of water-safety tips that contradicts itself. A 0.5B model has little world knowledge, and Urdu CPT spent part of that capacity on language rather than facts. GSM8K stays at 29.6%, close to the base model's 27.2%, because the CPT stage partly erased the math ability that Qwen's own instruction tuning had added.

**Larger general models fail differently.** On Urdu, the 1.5B and 3B chat models mostly fail by *form* rather than by fact. They mix in Hindi or Persian vocabulary, reply in English, or loop on one word. One 3B answer repeats کاؤنٹر until the length limit. Targeted adaptation removes these failure modes almost entirely: 96.9% of our answers stay in the requested language, and the judge's language score is 9.4 out of 10.

**English cost.** The SFT-only model keeps base-level English, while CPT→SFT loses 8 points on Belebele-en. A larger English replay share, or a short final SFT phase with more English, are the obvious fixes.

## 9. Limitations and ethics

- **Judge reliability.** The judge is a single 8B model on 64 prompts. Differences under about 0.3 points, such as CPT→SFT against SFT-only overall, are within noise, and Section 8 shows that the judge misses Urdu factual errors. A human evaluation by native speakers would make these results much stronger.
- **Sample sizes.** GSM8K uses 250 problems and the generation sets 150 items each.
- **Compute.** Our compute was one laptop over four days, so we ran each configuration once without seeds and trained the main CPT model on 150M tokens, a fraction of the Urdu we have.
- **Factual reliability.** The model hallucinates, especially about names and dates, and should not be used for medical, legal or religious advice.
- **Biases.** Our Urdu web data reflects the biases of Pakistani and Indian news and web writing. The SFT data is partly machine-translated or written by GPT-4o and inherits their biases.
- **Licences.** We publish model weights, not training text. Some SFT sources carry non-commercial licences, so the released weights are for research use.

## 10. Conclusion

Continual pre-training on 150M tokens with a 25% English replay buffer, followed by bilingual instruction tuning, turns Qwen2.5-0.5B into a usable Urdu assistant. It is better than Qwen's 3B chat model at producing Urdu: translation chrF++ 37.7 against 21.6, and a judge score on Urdu prompts of 6.75 against 4.09. It remains far behind the 3B model on knowledge and math. The Q1 ablation shows that the first 50% of Urdu provides most of the benefit and that removing replay is what damages English. The Q2 comparison shows that CPT is worth its cost when fluent Urdu is the goal, but not when general knowledge matters most. Because the model needs under 2 GB of memory and runs at reading speed on a CPU without optimization, the natural next step is quantized on-device deployment, together with a larger Urdu CPT budget, a larger English replay share, and human evaluation.

## References

1. Qwen Team (2024). [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).
2. Gururangan et al. (2020). [Don't Stop Pretraining: Adapt Language Models to Domains and Tasks](https://arxiv.org/abs/2004.10964). ACL.
3. Ibrahim et al. (2024). [Simple and Scalable Strategies to Continually Pre-train Large Language Models](https://arxiv.org/abs/2403.08763). TMLR.
4. Kirkpatrick et al. (2017). [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796). PNAS.
5. Ouyang et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS.
6. Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS.
7. Bandarkar et al. (2024). [The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants](https://arxiv.org/abs/2308.16884). ACL.
8. Hendrycks et al. (2021). [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300). ICLR.
9. Singh et al. (2025). [Global MMLU: Understanding and Addressing Cultural and Linguistic Biases in Multilingual Evaluation](https://arxiv.org/abs/2412.03304). ACL.
10. Cobbe et al. (2021). [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168).
11. Popović (2017). [chrF++: words helping character n-grams](https://aclanthology.org/W17-4770/). WMT.
12. Hasan et al. (2021). [XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages](https://arxiv.org/abs/2106.13822). Findings of ACL.
13. Singh et al. (2024). [Aya Dataset: An Open-Access Collection for Multilingual Instruction Tuning](https://arxiv.org/abs/2402.06619). ACL.
14. Allal et al. (2025). [SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model](https://arxiv.org/abs/2502.02737).
15. Penedo et al. (2024). [The FineWeb Datasets](https://arxiv.org/abs/2406.17557); Penedo et al. (2025). [FineWeb2: One Pipeline to Scale Them All](https://arxiv.org/abs/2506.20920).
16. Hu et al. (2024). [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395).
17. Hägele et al. (2024). [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392). NeurIPS.
18. Dettmers et al. (2022). [8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861). ICLR.
19. NLLB Team (2022). [No Language Left Behind: Scaling Human-Centered Machine Translation](https://arxiv.org/abs/2207.04672).
20. Hsu et al. (2024). [Liger Kernel: Efficient Triton Kernels for LLM Training](https://arxiv.org/abs/2410.10989).
21. Cui, Yang and Yao (2023). [Efficient and Effective Text Encoding for Chinese LLaMA and Alpaca](https://arxiv.org/abs/2304.08177).
22. Csaki et al. (2023). [Efficiently Adapting Pretrained Language Models to New Languages](https://arxiv.org/abs/2311.05741).
23. Traversaal.ai (2025). [Urdu-Instruct (Alif) instruction dataset](https://huggingface.co/datasets/large-traversaal/urdu-instruct). Hugging Face.
24. MBZUAI (2025). [UrduMMLU benchmark](https://huggingface.co/datasets/MBZUAI/UrduMMLU). Hugging Face.
25. Chen et al. (2016). [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174).
26. Gerganov et al. (2023–2026). [llama.cpp and the GGUF format](https://github.com/ggml-org/llama.cpp). GitHub.
27. Lin et al. (2024). [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978). MLSys.
28. Frantar et al. (2023). [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323). ICLR.

## Appendix A: Reproducibility and deliverables

**Weights.** Both models are on the Hugging Face Hub: [CaptainAlpha04/qwen2.5-0.5b-urdu-chat](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-chat) (CPT→SFT, the assistant) and [CaptainAlpha04/qwen2.5-0.5b-urdu-cpt](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-cpt) (CPT only, a base model for further fine-tuning). Each model card links back to the code.

**Code.** Everything is in the `sp/` package of the project repository, [github.com/CaptainAlpha04/LLM-Project](https://github.com/CaptainAlpha04/LLM-Project). The `scripts/sp_queue.sh` script runs the whole pipeline end to end and resumes after any interruption:

```
python -m sp.data.download && python -m sp.data.build_cpt all && python -m sp.data.build_sft
python -m sp.train_cpt --name cpt_main --urdu-frac 0.75 --tokens 150e6 --lr 5e-5
python -m sp.train_sft --name sft_cpt  --init checkpoints/cpt_main/final
python -m sp.train_sft --name sft_base --init Qwen/Qwen2.5-0.5B
python -m sp.eval.ppl / sp.eval.mcq / sp.eval.generate / sp.eval.judge
python -m sp.aggregate && python -m sp.report_figs
python -m sp.demo.app --model CaptainAlpha04/qwen2.5-0.5b-urdu-chat
```

**Demo.** A Gradio chat app (`sp/demo/app.py`) streams answers, renders Urdu right to left and can show a second model side by side.

**Compute.** All work ran on one laptop: an RTX 5070 Laptop GPU (8 GB), an Intel Core i9-14900HX and 32 GB RAM, under Windows 11, PyTorch 2.14 and Transformers 5.27. The GPU monitor sampled 30.9 wall-clock hours of GPU stages using 2.0 kWh. Time while the laptop slept is excluded.

| Run | Steps | Tokens | Train time | Throughput | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| LR sweep (3 runs) | 3 × 91 | 3 × 6M | 0.98 h | 5.1k tok/s | 6.5 GiB |
| Mix ablations (4 runs) | 4 × 305 | 4 × 20M | 4.29 h | 5.0–5.3k tok/s | 6.5–6.7 GiB |
| CPT main | 2,288 | 150M | 8.15 h | 5.1k tok/s | 5.1 GiB |
| SFT only | 1,688 | 2 epochs | 5.93 h | 5.4k tok/s | 7.4 GiB |
| CPT→SFT | 1,688 | 2 epochs | 5.98 h | 5.1k tok/s | 6.8 GiB |

![Figure 10: GPU-busy hours per stage.](results/figures/paper/compute.png)

![Figure 11: Learning-rate sweep on 6M tokens.](results/figures/paper/lr_sweep.png)
