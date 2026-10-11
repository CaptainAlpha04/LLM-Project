# Research: Byte-level BPE for Urdu

> Compiled 2026-10-11 from a literature sweep (web search + primary sources) and small experiments.
> **[V-full]** paper body read · **[V-abs]** title/authors/abstract verified · **[V-code]** source code read · **[V-exp]** we ran the experiment · **UNVERIFIED** could not confirm.

## 0. Experiments we ran [V-exp]

How existing pre-tokenisation regexes split Urdu (number of pre-tokens):

| Input | GPT-2 regex | cl100k | o200k | **Ours** |
|---|---|---|---|---|
| `مُحَمَّد نے کِتاب پڑھی۔` (diacritics) | **13** (splits at every mark) | **10** | 5 | 5 |
| `نسٹ‌کو ... ہائی‌کورٹ` (ZWNJ compounds) | 7 | 5 | 5 | **3** (words whole) |

* GPT-2's `\p{L}+` and cl100k split at every diacritic (`\p{Mn}`); o200k includes `\p{M}`; **no OpenAI pattern keeps ZWNJ** (U+200C, category Cf) inside a word.
* Unicode facts that drive normalisation:
  * Diacritics U+064B–0652, U+0670 and hamza-above U+0654 are `Mn`; tatweel U+0640 is `Lm` (so GPT-2's `\p{L}` keeps it inside words but wastes bytes); ZWNJ/ZWJ/ZWSP/RLM are `Cf`.
  * NFC composes 06C1+0654 → ۂ, 06D2+0654 → ۓ, 0627+0653 → آ, 064A+0654 → ئ, 0648+0654 → ؤ, but **not** 0647+0654 or 06CC+0654. So Arabic heh must be mapped to heh goal **before** NFC, and ی+ٔ needs an explicit fix-up.
  * NFKC over U+FB50–FDFF / U+FE70–FEFF changes 731 code points; **16 expansions contain a space** (FC5E–FC63 shadda ligatures and FE70–FE7F isolated harakat gain a leading space), ﷺ (U+FDFA) expands to 18 chars with *Arabic* yeh/heh, and the heh presentation form FEEB becomes Arabic heh 0647. Never run full-string NFKC (it also rewrites `…`, `½`, `²`, full-width forms).
  * Urdu letters and digits are 2 UTF-8 bytes; ZWNJ and presentation forms are 3. For Urdu text, BPB ≈ BPC / 2.

## 1. Tokenisation for low-resource / Arabic-script languages

| Paper | Key findings | How we apply it |
|---|---|---|
| **How Good is Your Tokenizer?** Rust, Pfeiffer, Vulić, Ruder, Gurevych. ACL 2021. [arXiv:2012.15613](https://arxiv.org/abs/2012.15613) [V-abs] | Defines **fertility** (subwords/word) and **proportion of continued words**; a dedicated monolingual tokenizer matters about as much as data size. | Report both metrics on `test.txt` vs GPT-2, o200k. |
| **Language Model Tokenizers Introduce Unfairness Between Languages.** Petrov, La Malfa, Torr, Bibi. NeurIPS 2023. [arXiv:2305.15425](https://arxiv.org/abs/2305.15425) [V-abs] | Up to 15× token-count disparity for the same content; defines **tokenisation parity**. | Compute parity on FLORES-200 `urd_Arab` vs `eng_Latn`. |
| **Tokenizer Choice for LLM Training: Negligible or Crucial?** Ali et al. Findings NAACL 2024. [arXiv:2310.08754](https://arxiv.org/abs/2310.08754) [V-abs] | 24 models at 2.6B: tokenizer choice changes quality and cost; **fertility/parity alone do not reliably predict downstream**; English-centric tokenizers cost up to 68% extra compute on other languages. | Use fertility as a sanity check; let small-model BPB decide between variants. |
| **Unpacking Tokenization.** Goldman et al. Findings ACL 2024. [arXiv:2403.06265](https://arxiv.org/abs/2403.06265) [V-abs] | Compression correlates with downstream performance, **more strongly for small models**. | Our GPT is small → bytes/token on Urdu is a meaningful proxy. |
| **A Bit of a Problem: Measurement Disparities in Dataset Sizes Across Languages.** Arnett, Chang, Bergen. 2024. [arXiv:2403.00686](https://arxiv.org/abs/2403.00686) [V-abs] | "Byte premium": bytes needed for equivalent content per language. | Size the corpus in words, not just GB (Urdu ≈ 2 B/char). |
| **The Token Tax.** Lundin et al. 2025. [arXiv:2509.05486](https://arxiv.org/abs/2509.05486) [V-abs] | Higher fertility consistently predicts lower accuracy (AfriMMLU, 10 LLMs). | Supports a low-fertility, Urdu-specific vocabulary. |
| **Parity-Aware BPE.** Foroutan, Meister et al. ACL 2026. [arXiv:2508.04796](https://arxiv.org/abs/2508.04796) [V-abs] | Merges that favour the worst-compressed language; Gini −89%. | **Off-spec** (changes merge criterion); motivation only. |
| **UrduLM: A Resource-Efficient Monolingual Urdu LM.** Naqvi et al. (Habib Univ.). Jan 2026. [arXiv:2601.17664](https://arxiv.org/abs/2601.17664) [V-full] | Custom BPE with GPT-4 regex adapted to U+0600–06FF. Fertility on 500 words: **o200k 1.566, UrduLM-10k 1.206, UrduLM-32k 1.11 tokens/word**. 12L×768, ctx 1024, 33 GB, 3 epochs on 4×V100. | **Closest prior work and the baseline to beat.** |
| **DunbaaBERT.** Maab, Jamil, Schmitt. May 2026. [arXiv:2605.26935](https://arxiv.org/abs/2605.26935) [V-full] | Urdu RoBERTa on 17 GB with byte-BPE 32k/52k/96k; larger vocabs did not consistently help. | 50k is already generous for monolingual Urdu. |
| **Multilingual Tokenization through the Lens of Indian Languages.** Brahma et al. ACL 2026 Findings. [arXiv:2506.17789](https://arxiv.org/abs/2506.17789) [V-abs] | **Script-specific normalisation improves tokenisation quality.** | Justifies our explicit Urdu normaliser. |
| **Do Diacritics Matter?** Inoue, Alhafni, Habash, Baldwin. Findings EACL 2026. [ACL Anthology](https://aclanthology.org/2026.findings-eacl.22/) [V-abs] | LLMs are robust to **sparse natural diacritics**; full diacritisation hurts fragmentation and scores. | Keep diacritics, but never let them split words. |
| **AraToken.** Dec 2025. [arXiv:2512.18399](https://arxiv.org/abs/2512.18399) | Normalising alef variants/diacritics/digits lowers Arabic fertility (1.35 → 1.199, UNVERIFIED numbers). | Normalisation has measurable value in Arabic script. |
| **Vowel Signs Are Not Letters.** Regmi, Pudasaini, Pun. Aug 2026. [arXiv:2608.26449](https://arxiv.org/abs/2608.26449) [V-abs] | `\p{L}+` splits at every combining mark → a **structural fertility floor** BPE cannot fix (Nepali 4.78 → 1.58 tokens/word when fixed); **268M model −4.43% BPB** at equal compute. | **Put `\p{M}` in the word class** (the same mechanism hits Urdu diacritics). |
| **BPE Stays on SCRIPT.** Land, Arnett. ICML 2025 TokShop. [arXiv:2505.24689](https://arxiv.org/abs/2505.24689) [V-full] | cl100k splits at diacritics; constrained merges cut partial-UTF-8 tokens 5,193 → 183. | Off-spec as a method; we **count partial-UTF-8 tokens** as a diagnostic in Part C. |
| **Urdu Word Segmentation.** Durrani, Hussain. NAACL 2010. [N10-1077](https://aclanthology.org/N10-1077) [V-abs] | Urdu has both space omission and space insertion; ZWNJ would prevent insertion errors but most users don't type it. | ZWNJ is rare but meaningful → keep it inside words. |
| **Beyond Text Compression: Evaluating Tokenizers Across Scales.** Lotz et al. ACL 2025. [arXiv:2506.03101](https://arxiv.org/abs/2506.03101) [V-abs] | 350M models predict tokenizer rankings at 2.7B; effects are consistent in multilingual settings. | A tiny proxy GPT is a valid way to choose tokenizer variants. |

## 2. Pre-tokenisation design

| Paper | Key findings | How we apply it |
|---|---|---|
| **tiktoken patterns** (GPT-2, cl100k, o200k). [openai_public.py](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py) [V-code] | o200k's letter classes include `\p{M}`; cl100k adds `\p{N}{1,3}` and newline grouping. | Structure of our regex follows cl100k/o200k, plus ZWNJ. |
| **Getting the most out of your tokenizer.** Dagan, Synnaeve, Rozière. ICML 2024. [arXiv:2402.01035](https://arxiv.org/abs/2402.01035) [V-full] | Regex, vocab size and tokenizer training data all matter. **No pre-tokenisation compresses best but performs worst.** Train the tokenizer on the **same mix the LM sees**. | Keep a regex; train on our LM's `train.txt`. |
| **Tokenization Is More Than Compression.** Schmidt et al. EMNLP 2024. [arXiv:2402.18376](https://arxiv.org/abs/2402.18376) [V-abs] | Minimum-token segmentation did not help downstream; **pre-tokenisation choices matter**. | Spend design effort on the regex, not on squeezing tokens. |
| **SuperBPE.** Liu et al. COLM 2025. [arXiv:2503.13423](https://arxiv.org/abs/2503.13423) [V-full] | Second stage merges across whitespace: 50k vocab 4.45 → 5.55 bytes/token, +4.0 avg at 8B, but **slightly worse BPB**. | **Off-spec** (merges cross words) and no BPB gain → skip. |
| **Boundless BPE** (COLM 2025, [arXiv:2504.00178](https://arxiv.org/abs/2504.00178)) and **Faster Superword Tokenization** (COLM 2026, [arXiv:2604.05192](https://arxiv.org/abs/2604.05192)) [V-abs] | Superword merges, +15% bytes/token; 600× faster training via frequency aggregation. | Off-spec; we borrow the engineering idea of aggregating identical units. |
| **Tokenization counts (arithmetic).** Singh, Strouse. 2024. [arXiv:2402.14903](https://arxiv.org/abs/2402.14903) [V-abs] | Right-to-left 3-digit grouping hugely improves arithmetic over left-to-right. | If grouping digits, never group left-to-right. |
| **Number Cookbook.** Yang et al. ICLR 2025. [arXiv:2411.03766](https://arxiv.org/abs/2411.03766) [V-full] | In models trained from scratch, **single-digit tokenisers are best**; multi-digit tokens significantly hinder **sub-billion** models. | **Split digits individually** (our GPT is sub-billion); frees ~1,000 vocab slots. |
| **How Much is Enough? Diminishing returns of tokenizer training data.** Reddy et al. 2025. [arXiv:2502.20273](https://arxiv.org/abs/2502.20273) [V-abs] | Tokenizer quality plateaus around 150 GB for English; gains are front-loaded. | A multi-GB corpus captures most of the benefit. |

## 3. BPE variants (spec compatibility)

| Paper | Finding | Verdict |
|---|---|---|
| **BPE-Dropout.** Provilkov, Emelianenko, Voita. ACL 2020. [arXiv:1910.13267](https://arxiv.org/abs/1910.13267) | Randomly skip merges at *encode* time; up to +2.3 BLEU. | **Compatible** (vocab unchanged). Optional for A2 multi-epoch training. |
| **PickyBPE.** Chizhov et al. EMNLP 2024. [arXiv:2409.04599](https://arxiv.org/abs/2409.04599) | Removes intermediate junk tokens during training. | Off-spec; use idea as a diagnostic. |
| **Scaffold-BPE.** Lian et al. AAAI 2025. [arXiv:2404.17808](https://arxiv.org/abs/2404.17808) | Removes low-frequency scaffold tokens at encode time. | Off-spec. |
| **LiteToken.** Sun et al. Feb 2026. [arXiv:2602.04706](https://arxiv.org/abs/2602.04706) | ~10% of vocab are residues almost never emitted. | Diagnostic: count tokens emitted < k times on `test.txt`. |
| **Length-MAX tokenizer.** Dong, Su. Nov 2025. [arXiv:2511.20849](https://arxiv.org/abs/2511.20849) | 14–18% fewer tokens than BPE. | Not BPE → off-spec. |
| **Lossless Vocabulary Reduction.** Chijiwa et al. ICLR 2026. [arXiv:2510.08102](https://arxiv.org/abs/2510.08102) | Compare LMs with different tokenizers at byte level. | Supports comparing entries in **bits per byte**. |
| **BPE Vocabulary Trimming in NMT.** Cognetta et al. 2024. [arXiv:2404.00397](https://arxiv.org/abs/2404.00397) | Trimming does not help consistently. | Don't trim. |
| **Fishing for Magikarp.** Land, Bartolo. EMNLP 2024. [arXiv:2405.05417](https://arxiv.org/abs/2405.05417) | Under-trained "glitch" tokens come from boilerplate in tokenizer data. | **Strip boilerplate and dedup before training the tokenizer.** |
| **Data Mixture Inference.** Hayase et al. NeurIPS 2024. [arXiv:2407.16607](https://arxiv.org/abs/2407.16607) | Merge order reveals training-data mixture. | Merges will mirror our mix → match it to the LM mix. |
| **Scaling Laws with Vocabulary.** Tao et al. NeurIPS 2024. [arXiv:2407.13623](https://arxiv.org/abs/2407.13623) | Small models want smaller vocabularies. | 50k is large for a small GPT → embeddings dominate; consider tying in A2. |

## 4. Evaluation metrics

* **Fertility** (tokens per whitespace word) and **continued-word proportion** (Rust 2021).
* **Compression**: report **bytes/token and chars/token** (they differ ≈2× for Urdu).
* **Parity** (Petrov 2023) on FLORES-200.
* **Rényi efficiency** (Zouhar et al., *Tokenization and the Noiseless Channel*, ACL 2023, [arXiv:2306.16842](https://arxiv.org/abs/2306.16842)): H_α(unigram dist) / log|V|, α = 2.5 correlated 0.78 with BLEU. Caveat: Cognetta et al. 2024 ([arXiv:2402.14614](https://arxiv.org/abs/2402.14614)) give counterexamples; one signal among several.
* **Why per-token perplexity is not comparable across tokenizers**: PPL = exp(L / N_tokens). A tokenizer that produces more, easier tokens lowers per-token PPL without predicting the text any better. The comparable quantity is information per unit of raw text: **BPB = total NLL (bits) / UTF-8 bytes** (Biderman et al., *Lessons from the Trenches*, [arXiv:2405.14782](https://arxiv.org/abs/2405.14782); popularised by The Pile). BPB is comparable across tokenizers **on the same bytes**, so normalisation choices must be identical for every team being compared.

## 5. Urdu Unicode normalisation (what we implement in `normalize.py`)

UrduHack's `normalize_characters` [V-code] maps 0643→06A9, 0647→06C1, 0649/064A→06CC, 0629→06C3, Arabic-Indic digits, removes tatweel, folds presentation forms. We re-implement (no library allowed) with these ordering rules:

1. Remove junk: BOM, ZWSP, soft hyphen, bidi controls; exotic spaces → U+0020.
2. Fold presentation forms **per character**; strip the leading space NFKC adds to isolated harakat.
3. Arabic → Urdu letter map **after** step 2 (NFKC creates Arabic heh from FEEB).
4. NFC (composes ہ+ٔ → ۂ), then ی+ٔ → ئ.
5. Digits unified to one convention.
6. Tatweel removed.
7. **ZWNJ kept** where it prevents a join (regex keeps it inside words).
8. **Diacritics kept** (Inoue 2026).

Normalisation stays outside `encode()` so `decode(encode(x)) == x` for every string.

## 6. Fast BPE training in pure Python

* **Sennrich, Haddow, Birch.** ACL 2016. [arXiv:1508.07909](https://arxiv.org/abs/1508.07909): Algorithm 1 is the naive recount-every-merge version (our reference trainer).
* **Stanford CS336 Assignment 1** [V-code]: same tie-break ("lexicographically greater pair" as `(bytes, bytes)` tuples), multiprocessing pre-tokenisation with chunks at `<|endoftext|>`, incremental pair-count updates.
* **HF `tokenizers` BPE trainer** (`trainers/bpe/mod.rs`) [V-code]: word-frequency dedup, `pair → set(word idx)` index, `BinaryHeap` with **lazy invalidation**. Its tie-break is the **opposite** of our spec.
* **Zouhar et al., A Formal Perspective on BPE.** Findings ACL 2023. [arXiv:2306.16837](https://arxiv.org/abs/2306.16837): O(N log M) implementation.
* **Karpathy minbpe**: naive reference; its to-do asks for an optimised Python version.

Our `bpe.py` implements exactly this recipe (see its module docstring).

## 7. Decisions taken, ranked

1. **Mark-aware, ZWNJ-aware GPT-2-style regex** (Regmi 2026, Land & Arnett 2025, o200k).
2. **Evaluate with BPB on identical raw bytes**, never per-token perplexity (Biderman 2024).
3. **Targeted folding + NFC, not NFKC** (our experiments, UrduHack, Brahma 2025).
4. **Keep diacritics and ZWNJ** (Inoue 2026; Durrani & Hussain 2010).
5. **Single-digit pre-tokens** and one digit script (Number Cookbook ICLR 2025).
6. **Train the tokenizer on the deduplicated, boilerplate-free LM corpus** (Dagan 2024, Hayase 2024, Land & Bartolo 2024).
7. Check tokenizer convergence vs corpus size empirically (Reddy 2025).
8. Fast trainer: frequency table + pair index + lazy heap with the spec's tie-break (CS336, HF, Sennrich).
9. Intrinsic metric table **plus** small-proxy-model BPB to choose variants (Ali 2024, Goldman 2024, Lotz 2025).
10. Skip off-spec "improvements" (SuperBPE, Boundless, PickyBPE, Scaffold, LiteToken, trimming); put effort into the LM instead.
