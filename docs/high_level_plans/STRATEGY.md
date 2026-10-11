# Strategy: winning the CS 417 Urdu LLM competition

*Last updated: 2026-10-11.*

## The bet

Every student gets the same constraints: a 50k byte-level BPE built from scratch, then a GPT trained on their own corpus. At small scale the winner is decided by:

1. **Data**: how many *clean, deduplicated, in-distribution* Urdu tokens reach the model.
2. **Tokenizer quality**: fewer tokens per word means more text per FLOP and per context window.
3. **Training recipe**: modern optimiser, schedule and architecture squeeze 1.3–2× more out of the same GPU-hours.
4. **Evaluation fit**: optimise the number we are actually judged on.

Most classmates will stop at around 1 GB of lightly cleaned text, GPT-2-style regex tweaks, AdamW and a cosine schedule. We beat them on all four.

## Assignment 1 decisions (with evidence)

| Decision | Choice | Why (see `docs/research/`) |
|---|---|---|
| Corpus size | **≈ 20–30 GB cleaned** (40× the 500 MB minimum) | Small LMs are data-hungry; FineWeb-2 alone has 21 GB of Urdu |
| Sources | Own crawl (VOA, Express, ARY, Daily Pakistan) + Makhzan + Wikimedia ×4 + FinePDFs(-Edu) + FineWeb-2 + HPLT v3 top bins + MADLAD clean | 11 sources, 7 genres; curated first in dedup priority |
| Licences | Recorded per source; nothing redistributed; robots.txt / ToS obeyed | Brief's collection rules |
| Normalisation | Targeted folding + NFC (not NFKC); Arabic→Urdu letters; ASCII digits; keep diacritics; keep meaningful ZWNJ | Our Unicode experiments; Brahma 2025; Inoue 2026 |
| Filters | Two profiles: *curated* (sanity only) and *web* (repetition thresholds calibrated at curated-Urdu p99) | Gopher defaults rejected ghazals and good articles |
| Dedup | Global exact + MinHash (5-gram, 14×8 bands) across all sources | Web corpora overlap heavily |
| Pre-tokeniser | `\p{L}\p{M}` + ZWNJ word class, **single digits**, GPT-2 leading spaces, newline grouping | Regmi 2026 (−4.4% BPB from mark-aware class); Number Cookbook (ICLR 2025) |
| BPE trainer | Pure Python: frequency-weighted words, compact pair index, lazy max-heap, spec tie-break | Hours, not days, on the full corpus |
| Analysis | Fertility, chars/bytes per token, parity, Rényi efficiency, partial-UTF-8 count, rarely used tokens; vs GPT-2, o200k (+ cl100k) | Rust 2021; Petrov 2023; Zouhar 2023 |

## Assignment 2 plan (preview; details in `implementation_plans/`)

* **Stack**: WSL2 + PyTorch 2.14 (CUDA 13), `torch.compile`, bf16, SDPA attention, chunked cross-entropy, memmapped `uint16` bins.
* **Model**: nanochat/modded-nanogpt style. RoPE, QK-norm, ReLU², no biases, zero-init projections, logit softcap 15, untied embeddings (tie if a parameter cap exists). Start at **12×768 (~125M incl. embeddings)**, scale to **14×896** if measured throughput allows.
* **Optimiser**: Muon (NorMuon) on matrices + Adam on embeddings/head; WSD schedule with long linear decay to ~0 and EMA.
* **Data**: ~1.5–2.5B tokens in the stable phase from the full corpus (mild FineWeb rehydration). The **decay phase upweights the best data**: Wikipedia, Makhzan, FinePDFs-Edu, news and FineWeb docs with a high FineTranslations `edu_score`.
* **Metric**: report **val bits-per-byte** (tokenizer-independent) alongside loss.

## Timeline

| When | What |
|---|---|
| Day 1 (today) | Code complete; all sources downloaded and converted; crawl ≥ 50 MB |
| Day 1–2 | Clean + dedup + split; train tokenizer on full `train.txt`; encode bins |
| Day 2 | Part C analysis, `DATA_CARD.md`, `report.pdf`, README |
| Day 3+ | Assignment 2: WSL2 setup, throughput benchmark, ablations, main run |

## Open questions for the instructor (these change the plan)

1. **How is "best LLM" judged?** Val loss on our own split (not comparable across tokenizers), a common hidden test set, BPB, or human/LLM judgement of generations?
2. **Is there a parameter or compute cap** for Assignment 2? It decides tied vs untied embeddings and model size.
3. **Must Assignment 2 use exactly the A1 `train.bin`**, or may we re-weight sources (we keep a per-source manifest for that)?
4. The brief says "five questions" in Part C but lists three, and mentions a "sanity check below" that is missing. Ask for both.

## Risks

| Risk | Mitigation |
|---|---|
| Downloads drop mid-transfer | Size-verified resumable `curl` loop |
| RAM (32 GB) during BPE training | Compact index, `consume=True`, close other apps |
| Disk (≈ 80 GB free) | Delete raw parquet once interim shards are verified |
| Laptop thermals in A2 | Checkpoint every 30–60 min; resumable data loader |
| Repo made public too early | Keep the GitHub repo **private** until grading and the competition end |
