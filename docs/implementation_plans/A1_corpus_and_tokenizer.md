# Implementation plan: Assignment 1 (corpus, tokenizer, analysis)

Status legend: ✅ done · 🔄 running · ⬜ todo

## Part A: Corpus

| # | Step | Command | Status |
|---|---|---|---|
| A1 | Download Wikimedia dumps (wiki, source, books, quote) | `curl` from dumps.wikimedia.org | ✅ |
| A2 | Extract wiki text | `python -m collection.wikimedia <dump> --source wikipedia --out data/interim/wikipedia` | ✅ 305k pages |
| A3 | Download FineWeb-2 `urd_Arab`, FinePDFs(-Edu), MADLAD `ur` clean, HPLT v3 bins 10+9, Makhzan | size-verified `curl` | 🔄 |
| A4 | Convert to interim shards | `collection.hf_parquet`, `collection.hplt`, `collection.madlad`, `collection.makhzan` | 🔄 |
| A5 | Own crawl ≥ 50 MB (VOA, Express, ARY, Daily Pakistan) | `python -m collection.scrape_news crawl` then `export` | 🔄 |
| A6 | Calibrate web filter thresholds | `python -m cleaning.calibrate` | ✅ |
| A7 | Boilerplate line counting | `python -m cleaning.pipeline linecount` | ⬜ (all sources) |
| A8 | Normalise + filter + signatures | `python -m cleaning.pipeline filter` | ⬜ |
| A9 | Global dedup | `python -m cleaning.pipeline dedup` | ⬜ |
| A10 | Split 98/1/1 (seed 1337) → `data/final/{train,val,test}.txt` + `manifest.json` | `python -m cleaning.pipeline split` | ⬜ |
| A11 | Data card from stats | `python -m cleaning.report` → `DATA_CARD.md` | ⬜ |

## Part B: Tokenizer

| # | Step | Command | Status |
|---|---|---|---|
| B1 | `normalize.py`, `bpe.py` (reference + fast) with tests | `pytest` | ✅ 62 tests |
| B2 | Fast == reference on a 1 MB corpus sample | `python train_tokenizer.py --train data/final/train.txt --verify-mb 1 --verify-vocab 2000` | ⬜ |
| B3 | Train 50k on full `train.txt`; record wall-clock and machine | `python train_tokenizer.py --train data/final/train.txt --out artifacts/urdu_bpe_50k.json` | ⬜ |
| B4 | Encode `train.bin`, `val.bin` (uint16) | `python encode_corpus.py data/final/train.txt data/final/val.txt` | ⬜ |

## Part C: Analysis (`analysis/`)

| # | Question | Output |
|---|---|---|
| C1 | Merges 1–50 and every 5,000th, decoded; which rebuild a 2-byte letter; which are invalid UTF-8 alone; first whole word; 20 longest tokens | table + text |
| C2 | Tokens/word on `test.txt` + 7 hand-picked inputs (news, poetry, Urdu+English, Roman Urdu, numbers/dates, diacritics, names) vs GPT-2, o200k (+cl100k); also chars/token, bytes/token, parity, Rényi efficiency | table + bar plot |
| C3 | Three inputs handled badly, with explanations | table |
| extra | Partial-UTF-8 token count, tokens never emitted on test, regex ablation (GPT-2 pattern vs ours) | table |

## Deliverables checklist

- [ ] `normalize.py`, `bpe.py` (`BPETokenizer`), `train_tokenizer.py`, `encode_corpus.py`, collection + cleaning scripts
- [ ] `artifacts/urdu_bpe_50k.json` (49,743 merges in order) + `.vocab`
- [ ] `DATA_CARD.md` (sources table, totals, per-step removal, gaps/biases)
- [ ] `report.pdf` (≤ 4 pages)
- [ ] `README.md` with exact rebuild commands
- [ ] Shared-drive upload: `train.txt`, `val.txt`, `test.txt`, `train.bin`, `val.bin`
