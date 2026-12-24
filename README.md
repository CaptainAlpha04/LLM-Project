# Urdu LLM from scratch: corpus, byte-level BPE, and GPT

CS 417 *Large Language Models* (NUST SEECS).

* **Assignment 1** (this repo, done): a cleaned multi-GB Urdu corpus, a byte-level BPE tokenizer written from scratch (50,000 tokens), and an analysis of what it learned.
* **Assignment 2** (next): a GPT-style model trained on that corpus and tokenizer.
* **Semester project** (done): Qwen2.5-0.5B adapted into a bilingual Urdu–English assistant (see below).

## Semester project: bilingual Urdu–English assistant

Qwen2.5-0.5B, continually pre-trained on 150M tokens (75% Urdu from our A1 corpus, 25% English replay) and then
instruction-tuned on 123k bilingual chats, all on one 8 GB laptop GPU. Code in `sp/`. Reports: [technical report (PDF, 4–6 pages)](docs/reports/CS417_SP_Group2_Technical_Report.pdf) and
[research report (PDF)](docs/reports/CS417_SP_Group2_Research_Report.pdf), with Markdown sources `assignment_report.md` and `research_report.md` in `docs/reports/`; results, tables and figures in `results/`.

| Model on the Hugging Face Hub | What it is |
|---|---|
| [CaptainAlpha04/qwen2.5-0.5b-urdu-chat](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-chat) | final assistant (CPT → SFT), ChatML like Qwen2.5-Instruct |
| [CaptainAlpha04/qwen2.5-0.5b-urdu-cpt](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-cpt) | Urdu continual-pretraining checkpoint (base model, no chat tuning) |

Headline results (full tables in `results/summary.md`): LLM-judge score 7.34/10 against 4.20 for Qwen2.5-0.5B-Instruct
and 6.67 for Qwen2.5-3B-Instruct; English→Urdu chrF++ 37.7 against 9.5 and 21.6.

```bash
python -m sp.demo.app --model CaptainAlpha04/qwen2.5-0.5b-urdu-chat          # Gradio chat demo (GPU)
python -m sp.demo.app --device cpu                                           # CPU only, on-device style
bash scripts/sp_queue.sh                                                     # whole pipeline, resumable
python -m sp.aggregate && python -m sp.report_figs                           # tables + figures
python scripts/build_sp_report.py --kind assignment                          # technical report PDF
python scripts/build_sp_report.py --kind research                            # research report PDF
```

Only the Python standard library, `regex`, `numpy` and `tqdm` are used in the tokenizer and normaliser. `tiktoken` / `tokenizers` appear **only** in `analysis/` for comparison, as the brief allows.

## Repository layout

```
normalize.py          Urdu Unicode normalisation (own implementation)
bpe.py                BPETokenizer: reference + fast trainer, encode/decode, save/load
train_tokenizer.py    parallel pre-token counting + fast BPE training (CLI)
encode_corpus.py      parallel encoding to flat uint16 .bin files (CLI)
corpus_io.py          streaming chunks aligned on <|endoftext|>
collection/           downloaders / converters / polite news crawler
cleaning/             filters, MinHash dedup, pipeline, calibration, data-card report
analysis/             Part C analysis and hand-picked inputs
tests/                pytest suite (normaliser, tokenizer, fast == reference)
scripts/              repo hygiene tools
sp/                   semester project: data builders, CPT/SFT training, evals, demo, HF publishing
results/              semester-project metrics, tables (summary.md) and figures
docs/                 brief (PDF + Markdown), research notes, plans, reports
artifacts/            trained tokenizer (merges in order) + human-readable vocab
data/                 (git-ignored) raw, interim, cleaned and final corpus files
```

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[analysis,dev]" mwparserfromhell trafilatura xxhash zstandard defusedxml
pytest -q
```

## Rebuild everything

### 1. Collect

```bash
# Wikimedia dumps (Wikipedia, Wikisource, Wikibooks, Wikiquote)
for w in urwiki urwikisource urwikibooks urwikiquote; do
  curl -L -o data/raw/wikimedia/$w-latest-pages-articles.xml.bz2 \
    https://dumps.wikimedia.org/$w/latest/$w-latest-pages-articles.xml.bz2
done
python -m collection.wikimedia data/raw/wikimedia/urwiki-latest-pages-articles.xml.bz2 --source wikipedia --out data/interim/wikipedia
python -m collection.wikimedia data/raw/wikimedia/urwikisource-latest-pages-articles.xml.bz2 --source wikisource --out data/interim/wikisource
python -m collection.wikimedia data/raw/wikimedia/urwikibooks-latest-pages-articles.xml.bz2 --source wikibooks --out data/interim/wikibooks
python -m collection.wikimedia data/raw/wikimedia/urwikiquote-latest-pages-articles.xml.bz2 --source wikiquote --out data/interim/wikiquote

# Published corpora (download URLs in docs/research/03_urdu_datasets.md)
python -m collection.hf_parquet "data/raw/fineweb2/data/urd_Arab/*/*.parquet" --source fineweb2 \
    --out data/interim/fineweb2 --keep language_score minhash_cluster_size date dump
python -m collection.hplt data/raw/hplt3/10_1.jsonl.zst data/raw/hplt3/9_1.jsonl.zst --out data/interim/hplt3
python -m collection.madlad data/raw/madlad/ur_clean_0000.jsonl.gz --out data/interim/madlad
git clone --depth 1 https://github.com/zeerakahmed/makhzan data/raw/makhzan
python -m collection.makhzan data/raw/makhzan/text --out data/interim/makhzan

# Our own collection (robots.txt-checked, crawl-delay respected, resumable)
python -m collection.scrape_news crawl
python -m collection.scrape_news export
```

### 2. Clean, deduplicate, split

```bash
python -m cleaning.calibrate                 # optional: re-derive web filter thresholds
python -m cleaning.pipeline all              # -> data/final/{train,val,test}.txt + manifest.json
```

### 3. Tokenizer (the exact commands for the deliverable)

```bash
# fast trainer must reproduce the reference trainer on a 1 MB sample
python train_tokenizer.py --train data/final/train.txt --verify-mb 1 --verify-vocab 2000

# train the 50,000-token tokenizer on the full train.txt
python train_tokenizer.py --train data/final/train.txt --out artifacts/urdu_bpe_50k.json

# encode to uint16 token arrays for Assignment 2
python encode_corpus.py --tokenizer artifacts/urdu_bpe_50k.json data/final/train.txt data/final/val.txt
```

### 4. Analysis and data card

```bash
python -m analysis.analyze_tokenizer --tokenizer artifacts/urdu_bpe_50k.json --test data/final/test.txt
python -m cleaning.report --counts artifacts/urdu_bpe_50k.counts.pkl --out DATA_CARD.md
```

## Tokenizer at a glance

| | |
|---|---|
| Vocabulary | 256 bytes (0–255) + `<\|endoftext\|>` (256) + 49,743 merges (257–49,999) |
| Pre-tokenisation | GPT-2-style, but the word class is `[\p{L}\p{M}][\p{L}\p{M}\u200c]*` so diacritics and ZWNJ never split Urdu words; digits are single pre-tokens |
| Tie-break | greater pair, compared as `(bytes, bytes)` tuples |
| Lossless | `decode(encode(s)) == s` for every string (tested on random Unicode) |
| Trainer | frequency-weighted distinct words, `pair → words` index, lazy max-heap |

## Large files

`train.txt`, `val.txt`, `test.txt`, `train.bin` and `val.bin` (13.2 GB zipped, with SHA-256 checksums) are in the course [shared drive folder](https://drive.google.com/drive/folders/1OILdOvAOzwMP5oOT8TVbpmCCFXzPRS_6?usp=drive_link).

## Data and licences

See `DATA_CARD.md`. **No corpus text is committed or redistributed**: `data/` is git-ignored. The corpus stays inside the course, as the brief requires.
