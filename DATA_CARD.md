# DATA_CARD: Urdu pretraining corpus (CS 417, Assignment 1)

## Sources

| Source | Genre | Where | Licence / terms | Collected | Raw MB | Final MB | Docs |
|---|---|---|---|---|---:|---:|---:|
| scraped_news | news | 6 news/blog sites (table below) | VOA: public domain; others: (c) publishers, robots.txt obeyed | 2026-10-11 (crawl) | 99.1 | 95.6 | 30,552 |
| makhzan | literature/essays | github.com/zeerakahmed/makhzan | free for R&D; no republishing | 2026-10-11 (git HEAD) | 55.6 | 53.3 | 6,162 |
| wikisource | literature | dumps.wikimedia.org/urwikisource | CC BY-SA 4.0 / PD | 2026-10-01 dump | 42.6 | 42.2 | 10,870 |
| wikipedia | encyclopedia | dumps.wikimedia.org/urwiki | CC BY-SA 4.0, GFDL | 2026-10-01 dump | 514.2 | 457.0 | 263,333 |
| wikibooks | educational | dumps.wikimedia.org/urwikibooks | CC BY-SA 4.0 | 2026-10-01 dump | 5.5 | 5.3 | 299 |
| wikiquote | quotations | dumps.wikimedia.org/urwikiquote | CC BY-SA 4.0 | 2026-10-01 dump | 1.3 | 1.3 | 698 |
| fineweb2 | web | hf.co/datasets/HuggingFaceFW/fineweb-2 (urd_Arab) | ODC-By 1.0 + CC ToU | 2026-10-11 (v2.1.1) | 20,614.6 | 19,004.3 | 4,513,081 |
| hplt3 | web | data.hplt-project.org/three (urd_Arab, bins 10+9) | CC0 packaging + CC/IA ToU | 2026-10-11 (v3.0) | 7,651.1 | 2,626.4 | 269,381 |
| madlad | web | hf.co/datasets/allenai/MADLAD-400 (ur clean) | ODC-By 1.0 + CC ToU | 2026-10-11 | 4,440.3 | 1,108.0 | 147,614 |
| **total** | 7 genres | | | | **33,424.3** | **23,393.3** | |

**Own collection** (evidence: `data/raw/scrape/<site>/crawl_log.jsonl` + raw HTML):

| Site | Pages | robots-blocked | Text MB | Crawled (UTC) |
|---|---:|---:|---:|---|
| urdu.arynews.tv | 4,823 | 0 | 11.2 | 2026-10-11T06:59 to 09:51 |
| dailypakistan.com.pk | 7,940 | 0 | 19.4 | 2026-10-11T07:00 to 09:51 |
| express.pk | 6,807 | 0 | 19.6 | 2026-10-11T06:59 to 09:51 |
| humsub.com.pk | 390 | 0 | 3.7 | 2026-10-11T07:40 to 09:51 |
| nawaiwaqt.com.pk | 6,530 | 0 | 14.0 | 2026-10-11T07:39 to 09:51 |
| urduvoa.com | 8,544 | 0 | 30.1 | 2026-10-11T06:59 to 09:51 |
| **total** | 35,034 | | **97.9** | |

**Excluded after review:** FinePDFs / FinePDFs-Edu (79-89% VLM-OCR hallucinations, broken RTL text layers), Urdu-News-1M (punctuation stripped), BBC Urdu / XL-Sum and Rekhta (terms forbid it), Glot500 / MaLA (sentence-level MT noise). Nothing is redistributed; `data/` stays private.

**Large files** (train/val/test text, train.bin, val.bin, raw crawl HTML, SHA-256 sums): [shared drive folder](https://drive.google.com/drive/folders/1OILdOvAOzwMP5oOT8TVbpmCCFXzPRS_6?usp=drive_link).

## Corpus totals

| Split | MB | Documents | Words |
|---|---:|---:|---:|
| train | 22,926.9 | 5,137,481 | 2,885,345,555 |
| val | 231.2 | 52,324 | 29,084,980 |
| test | 235.2 | 52,185 | 29,604,920 |

Unique words in train (letter-only, leading space removed): **7,104,555**. Split by document 98/1/1 with `random.Random(1337)`; `<|endoftext|>` after every document.

## Cleaning steps (in order) and what each removed

| Step | Removed MB | What |
|---|---:|---|
| 1 extract | n/a | HTML (trafilatura), wiki markup (mwparserfromhell + regex), XML / parquet fields |
| 2 normalise | 0.0 | net +15.3 MB: removals (tatweel, bidi / zero-width chars, space runs) offset by ligature expansion (e.g. U+FDFA) |
| 3 boilerplate lines | 810.5 | line seen in >= 10 docs of a source |
| 3 UI lines | 28.5 | short share / subscribe / copyright lines |
| 3 non-Urdu lines | 105.1 | < 50% Arabic-script letters (code-mixing kept) |
| 3 PII | 3.2 | e-mails, URLs, phone numbers |
| 3 doc quality | 741.1 | dup_10gram 590.7, dup_5gram 109.7, few_urdu_stopwords 36.8; web thresholds = p99 of curated Urdu |
| 4 exact dedup | 3,039.0 | xxh64 of cleaned text, across all sources |
| 4 near dedup | 5,319.0 | MinHash 5-gram shingles, 14x8 bands; curated sources win |

## Known gaps and biases

* **Web text dominates** (fineweb2 81%, hplt3 11%, madlad 5%, wikipedia 2%): news, religion and commerce are over-represented; fiction, science and conversation are thin.
* **Time:** FineWeb-2 ends Apr 2024, HPLT late 2024; our crawl adds 2025-26 news (VOA archive ends Mar 2025).
* **Register / region:** formal Pakistani written Urdu dominates; Indian, colloquial and social-media Urdu are thin; Roman Urdu is excluded by design.
* **Literature** comes mainly from Wikisource and Makhzan (small).
* **Residual noise:** some machine-translated web pages and Persian / Arabic quotations in religious text.
* **Normalisation** (ASCII digits, Urdu yeh/kaf/heh) makes raw Arabic-code-point text out-of-distribution; apply `normalize()` to prompts.
