## 1. Summary

We built a 23.4 GB clean Urdu corpus and a 50,000 token byte level BPE tokenizer written entirely by us in plain Python. On our held out test set the tokenizer needs 1.17 tokens per Urdu word, which is 26% fewer than the GPT4o tokenizer (o200k) and about 5 times fewer than GPT2.

| What the brief asked for | What we delivered |
|---|---|
| At least 500 MB of cleaned Urdu, aim for 1 GB | 23,393 MB after cleaning and deduplication |
| At least 3 sources and 2 genres | 9 sources and 7 genres |
| At least 50 MB collected ourselves | 97.9 MB from 35,034 pages on 6 websites |
| Byte level BPE with exactly 50,000 tokens and no tokenizer libraries | 256 bytes, the special token at ID 256 and 49,743 merges |
| Fast version learns the same merges as the reference version | Identical merges on a 1 MB sample, about 1,600 times faster |
| Fast version finishes on the full train.txt | 21.0 minutes on 24.1 GB of text |
| train.bin and val.bin as uint16 | 3,287,361,459 and 33,159,178 tokens |

The main lesson was that data decisions matter more than code. Two standard tools we planned to use, the Gopher quality filters and the FinePDFs dataset, would have damaged our corpus, and we only found this by reading real samples.

## 2. Introduction

GPT2's tokenizer was trained mostly on English. Urdu letters take two bytes each in UTF8, so GPT2 breaks Urdu words into many small byte pieces. A tokenizer trained on Urdu learns whole words instead, so a model sees more text per context window and per unit of compute. The corpus and tokenizer from this assignment are the inputs to Assignment 2, where we train a GPT style model.

The work has three parts: building and cleaning the corpus (Part A), implementing and training BPE (Part B), and analysing the result (Part C). We asked our instructor about the rule that every line must be our own work, and it means no tokenizer or Urdu NLP library may be used. bpe.py and normalize.py only use the Python standard library and the regex module.

## 3. Part A: Corpus

### 3.1 Sources

We used 9 sources and gave curated text priority over web crawls, so that when an article appeared twice we kept the cleaner copy.

| Source | Genre | Licence or terms | Final MB | Documents |
|---|---|---|---:|---:|
| Our own news crawl | news, blogs | VOA public domain, others crawled under robots.txt | 95.6 | 30,552 |
| Makhzan | essays | free for research, no republishing | 53.3 | 6,162 |
| Urdu Wikisource | literature, poetry | CC BY SA 4.0, public domain | 42.2 | 10,870 |
| Urdu Wikipedia (October 2026) | encyclopedia | CC BY SA 4.0, GFDL | 457.0 | 263,333 |
| Urdu Wikibooks and Wikiquote | education, quotes | CC BY SA 4.0 | 6.6 | 997 |
| FineWeb 2 (urd_Arab) | web | ODC By 1.0 | 19,004.3 | 4,513,081 |
| HPLT v3 (quality bins 10 and 9) | web | CC0 packaging | 2,626.4 | 269,381 |
| MADLAD 400 (Urdu clean) | web | ODC By 1.0 | 1,108.0 | 147,614 |
| **Total** | 7 genres | | **23,393.3** | **5,241,990** |

FineWeb 2 is the largest and best filtered Urdu web corpus available. HPLT v3 adds newer crawls up to late 2024, the Wikimedia projects and Makhzan add carefully edited text, and our own crawl adds 2025 and 2026 news. No corpus text is published anywhere.

### 3.2 Our own collection

We wrote our own crawler so that the collection rules are enforced in code. It checks every URL against the site's robots.txt, waits at least 1 second between requests (20 seconds on Humsub, as its robots.txt asks), only visits article pages listed in the site's sitemaps, never follows links to other websites, and drops VOA articles credited to news agencies because only VOA's own text is public domain. We kept a log line and the raw HTML for every request as evidence.

| Website | Pages | Text MB |
|---|---:|---:|
| urduvoa.com (Voice of America) | 8,544 | 30.1 |
| express.pk | 6,807 | 19.6 |
| dailypakistan.com.pk | 7,940 | 19.4 |
| nawaiwaqt.com.pk | 6,530 | 14.0 |
| urdu.arynews.tv | 4,823 | 11.2 |
| humsub.com.pk (blogs) | 390 | 3.7 |
| **Total** | **35,034** | **97.9** |

### 3.3 Sources we rejected

FinePDFs looked like a great source of books and government documents, but 79% to 89% of its Urdu text came from a vision OCR model that produced fluent looking nonsense, and the rest had reversed word order. We also rejected the Urdu News Dataset (all punctuation removed), BBC Urdu and Rekhta (their terms forbid it), and Glot500 (machine translated spam).

## 4. Part A: Cleaning

Our pipeline turned 33.4 GB of extracted text into 23.4 GB of clean, unique Urdu.

**Extraction.** Wikipedia dumps were stripped of markup, references and tables. News pages were extracted with trafilatura. Published corpora were read from parquet or JSON.

**Normalization.** Our normalize() function maps each Urdu letter variant to one canonical form so the tokenizer does not waste vocabulary on duplicates. It is idempotent and stays outside the tokenizer.

| Problem | What we do |
|---|---|
| Arabic yeh ي and alef maksura ى | map to Urdu yeh ی |
| Arabic kaf ك | map to Urdu kaf ک |
| Arabic heh ه | map to gol heh ہ, and keep do chashmi heh ھ separate |
| Arabic presentation forms copied from PDFs | expand each to its base letters, one character at a time (full NFKC would also change symbols like ½) |
| Hamza combinations | NFC composition, so ہ with hamza becomes ۂ |
| Tatweel, direction marks, zero width joiner, byte order mark | remove |
| ZWNJ | keep only where it stops two letters from joining |
| Urdu and Arabic digits | convert to ASCII 0 to 9 |
| Diacritics | keep, since they carry meaning in poetry and religious text |
| Whitespace | collapse runs of spaces and blank lines |

**Filtering.** We removed boilerplate lines that appear in 10 or more documents of a source, navigation lines like مزید پڑھیں, lines that are mostly not Urdu, and personal data such as emails and phone numbers. English words inside Urdu sentences were kept.

We first tried the standard Gopher filters for repeated text, but they rejected ghazals by Mir and Ghalib (every couplet repeats a refrain), Quran translations and good Wikipedia articles. Urdu naturally repeats phrases like کیا جاتا ہے, and Gopher's limits were tuned on English. We therefore measured the same statistics on 59,564 Wikipedia, Wikisource and Wikibooks documents and set our limits at the 99th percentile of this good Urdu. Edited sources only get basic checks, while web sources also get these repetition limits.

| Repetition check | Gopher limit | Our limit |
|---|---:|---:|
| most common 2, 3 and 4 word phrase | 0.20, 0.18, 0.16 | 0.25, 0.33, 0.29 |
| text inside repeated 5 and 10 word phrases | 0.15, 0.10 | 0.40, 0.16 |

**Deduplication.** We removed exact duplicates by hashing and near duplicates with MinHash (5 word shingles, 112 hashes in 14 bands), written ourselves with numpy and run across all 6.2 million documents at once.

| Step | Removed (MB) |
|---|---:|
| Boilerplate, navigation and non Urdu lines | 944.1 |
| Personal data | 3.2 |
| Document quality filters | 741.1 |
| Exact duplicates | 3,039.0 |
| Near duplicates | 5,319.0 |

Deduplication removed 60% of HPLT and 67% of MADLAD because most of their text was already in FineWeb 2, and it removed 40,583 templated stub articles from Wikipedia.

**Splits.** Documents were split 98% / 1% / 1% with random.Random(1337), each ending with `<|endoftext|>`. The training split has 5,137,481 documents, 2.89 billion words and 7,104,555 unique words. Validation and test have about 52,000 documents and 29 million words each.

## 5. Part B: Tokenizer

**Vocabulary.** IDs 0 to 255 are the single bytes, so nothing is ever unknown. ID 256 is `<|endoftext|>`, which is never split or merged. IDs 257 to 49,999 are the 49,743 merges in the order learned.

**Pretokenization.** GPT2's regex uses \\p{L}+ for words. Urdu diacritics are combining marks (\\p{M}), so GPT2 cuts اُردُو into five pieces, and BPE can never merge across those cuts. Our pattern is:

```
'(?i:[sdmt]|ll|ve|re)| ?[\p{L}\p{M}][\p{L}\p{M}\u200c]*| ?\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

It keeps English contractions, treats letters, diacritics and ZWNJ as one word with its leading space (as in GPT2), splits every digit into its own pretoken because one digit per token works best for models under a billion parameters, and groups punctuation with any following newline.

**Training.** The reference version recounts every pair after every merge. The fast version counts each distinct word once with 28 processes, keeps an index from each pair to the words containing it so only those words are updated after a merge, and finds the best pair with a max heap whose stale entries are checked when popped. Ties are broken by merging the greater pair, compared as tuples of bytes, in both versions.

**Testing.** 62 automated tests check the vocabulary layout, the special token, tie breaking, decode(encode(text)) == text on emoji, English, newlines, the empty string and random Unicode, every normalization rule, and that both trainers learn identical merges. On a 1 MB sample of train.txt the reference version took 477 seconds and the fast version 0.3 seconds, with identical merges.

| Full training run | Value |
|---|---|
| Training text | train.txt, 24.1 GB, 3.16 billion pretokens, 8.0 million distinct |
| Time | 21.0 minutes (8.5 counting, 12.5 merging) |
| Machine | Intel Core i9 14900HX laptop, 32 threads, 32 GB RAM, Windows 11, Python 3.12 |

**Encoding.** encode_corpus.py encoded train.txt into 3,287,361,459 tokens in 5.1 minutes and val.txt into 33,159,178 tokens, an average of 7.33 bytes per token. We checked that the largest ID is 49,999, that val.bin has exactly one end of text token per document, and that decoding gives back the original text byte for byte.

## 6. Part C, Question 1: What did the merges learn?

The first merges rebuild single Urdu letters from their two bytes, and the first whole word, ␣کے, appears at merge 27. Below, ␣ is a space and hex values are bytes that are not complete characters.

| # | Token | # | Token | # | Token | # | Token | # | Token |
|---:|---|---:|---|---:|---|---:|---|---:|---|
| 1 | ا | 11 | ن | 21 | س | 31 | ␣ن | 41 | ق |
| 2 | ی | 12 | 0xd8 a7 d8 | 22 | ␣س | 32 | ␣ت | 42 | ٹ |
| 3 | 0x20 d8 | 13 | ل | 23 | ھ | 33 | ب | 43 | ␣و |
| 4 | ک | 14 | م | 24 | د | 34 | ان | 44 | ␣ہے |
| 5 | 0x20 d9 | 15 | ں | 25 | ␣ب | 35 | ۔ | 45 | ف |
| 6 | ر | 16 | ␣م | 26 | گ | 36 | 0x20 d8 a7 d8 | 46 | ␣کر |
| 7 | و | 17 | ␣ا | 27 | ␣کے | 37 | ␣ج | 47 | ع |
| 8 | ہ | 18 | ت | 28 | ␣کی | 38 | ار | 48 | وں |
| 9 | ے | 19 | ␣ہ | 29 | ور | 39 | ␣د | 49 | پ |
| 10 | ␣ک | 20 | یں | 30 | ␣پ | 40 | ␣میں | 50 | ال |

| Merge | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 30,000 | 35,000 | 40,000 | 45,000 |
|---|---|---|---|---|---|---|---|---|---|
| Token | ␣دانش | ␣اِل | ائیدہ | ␣توڑتے | یاب | بہادر | ␣القص | ␣سلوواک | ␣دیتاہوں |

33 of the first 100 merges complete an Arabic script letter, so the tokenizer first learns the alphabet. Some early merges such as merge 3 (space plus the lead byte 0xd8) are not valid UTF8 on their own and only serve as building blocks; just 56 tokens (0.11%) stay invalid in the final vocabulary. The first words are the most common function words: ␣کے at 27, ␣کی at 28, ␣میں at 40 and ␣ہے at 44. Later merges form content words like ␣دانش (wisdom), and merge 10,000 keeps a zer inside ␣اِل, showing that diacritics stay with their word.

The 20 longest tokens (13 to 17 characters) include English words (cryptocurrencies, International), Arabic phrases with full diacritics such as الْمُؤْمِنِیْنَ, runs of dots from tables of contents, and compounds written without spaces like لاہورہائیکورٹ and خیبرپختونخواہ. The last group shows space omission, a known Urdu habit where writers drop spaces after letters that do not join forward.

## 7. Part C, Question 2: Comparison with existing tokenizers

We compared against GPT2, cl100k (GPT4) and o200k (GPT4o) through tiktoken, which the brief allows for this part only, on test.txt and seven hand picked inputs.

&#91;embedded content: comparison of four tokenizers

On test.txt our tokenizer averages 7.12 bytes per token against 5.23 for o200k, 1.98 for cl100k and 1.39 for GPT2, so a model using it fits about 36% more Urdu into the same context window than with o200k. The gap is largest on diacritics (2.00 tokens per word against 4.50 for o200k and 8.29 for GPT2) and on personal names (1.26 against 2.35), because names like جناح and ایدھی became single tokens. We lose on Urdu mixed with English, Roman Urdu, and numbers, explained in Section 8.

## 8. Part C, Question 3: Inputs our tokenizer handles badly

| Input | Example | Tokens per word |
|---|---|---:|
| Roman Urdu | Aap kaise hain? Main theek hoon, shukriya. | 2.67 (o200k 1.89) |
| Arabic code points | كتاب اور كهانا يهاں ركها ہے | 3.50 |
| Numbers and dates | 11 اکتوبر 2026 کو ڈالر کی قیمت 281.45 روپے | 2.50 (o200k 2.17) |

**Roman Urdu** is Urdu written in English letters. We kept only Arabic script Urdu in the corpus, so words like aap and shukriya break into one to three letter pieces, while o200k learned a huge amount of Latin text.

**Urdu typed with Arabic code points** looks normal on screen, but our normalizer converted these letters before training, so the tokenizer falls back to raw bytes like 0xd9 0x83 for Arabic kaf. After running normalize() the same sentence costs 1.33 tokens per word, so prompts must always be normalized first.

**Numbers** cost one token per digit by design, so a phone number costs twelve tokens. We accept this because single digit tokens help small models learn arithmetic and keep about a thousand vocabulary slots free for Urdu words.

## 9. Conclusion

We now have 3.29 billion training tokens of clean Urdu and a tokenizer that represents Urdu about 26% more efficiently than GPT4o's tokenizer. Our biggest improvements came from reading the data rather than writing more code, and many English defaults (GPT2's regex, Gopher's thresholds, NFKC) needed changes for Urdu. For Assignment 2 we plan to train a GPT style model of about 120 to 220 million parameters with the Muon optimizer and a constant then decaying learning rate, giving more weight to our cleanest sources near the end of training, and to report validation bits per byte.

## 10. References

1. Sennrich, Haddow and Birch (2016). [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). ACL.
2. Rust et al. (2021). [How Good is Your Tokenizer?](https://arxiv.org/abs/2012.15613) ACL.
3. Petrov et al. (2023). [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425). NeurIPS.
4. Dagan, Synnaeve and Rozière (2024). [Getting the most out of your tokenizer for pretraining and domain adaptation](https://arxiv.org/abs/2402.01035). ICML.
5. Yang et al. (2025). [Number Cookbook: Number Understanding of Language Models and How to Improve It](https://arxiv.org/abs/2411.03766). ICLR.
6. Regmi, Pudasaini and Pun (2026). [Vowel Signs Are Not Letters](https://arxiv.org/abs/2608.26449).
7. Inoue et al. (2026). [Do Diacritics Matter?](https://aclanthology.org/2026.findings-eacl.22/) Findings of EACL.
8. Rae et al. (2021). [Scaling Language Models: Methods, Analysis and Insights from Training Gopher](https://arxiv.org/abs/2112.11446).
9. Penedo et al. (2024). [The FineWeb Datasets](https://arxiv.org/abs/2406.17557).
10. Penedo et al. (2025). [FineWeb2: One Pipeline to Scale Them All](https://arxiv.org/abs/2506.20920).
11. Durrani and Hussain (2010). [Urdu Word Segmentation](https://aclanthology.org/N10-1077). NAACL.
12. Naqvi et al. (2026). [UrduLM: A Resource Efficient Monolingual Urdu Language Model](https://arxiv.org/abs/2601.17664).

## Appendix: Deliverables

The LMS archive contains normalize.py, bpe.py (BPETokenizer), train_tokenizer.py, encode_corpus.py, the collection and cleaning scripts, the tokenizer with all 49,743 merges in order (artifacts/urdu_bpe_50k.json), DATA_CARD.md, report.pdf, README.md with the rebuild commands, 62 tests, and the crawl evidence logs. train.txt, val.txt, test.txt, train.bin and val.bin are in the [shared drive folder](https://drive.google.com/drive/folders/1OILdOvAOzwMP5oOT8TVbpmCCFXzPRS_6?usp=drive_link), together with SHA256 checksums.
