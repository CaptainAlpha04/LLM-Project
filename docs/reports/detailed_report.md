# CS 417 Assignment 1: Urdu BPE Tokenizer from Scratch

Oct 11, 2026 · @Ali

## National University of Sciences and Technology (NUST)

**School of Electrical Engineering and Computer Science (SEECS)**

**Department of Computing**

**CS 417: Large Language Models (2+1), Spring 2026**

**Assignment 1: Build an Urdu BPE Tokenizer from Scratch**

CLO 3: Develop and apply LLM based solutions for practical NLP problems using suitable interaction and adaptation strategies.

|  | Name | Class | Qalam ID |
| --- | --- | --- | --- |
| Group member 1 | Muhammad Ali Imran | BSCS 13E, Group 2 | 455280 |
| Group member 2 | Muhammad Waleed | BSCS 13C, Group 2 | 455706 |

**Submitted to:** Naima Iltaf

**Date of submission:** 11 October 2026

## 1. Summary

We built a 23.4 GB clean Urdu corpus and a 50,000 token byte level BPE tokenizer written completely by us in plain Python. On our held out test set the tokenizer needs 1.17 tokens per Urdu word, which is 26% fewer tokens than the GPT4o tokenizer (o200k) and about 5 times fewer than GPT2.

The brief asked for at least 500 MB of text and suggested aiming for 1 GB. We collected text from 9 sources in 7 genres, cleaned it, removed duplicates, and ended up with 2.89 billion words in the training split. We also collected 97.9 MB ourselves by crawling six Urdu news and blog websites while following their robots.txt rules, which is almost double the 50 MB the brief asks for.

| What the brief asked for | What we delivered |
| --- | --- |
| At least 500 MB of cleaned Urdu, aim for 1 GB | 23,393 MB after cleaning and deduplication (train 22,927 MB, val 231 MB, test 235 MB) |
| At least 3 sources and 2 genres | 9 sources and 7 genres |
| At least 50 MB collected ourselves | 97.9 MB from 35,034 pages on 6 websites |
| Byte level BPE, no tokenizer libraries, exactly 50,000 tokens | 256 bytes, the special token at ID 256 and 49,743 merges, using only the standard library and regex |
| Fast version must learn the same merges as the reference version | Identical merges on a 1 MB sample, and the fast version was about 1,600 times faster |
| Fast version must finish on the full train.txt | Finished in 21.0 minutes on 24.1 GB of text |
| train.bin and val.bin as uint16 | 3,287,361,459 and 33,159,178 tokens |

The most important lesson was that data quality decisions matter more than code. Two standard tools we expected to use, the Gopher style text filters and the FinePDFs dataset, would have hurt our corpus, and we only found this by looking at real samples.

## 2. Introduction

The goal of this assignment is to build the two things every language model needs before training can start: a large clean text corpus and a tokenizer that fits the language. Both of them are the inputs to Assignment 2, where we train a GPT style model, so every weakness here would carry forward.

GPT2's tokenizer was trained mostly on English. Urdu letters take two bytes each in UTF8, so GPT2 breaks most Urdu words into many small byte pieces. A tokenizer trained on Urdu should learn whole Urdu words and common word parts instead, which means the model sees more text in the same context window and learns more from the same amount of compute.

The assignment has three parts, and this document follows the same order:

1. **Part A, corpus.** Collect and clean at least 500 MB of Urdu from at least three sources, collect at least 50 MB ourselves, normalize the Unicode with our own function, remove non Urdu lines and duplicates, and split by document into 98% train, 1% validation and 1% test.
2. **Part B, tokenizer.** Write byte level BPE ourselves with a reference version and a fast version, train it to exactly 50,000 tokens, and encode the corpus into train.bin and val.bin.
3. **Part C, analysis.** Study what the merges learned, compare against GPT2 and a modern multilingual tokenizer, and report inputs that our tokenizer handles badly.

Before writing any code we read recent research on tokenization for Urdu and Arabic script languages, on Urdu datasets, and on training small language models. Many of our decisions below come from that reading, and the papers are listed in the references.

We also asked our instructor about the rule that every line must be our own work. It means that no tokenizer or Urdu NLP library may be used inside the tokenizer and the normalizer. We followed this strictly: bpe.py and normalize.py only use the Python standard library and the regex module.

## 3. Part A: Building the corpus

We used 9 sources. Curated and edited text was given the highest priority and web crawls the lowest, so that when the same article appeared twice we kept the cleaner copy.

### 3.1 Sources we used

| Source | Genre | Licence or terms | Raw MB | Final MB | Documents |
| --- | --- | --- | --: | --: | --: |
| Our own news crawl | news, blogs | VOA is public domain, other sites are owned by their publishers and crawled under robots.txt | 99.1 | 95.6 | 30,552 |
| Makhzan | literature, essays | free for research, must not be republished | 55.6 | 53.3 | 6,162 |
| Urdu Wikisource | literature, poetry | CC BY SA 4.0 and public domain | 42.6 | 42.2 | 10,870 |
| Urdu Wikipedia (October 2026 dump) | encyclopedia | CC BY SA 4.0 and GFDL | 514.2 | 457.0 | 263,333 |
| Urdu Wikibooks | educational | CC BY SA 4.0 | 5.5 | 5.3 | 299 |
| Urdu Wikiquote | quotations | CC BY SA 4.0 | 1.3 | 1.3 | 698 |
| FineWeb 2 (urd\_Arab) | web | ODC By 1.0 and Common Crawl terms | 20,614.6 | 19,004.3 | 4,513,081 |
| HPLT v3 (quality bins 10 and 9) | web | CC0 packaging, Common Crawl and Internet Archive terms | 7,651.1 | 2,626.4 | 269,381 |
| MADLAD 400 (Urdu clean split) | web | ODC By 1.0 and Common Crawl terms | 4,440.3 | 1,108.0 | 147,614 |
| **Total** | 7 genres |  | **33,424.3** | **23,393.3** | **5,241,990** |

We picked these sources for different reasons:

- **FineWeb 2** is the largest and best documented Urdu web corpus available. Hugging Face already ran language identification, per language quality filters and deduplication on it, and its Urdu part has 2.73 billion words.
- **HPLT v3** adds Internet Archive crawls and Common Crawl snapshots up to late 2024, which is newer than FineWeb 2. It is sorted into quality bins, so we only downloaded the two best bins.
- **Wikipedia, Wikisource, Wikibooks and Wikiquote** are edited text with good spelling and grammar. Wikisource also gives us classical poetry by Ghalib and Mir.
- **Makhzan** is a small corpus of essays and articles that were edited by hand and shared with permission from the writers.
- **Our own crawl** adds 2025 and 2026 news that none of the published corpora contain.

No corpus text is published anywhere. The data folder is ignored by git, as the brief requires.

### 3.2 Our own collection (97.9 MB)

We wrote our own crawler (collection/scrape\_news.py) instead of using a ready made tool, so we could enforce the brief's rules in code:

- It downloads each site's robots.txt first and checks every single URL against it before fetching.
- It waits at least 1 second between requests to the same site, or longer if robots.txt asks for it. Humsub asks for 20 seconds and we followed that.
- It only follows article links listed in the site's own sitemaps, so it never touches login pages, comments or user profiles. This also means no personal data is collected.
- It only follows links on the same website, follows redirects by hand so every hop is checked again, and refuses responses larger than 20 MB. We added these protections after a security review of our own code.
- It visits the newest articles first, because FineWeb 2 stops in April 2024.
- For Voice of America we dropped any article credited to AP, AFP or Reuters, because only VOA's own text is in the public domain.

| Website | Type | Pages fetched | Text MB |
| --- | --- | --: | --: |
| urduvoa.com (Voice of America) | news, public domain | 8,544 | 30.1 |
| express.pk | news | 6,807 | 19.6 |
| dailypakistan.com.pk | news | 7,940 | 19.4 |
| nawaiwaqt.com.pk | news | 6,530 | 14.0 |
| urdu.arynews.tv | news | 4,823 | 11.2 |
| humsub.com.pk | opinion blogs | 390 | 3.7 |
| **Total** |  | **35,034** | **97.9** |

The crawl ran on 11 October 2026 and robots.txt blocked zero of the URLs we requested. As evidence, we kept a log line for every request (URL, time, HTTP status, bytes, robots decision) and the raw HTML of every page in data/raw/scrape.

### 3.3 Sources we looked at and rejected

- **FinePDFs and FinePDFs Edu.** On paper this was a great source of books and government documents. When we read samples, 79% to 89% of the Urdu documents were produced by a vision OCR model that made up fluent looking but meaningless sentences, and the rest had broken right to left text with reversed word order. Small models are very sensitive to noisy data, so we excluded both.
- **Urdu News Dataset (1 million articles).** All punctuation was removed and آ was flattened to ا, so a model trained on it would learn broken text.
- **BBC Urdu and XL Sum.** BBC's robots.txt says clearly that its content must not be used to build datasets or train AI models.
- **Rekhta.** Its terms of use forbid accessing content in any way other than through its website.
- **Glot500 and MaLA.** These are sentence level collections with a lot of machine translated spam.

## 4. Part A: Cleaning the corpus

Our cleaning pipeline turned 33.4 GB of extracted text into 23.4 GB of clean, unique Urdu. Most of the removed text, 8.4 GB, was duplicates, because the three web corpora are all built from Common Crawl and overlap heavily.

### 4.1 Extracting plain text

Each source needed its own extractor, and they all write the same simple format (one JSON document per line) so the later steps do not care where the text came from.

- **Wikimedia dumps:** we stream the XML, skip redirects and non article pages, remove references, tables, file links and categories with regular expressions, and then strip the remaining wiki markup with mwparserfromhell. We also cut everything after headings like حوالہ جات and بیرونی روابط (references and external links). For encyclopedia sources we put the article title on the first line.
- **News pages:** trafilatura extracts the main article text and drops menus, adverts and share buttons. We keep the raw HTML too, so we could extract again later. We actually did this once, when we noticed that trafilatura's strict mode returned nothing for express.pk pages.
- **Published corpora:** we read the text fields from parquet or JSON files. MADLAD stores line breaks as the two characters backslash and n, so we converted those back into real newlines.

### 4.2 Urdu normalization (normalize.py)

The same Urdu word is often typed with different code points that look identical on screen. Our normalize() function maps each variant to one canonical form so that the tokenizer does not waste vocabulary on duplicates.

| Problem | What we do | Why |
| --- | --- | --- |
| Arabic yeh ي and alef maksura ى | map to Urdu yeh ی (U+06CC) | required by the brief |
| Arabic kaf ك | map to Urdu kaf ک (U+06A9) | required by the brief |
| Arabic heh ه and Arabic ae ە | map to gol heh ہ (U+06C1); do chashmi heh ھ is kept separate | they are different letters in Urdu, ھ marks aspiration as in بھی |
| Teh marbuta ة | map to Urdu ۃ | same letter in Urdu spelling |
| Arabic presentation forms (U+FB50 to U+FEFF), common when text is copied from PDFs | expand each one to its base letters | we do this one character at a time, because full NFKC would also change things like …, ½ and full width characters |
| Hamza combinations | NFC composition, then ی + hamza becomes ئ | so ہ with hamza becomes ۂ as one code point |
| Tatweel (U+0640) | remove | it only stretches letters visually |
| Zero width joiner, direction marks, byte order mark, soft hyphen | remove | invisible and meaningless in text |
| ZWNJ (U+200C) | keep it where it stops two letters from joining, remove it everywhere else | see below |
| Digits | Urdu ۰ to ۹ and Arabic ٠ to ٩ become ASCII 0 to 9 | ASCII is the most common form in modern Urdu news, and one set of digits means fewer wasted tokens |
| Diacritics (zabar, zer, pesh, shadda) | keep | they are rare but carry meaning in poetry and religious text, and the brief asks us to measure them |
| Whitespace | non breaking and other spaces become a normal space, runs are collapsed, lines are trimmed, blank lines removed |  |

**Our ZWNJ decision.** Urdu uses ZWNJ on purpose to stop a letter from joining the next one inside a compound word, so deleting it would change how the word looks. We keep it in those places, and our pretokenizer treats it as part of the word. But ZWNJ has no effect next to a space or punctuation, or after letters like ا د ر و ے that never join forward anyway. In those positions it would only create a duplicate spelling, so we remove it.

We also made sure normalize() is idempotent, which means running it twice gives the same result as running it once. Normalization is kept outside the tokenizer, as the brief requires.

### 4.3 Filtering lines and documents

For each line we remove boilerplate (a line that appears in 10 or more documents of the same source), short lines with phrases like مزید پڑھیں or شیئر کریں (read more, share), and lines where fewer than half of the letters are in Arabic script. English words inside an Urdu sentence are kept, as the brief asks. We also remove email addresses, URLs and phone numbers.

For whole documents we first tried the well known Gopher quality filters, which reject documents with too much repeated text. When we looked at what they rejected, we found ghazals by Mir and Ghalib (every couplet repeats the same refrain, called the radif), Quran translations, and good Wikipedia articles. Urdu prose naturally repeats short phrases like کیا جاتا ہے, and Gopher's thresholds were tuned on English.

So we measured these statistics on 59,564 documents from Wikipedia, Wikisource and Wikibooks and set our limits at the 99th percentile of this known good Urdu. We also split sources into two profiles:

- **Curated sources** (Wikimedia, Makhzan, our crawl) only get basic sanity checks, like a minimum length and enough common Urdu words.
- **Web sources** also get the repetition checks, with our calibrated limits.

| Repetition check | Gopher limit | Our limit (curated Urdu, 99th percentile) |
| --- | --: | --: |
| most common 2 word phrase | 0.20 | 0.25 |
| most common 3 word phrase | 0.18 | 0.33 |
| most common 4 word phrase | 0.16 | 0.29 |
| text inside repeated 5 word phrases | 0.15 | 0.40 |
| text inside repeated 10 word phrases | 0.10 | 0.16 |

We also check that at least a few percent of the words are common Urdu function words like ہے, کے and میں. This removes Persian and Arabic text, which uses the same script but almost none of these words.

### 4.4 Removing duplicates

We removed exact duplicates with a hash of the cleaned text, and near duplicates with MinHash. MinHash compares documents by their overlapping 5 word phrases using 112 hash functions in 14 bands, the same settings as FineWeb. We wrote it ourselves with numpy. The dedup ran across all 6.2 million documents from all sources at once, and when two documents matched, the one from the higher priority source was kept.

### 4.5 What each step removed

| Step | Removed (MB) | Notes |
| --- | --: | --- |
| Unicode normalization | net +15.3 | small removals, outweighed by expanding ligatures such as ﷺ into full words |
| Boilerplate lines | 810.5 | menus, footers, repeated notices |
| Navigation and share lines | 28.5 |  |
| Non Urdu lines | 105.1 |  |
| Personal data | 3.2 | emails, URLs, phone numbers |
| Document quality filters | 741.1 | mostly repeated 10 word passages (590.7) |
| Exact duplicates | 3,039.0 |  |
| Near duplicates | 5,319.0 |  |

The dedup numbers were interesting. It removed 60% of HPLT and 67% of MADLAD, because most of their text was already in FineWeb 2. It also removed 40,583 Wikipedia pages, which were mostly bot generated stub articles about villages that all share the same template.

### 4.6 Splits

We split by document, not by line, using random.Random(1337), into 98% train, 1% validation and 1% test. Every document ends with <|endoftext|>. Because near duplicates were removed before splitting, the same article cannot appear in both train and test.

| Split | Size (MB) | Documents | Words |
| --- | --: | --: | --: |
| train.txt | 22,926.9 | 5,137,481 | 2,885,345,555 |
| val.txt | 231.2 | 52,324 | 29,084,980 |
| test.txt | 235.2 | 52,185 | 29,604,920 |

The training split has 7,104,555 unique words. The full data card, with every source, licence and cleaning step, is in DATA\_CARD.md.

## 5. Part B: The tokenizer

Our BPETokenizer class in bpe.py follows the specification exactly and trained on the full 24.1 GB train.txt in 21 minutes on a laptop CPU.

### 5.1 Vocabulary layout

| IDs | Meaning |
| --- | --- |
| 0 to 255 | the 256 single bytes, so any string can be encoded and there is never an unknown token |
| 256 | < |
| 257 to 49,999 | the 49,743 merges, in the order they were learned |

The tokenizer is saved as JSON with the regex pattern, the special token and the merges in order (artifacts/urdu\_bpe\_50k.json). We also write a human readable .vocab file that shows every token next to its text.

### 5.2 Pretokenization for Urdu

GPT2's pattern uses \\p{L}+ for words. Urdu diacritics are combining marks (\\p{M}), not letters, so GPT2 cuts اُردُو into five pieces at its diacritics. ZWNJ has the same problem. Since BPE can never merge across a pretoken boundary, this would put a permanent floor on how well the tokenizer can do on Urdu. Our pattern is:

```
'(?i:[sdmt]|ll|ve|re)| ?[\p{L}\p{M}][\p{L}\p{M}\u200c]*| ?\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Reading it from left to right:

1. **English contractions** like 's and 'll, case insensitive, so code mixed English behaves like it does in English tokenizers.
2. **Words.** An optional leading space, then a letter or a combining mark, then any run of letters, combining marks and ZWNJ. This keeps every Urdu word whole, with its diacritics. As in GPT2, the leading space belongs to the word that follows it.
3. **Single digits.** Each digit is its own pretoken. A 2025 ICLR paper (Number Cookbook) found that one digit per token works best for models under a billion parameters, and it also stops the vocabulary from memorizing thousands of random numbers.
4. **Punctuation runs** such as ، ۔ ؟ and quotes, together with any newlines right after them, so a sentence end plus line break can become one token.
5. **Whitespace,** handled the same way as GPT2 and GPT4.

On our test set our pattern gives 1.125 pretokens per word compared with 1.132 for GPT2's pattern. The difference looks small, but it comes exactly from the words GPT2 cuts apart: words with diacritics, ZWNJ, and names.

### 5.3 Training: reference version and fast version

The **reference version** (train\_reference) keeps every pretoken as a separate list of bytes and recounts every adjacent pair after every merge. It is simple and clearly correct, but slow.

The **fast version** (train\_from\_counts) uses the three optimizations from the brief plus one more:

1. **Count each distinct word once.** Words are counted in parallel with 28 worker processes, and each word's pairs are weighted by its frequency. Our training text has 3.16 billion pretokens but only 8.0 million distinct ones.
2. **Update only the words that changed.** We keep an index from each pair to the words that contain it. After a merge we only revisit those words and adjust the pair counts up or down. The index uses compact integer arrays, which cut its memory use about ten times compared with Python sets.
3. **Cache encodings.** When encoding the corpus, each distinct word is encoded only once and then looked up.
4. **A max heap with lazy deletion.** Finding the most frequent pair would normally need a scan over all pairs. Instead we keep a heap. Entries can go stale, but a stale entry always overestimates, so when we pop one we just check its real count and push it back if it changed.

**Tie breaking.** When two pairs have the same count, the brief says to merge the greater pair, comparing the pairs as tuples of bytes. The heap pops the smallest item, so we wrapped the byte tuple in a small class that reverses the comparison. The reference version uses Python's max with the key (count, left bytes, right bytes), and both versions must agree.

### 5.4 Testing and verification

We wrote 62 automated tests with pytest. They check:

- that کتاب starts as eight byte tokens, and the vocabulary size is exactly as requested
- that <|endoftext|> always gets ID 256 and never appears in a merge
- tie breaking on a small example where three pairs have the same count
- that decode(encode(text)) == text for emoji, English, newlines, control characters, the empty string, and 200 random Unicode strings
- that the fast and reference trainers learn identical merges on synthetic corpora designed to have many ties
- every normalization rule, and that normalize() is idempotent

On a 1 MB sample of the real train.txt, the reference version took 477.1 seconds and the fast version 0.3 seconds, and they produced **identical merges**.

### 5.5 Training on the full corpus

| Item | Value |
| --- | --- |
| Training text | data/final/train.txt, 24,107,368,994 bytes |
| Pretokens | 3,157,380,323 total, 8,009,052 distinct |
| Counting (28 processes) | 8.5 minutes |
| Merging (single process) | 12.5 minutes |
| **Total wall clock time** | **21.0 minutes** |
| Machine | laptop with Intel Core i9 14900HX (32 threads), 32 GB RAM, Windows 11, Python 3.12.13 |

The first merge was the two bytes of ا (alif), which appears 1.27 billion times in the corpus. The first 1,000 merges took most of the merge time because each one touches millions of words, while the last 40,000 merges took under two minutes together.

## 6. Encoding the corpus

We encoded train.txt into 3,287,361,459 tokens and val.txt into 33,159,178 tokens, saved as flat numpy uint16 arrays (train.bin is 6.2 GB). That is an average of 7.33 bytes, or about 4 Urdu letters, per token.

encode\_corpus.py reads the file in chunks that always end right after an <|endoftext|> marker. Since no token or merge can cross that marker, encoding the chunks separately gives exactly the same result as encoding the whole file at once. 28 worker processes encode the chunks, each with its own word cache, and the results are written back in the original order. Encoding train.txt took 5.1 minutes.

We checked the output in four ways:

- The largest token ID in both files is 49,999, which fits in uint16.
- val.bin contains exactly 52,324 end of text tokens, one for each validation document.
- Decoding the first validation document from val.bin gives back the original text byte for byte. It turned out to be a 2026 news article from our own crawl.
- On a small test corpus, the .bin produced by the parallel encoder matched tok.encode() of the whole file exactly.

The next assignment can load these files directly with numpy.memmap.

## 7. Part C, Question 1: What did the merges learn?

The early merges mostly rebuild single Urdu letters from their two UTF8 bytes, and the first whole word, ␣کے, appears at merge 27. In the tables, ␣ stands for a space and hex values like 0xd8 are bytes that are not complete characters on their own.

### 7.1 Merges 1 to 50

| # | Left | Right | New token | Type |
| --: | --- | --- | --- | --- |
| 1 | 0xd8 | 0xa7 | ا | letter |
| 2 | 0xdb | 0x8c | ی | letter |
| 3 | ␣ | 0xd8 | 0x20 d8 | partial |
| 4 | 0xda | 0xa9 | ک | letter |
| 5 | ␣ | 0xd9 | 0x20 d9 | partial |
| 6 | 0xd8 | 0xb1 | ر | letter |
| 7 | 0xd9 | 0x88 | و | letter |
| 8 | 0xdb | 0x81 | ہ | letter |
| 9 | 0xdb | 0x92 | ے | letter |
| 10 | ␣ | ک | ␣ک |  |
| 11 | 0xd9 | 0x86 | ن | letter |
| 12 | ا | 0xd8 | 0xd8 a7 d8 | partial |
| 13 | 0xd9 | 0x84 | ل | letter |
| 14 | 0xd9 | 0x85 | م | letter |
| 15 | 0xda | 0xba | ں | letter |
| 16 | 0x20 d9 | 0x85 | ␣م |  |
| 17 | ␣ | ا | ␣ا |  |
| 18 | 0xd8 | 0xaa | ت | letter |
| 19 | ␣ | ہ | ␣ہ |  |
| 20 | ی | ں | یں |  |
| 21 | 0xd8 | 0xb3 | س | letter |
| 22 | 0x20 d8 | 0xb3 | ␣س |  |
| 23 | 0xda | 0xbe | ھ | letter |
| 24 | 0xd8 | 0xaf | د | letter |
| 25 | 0x20 d8 | 0xa8 | ␣ب |  |
| 26 | 0xda | 0xaf | گ | letter |
| 27 | ␣ک | ے | ␣کے | first whole word |
| 28 | ␣ک | ی | ␣کی | word |
| 29 | و | ر | ور |  |
| 30 | 0x20 d9 | 0xbe | ␣پ |  |
| 31 | 0x20 d9 | 0x86 | ␣ن |  |
| 32 | 0x20 d8 | 0xaa | ␣ت |  |
| 33 | 0xd8 | 0xa8 | ب | letter |
| 34 | ا | ن | ان |  |
| 35 | 0xdb | 0x94 | ۔ | letter (full stop) |
| 36 | ␣ | 0xd8 a7 d8 | 0x20 d8 a7 d8 | partial |
| 37 | 0x20 d8 | 0xac | ␣ج |  |
| 38 | ا | ر | ار |  |
| 39 | 0x20 d8 | 0xaf | ␣د |  |
| 40 | ␣م | یں | ␣میں | word |
| 41 | 0xd9 | 0x82 | ق | letter |
| 42 | 0xd9 | 0xb9 | ٹ | letter |
| 43 | 0x20 d9 | 0x88 | ␣و |  |
| 44 | ␣ہ | ے | ␣ہے | word |
| 45 | 0xd9 | 0x81 | ف | letter |
| 46 | ␣ک | ر | ␣کر | word |
| 47 | 0xd8 | 0xb9 | ع | letter |
| 48 | و | ں | وں |  |
| 49 | 0xd9 | 0xbe | پ | letter |
| 50 | ا | ل | ال |  |

### 7.2 Every 5,000th merge

| # | Left | Right | New token |
| --: | --- | --- | --- |
| 5,000 | ␣دان | ش | ␣دانش |
| 10,000 | ␣اِ | ل | ␣اِل |
| 15,000 | ائی | دہ | ائیدہ |
| 20,000 | ␣توڑ | تے | ␣توڑتے |
| 25,000 | ی | اب | یاب |
| 30,000 | بہ | ادر | بہادر |
| 35,000 | ␣الق | ص | ␣القص |
| 40,000 | ␣سلو | واک | ␣سلوواک |
| 45,000 | ␣دی | تاہوں | ␣دیتاہوں |

### 7.3 What we noticed

- **Rebuilding letters.** Merge 1 joins the two bytes of ا, the most common letter. 33 of the first 100 merges complete an Arabic script letter. Every Urdu letter starts with one of four lead bytes (0xD8 to 0xDB), so these merges are basically the tokenizer learning the alphabet before it can learn words.
- **Tokens that are not valid UTF8.** Some early merges join a space to a lead byte without its second byte, like merge 3 (space + 0xd8). These only make sense as building blocks for later merges. In the final vocabulary only 56 tokens (0.11%) are invalid UTF8 on their own, so almost all of them were later used inside complete tokens.
- **First whole word.** ␣کے (the possessive marker "of") at merge 27, then ␣کی at 28, ␣میں ("in") at 40 and ␣ہے ("is") at 44. These are the most frequent Urdu function words, which is what BPE should learn first.
- **Later merges** build whole content words and common endings, like ␣دانش (wisdom) at 5,000 and the verb form ␣توڑتے (breaking) at 20,000. Merge 10,000 keeps a zer diacritic inside the token ␣اِل, which shows that our regex lets diacritics stay with their word.

### 7.4 The 20 longest tokens

| Token | Characters | Comment |
| --- | --: | --- |
| ␣cryptocurrencies | 17 | English inside Urdu web text |
| ␣الْمُؤْمِنِیْنَ | 16 | Arabic phrase with full diacritics, from religious text |
| ................ | 16 | dot leaders from tables of contents |
| ۔۔۔۔۔۔۔۔۔۔۔۔۔۔۔۔ | 16 | the same idea with the Urdu full stop |
| ␣کشمیرمیڈیاسروس | 15 | "Kashmir Media Service" typed without spaces |
| ␣الْمُؤْمِنِینَ | 15 | spelling variant of the second token |
| ␣کاربوہائیڈریٹس | 15 | carbohydrates, an English loanword |
| ␣انسائیکلوپیڈیا | 15 | encyclopedia, very common in Wikipedia |
| ␣cryptocurrency | 15 | English |
| ␣International | 14 | English |
| ␣انٹرپرینیورشپ | 14 | entrepreneurship |
| ␣لاہورہائیکورٹ | 14 | "Lahore High Court" without spaces |
| ␣انانکارپوریٹڈ | 14 | "incorporated" |
| ␣غیرجانبدارانہ | 14 | impartial |
| ␣پارلیمنٹیرینز | 14 | parliamentarians |
| ␣السَّمَاوَاتِ | 14 | Arabic with diacritics |
| ␣کاربوہائیڈریٹ | 14 | carbohydrate |
| ␣خیبرپختونخواہ | 14 | Khyber Pakhtunkhwa without spaces |
| ␣پارلیمنٹرینز | 13 | spelling variant of parliamentarians |
| ␣إِبْرَاہِیمَ | 13 | Ibrahim with full diacritics |

The longest tokens tell us a lot about the data. Several are compounds written without spaces, like لاہورہائیکورٹ, which is a known Urdu problem called space omission: letters that do not join forward make words look separated even without a space, so some writers leave the space out. Others come from Quran and Hadith text with full diacritics, from English loanwords, and from dot leaders in web pages. None of them are errors in our tokenizer, but they show that a small part of the vocabulary is spent on web artifacts.

## 8. Part C, Question 2: Comparison with existing tokenizers

On real Urdu our tokenizer needs fewer tokens than every other tokenizer we tested, and on diacritics and personal names it needs less than half of what o200k needs. We compared against GPT2, cl100k (GPT4) and o200k (GPT4o, a modern multilingual tokenizer), loaded through tiktoken, which the brief allows for this part only. We measured tokens per whitespace word on test.txt and on seven inputs we picked by hand, one for each category in the brief.

&#91;embedded content: analysis/results/analysis.json · test.txt (first 20 MB, 2.5M words) and 7 hand picked inputs · tiktoken used only for comparison\]

On test.txt our tokenizer averages 7.12 bytes per token, against 5.23 for o200k, 1.98 for cl100k and 1.39 for GPT2. In practice this means a model using our tokenizer fits about 36% more Urdu into the same context window than a model using o200k, and about 5 times more than GPT2.

The gap is largest exactly where we expected. On text with diacritics GPT2 needs 8.3 tokens per word because its regex cuts words at every diacritic, and o200k needs 4.5, while ours needs 2.0. On personal names ours needs 1.26 against 2.35 for o200k, because names like جناح and ایدھی are common in Pakistani text and became single tokens.

Our tokenizer loses on three inputs: Urdu with English words (1.67 against 1.08 for o200k), Roman Urdu, and numbers and dates. o200k learned from huge amounts of English, while our vocabulary is almost all Urdu, and our regex splits every digit on purpose. Section 9 explains these cases in more detail.

We also measured the inputs before normalization. Only the numbers and dates input changed noticeably (2.88 tokens per word before, 2.50 after), because Urdu digits ۱۵ become ASCII digits our tokenizer has seen more often.

## 9. Part C, Question 3: Inputs our tokenizer handles badly

The three inputs our tokenizer handles worst are Roman Urdu, Urdu typed with Arabic code points, and numbers, and each one comes from a design decision we made on purpose.

| Input | Text (shortened) | Tokens per word | First tokens produced |
| --- | --- | --: | --- |
| Roman Urdu | Aap kaise hain? Main theek hoon, shukriya. | 2.67 (o200k: 1.89) | A · ap · ␣k · a · ise · ␣h · ain · ? · ␣Main · ␣the · e · k |
| Arabic code points | كتاب اور كهانا يهاں ركها ہے | 3.50 | 0xd9 · 0x83 · تاب · ␣اور · 0x20 d9 · 0x83 · 0xd9 · 0x87 · انا |
| Numbers and dates | 11 اکتوبر 2026 کو ڈالر کی قیمت 281.45 روپے | 2.50 (o200k: 2.17) | 1 · 1 · ␣اکتوبر · ⌣2 · 0 · 2 · 6 · ␣کو · ␣ڈالر · ␣کی · ␣قیمت |

**1. Roman Urdu.** This is Urdu written with English letters, which is very common on social media. We kept only Urdu in Arabic script when building the corpus, so the tokenizer only knows Latin letters from the English words that appear inside Urdu text. Words like aap, kaise and shukriya fall apart into one to three letter pieces. o200k does better because it was trained on huge amounts of Latin script text. If Roman Urdu mattered for our model, we would need to add a Roman Urdu source to the corpus.

**2. Urdu typed with Arabic code points.** The words كتاب and كهانا look normal on screen, but they use Arabic kaf, Arabic heh and Arabic yeh instead of the Urdu letters. Our normalizer converted all of these before training, so the tokenizer never saw these byte sequences. It falls back to raw bytes like 0xd9 0x83 for Arabic kaf, while the rest of each word is still recognized (تاب, انا). This is the expected cost of normalization, and the fix is simple: always run normalize() on any text before encoding it, including prompts in Assignment 2. After normalization the same sentence costs 1.33 tokens per word instead of 3.50. It does not reach 1.0 because old text often used Arabic heh ه for both Urdu heh letters. The brief tells us to map it to gol heh ہ, so كهانا becomes کہانا instead of the correct کھانا (food), and that wrong spelling is rare in our corpus.

**3. Numbers and dates.** Our regex puts every digit in its own pretoken, so 2026 always costs four tokens and an eleven digit phone number costs twelve tokens (eleven digits plus the separator). o200k groups digits in threes, so it uses fewer tokens here. We chose single digits because research on number understanding shows that models under a billion parameters learn arithmetic and number formats much better with one digit per token, and our Assignment 2 model will be in that range. It also keeps about a thousand vocabulary slots free for Urdu words instead of memorizing numbers like 2019 or 1947.

We also tested some inputs that are simply outside the corpus, like Hindi in Devanagari script, emoji and URLs. These cost between 3.0 and 6.3 tokens per word, but that is expected for any tokenizer trained on one language, so we did not count them as interesting failures.

## 10. Problems we faced and how we solved them

Most of our time went into problems that did not appear in any tutorial, and each one taught us to check real outputs instead of trusting a tool.

| Problem | How we noticed | What we did |
| --- | --- | --- |
| Gopher filters removed good Urdu, including poetry by Mir and Ghalib | We printed samples of every rejected document type | Calibrated the limits on curated Urdu and used lighter filters for edited sources |
| FinePDFs Urdu text was hallucinated OCR | We read random samples from the middle of documents | Excluded both FinePDFs datasets and wrote down why in the data card |
| Large downloads stopped halfway without any error | File sizes were smaller than the sizes on the server | Wrote a download loop that resumes until the byte size matches exactly |
| The Hugging Face download tool got stuck at 0 bytes | No progress for 30 minutes | Downloaded the parquet files directly over HTTPS instead |
| Worker processes ran out of memory with 26 workers | Even an 8 MB allocation failed | Found that numpy reserved about 770 MB per process for its math library threads. Limiting it to one thread brought each worker down to about 30 MB |
| trafilatura returned empty text for express.pk | Our crawl log showed pages fetched but 0 bytes of text | Added a fallback to its normal mode and extracted the saved HTML again |
| Windows console could not print Urdu | Scripts crashed while printing progress | Set the output encoding to UTF8 in every script |
| Security review of our crawler found it could follow links to other websites and download very large files | Automated review of each commit | Added a same website check, manual redirect checks and size limits |
| A first whole word measure picked ور, which is only part of اور | The answer did not make sense when we read it | Required a leading space and a word from the 1,000 most common words |

We also ran a full test training on 527 MB of Wikipedia before the real run. It finished in 3.5 minutes, which showed us that training on the full 24 GB file was realistic on a laptop.

## 11. Conclusion and plan for Assignment 2

We now have 3.29 billion training tokens of clean Urdu and a tokenizer that represents Urdu about 26% more efficiently than GPT4o's tokenizer, which gives Assignment 2 a strong starting point. Everything can be rebuilt from the code in our repository, and the exact commands are in the appendix.

The main things we learned:

- **Look at the data.** Our two biggest improvements came from reading samples, not from writing more code.
- **Defaults from English do not transfer.** GPT2's regex, Gopher's thresholds and NFKC normalization all needed changes for Urdu.
- **Test against a simple reference.** Having a slow but obviously correct trainer made it easy to trust the fast one.

For Assignment 2 we plan to train a GPT style model of roughly 120 to 220 million parameters on an RTX 5070 laptop GPU. Based on our reading, we will use rotary position embeddings, QK normalization, the Muon optimizer for the weight matrices, and a learning rate schedule that stays constant and then decays linearly to near zero. Near the end of training we plan to give more weight to our cleanest sources (Wikipedia, Wikisource, Makhzan and our news crawl). We will report validation bits per byte as well as loss, because bits per byte can be compared between models that use different tokenizers and loss per token cannot.

## 12. References

**Tokenization**

1. Sennrich, Haddow and Birch (2016). [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). ACL 2016. The original BPE for NLP and the basis of our reference trainer.
2. Rust, Pfeiffer, Vulić, Ruder and Gurevych (2021). [How Good is Your Tokenizer?](https://arxiv.org/abs/2012.15613) ACL 2021. Defines fertility (tokens per word), which we used in Question 2.
3. Petrov, La Malfa, Torr and Bibi (2023). [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425). NeurIPS 2023.
4. Dagan, Synnaeve and Rozière (2024). [Getting the most out of your tokenizer for pretraining and domain adaptation](https://arxiv.org/abs/2402.01035). ICML 2024. Showed that the pretokenization regex and the tokenizer's training data matter.
5. Schmidt et al. (2024). [Tokenization Is More Than Compression](https://arxiv.org/abs/2402.18376). EMNLP 2024.
6. Yang, Hu, Kang, Lin and Zhang (2025). [Number Cookbook: Number Understanding of Language Models and How to Improve It](https://arxiv.org/abs/2411.03766). ICLR 2025. The reason we split digits one by one.
7. Regmi, Pudasaini and Pun (2026). [Vowel Signs Are Not Letters](https://arxiv.org/abs/2608.26449). Shows that regexes without \\p{M} put a floor on fertility for scripts with combining marks.
8. Inoue, Alhafni, Habash and Baldwin (2026). [Do Diacritics Matter?](https://aclanthology.org/2026.findings-eacl.22/) Findings of EACL 2026. Supports keeping natural diacritics.
9. Zouhar et al. (2023). [Tokenization and the Noiseless Channel](https://arxiv.org/abs/2306.16842). ACL 2023. Defines Rényi efficiency.
10. Land and Bartolo (2024). [Fishing for Magikarp: Automatically Detecting Under trained Tokens in Large Language Models](https://arxiv.org/abs/2405.05417). EMNLP 2024. Why boilerplate must be removed before training a tokenizer.
11. Stanford CS336 (2025). [Assignment 1 handout](https://github.com/stanford-cs336/assignment1-basics). Same tie breaking rule as our brief, and ideas for parallel pretokenization.

**Urdu and data**

12. Durrani and Hussain (2010). [Urdu Word Segmentation](https://aclanthology.org/N10-1077). NAACL 2010. Explains space omission and the role of ZWNJ in Urdu.
13. Naqvi et al. (2026). [UrduLM: A Resource Efficient Monolingual Urdu Language Model](https://arxiv.org/abs/2601.17664). The closest recent work to ours.
14. Rae et al. (2021). [Scaling Language Models: Methods, Analysis and Insights from Training Gopher](https://arxiv.org/abs/2112.11446). Source of the Gopher quality filters we started from.
15. Penedo et al. (2024). [The FineWeb Datasets](https://arxiv.org/abs/2406.17557). Our MinHash settings follow this paper.
16. Penedo et al. (2025). [FineWeb2: One Pipeline to Scale Them All](https://arxiv.org/abs/2506.20920). Our largest data source.
17. Kudugunta et al. (2023). [MADLAD 400: A Multilingual and Document Level Large Audited Dataset](https://arxiv.org/abs/2309.04662).
18. [HPLT v3.0 Urdu data](https://data.hplt-project.org/three/sorted/urd_Arab.map), High Performance Language Technologies project.
19. Ahmed. [Makhzan Urdu corpus](https://github.com/zeerakahmed/makhzan).
20. [Wikimedia database dumps for Urdu](https://dumps.wikimedia.org/urwiki/latest/), October 2026.

More detailed notes on these papers are in docs/research in our repository.

## Appendix: Deliverables checklist

Every deliverable in the brief is ready. The code and documents are in the LMS archive and the large data files are on the shared drive.

**In the archive**

| Deliverable from the brief | File in our submission |
| --- | --- |
| Normalizer | normalize.py |
| Tokenizer class | bpe.py (BPETokenizer, with train\_reference and train\_from\_counts) |
| Training script | train\_tokenizer.py |
| Corpus encoder | encode\_corpus.py and corpus\_io.py |
| Collection scripts | collection/ (Wikimedia, parquet, HPLT, MADLAD, Makhzan, our news crawler, quality scores) |
| Cleaning scripts | cleaning/ (pipeline, filters, calibration, MinHash, source list, data card generator) |
| Saved tokenizer with all 49,743 merges in order | artifacts/urdu\_bpe\_50k.json, plus artifacts/urdu\_bpe\_50k.vocab for reading |
| Data card | DATA\_CARD.md |
| Report (at most four pages) | report.pdf (three pages) |
| README with the exact rebuild commands | README.md |
| Tests | tests/ (62 tests) |

**By shared drive link**

| File | Size |
| --- | --: |
| train.txt | 22.9 GB |
| val.txt | 231 MB |
| test.txt | 235 MB |
| train.bin | 6.2 GB (3,287,361,459 tokens) |
| val.bin | 63 MB (33,159,178 tokens) |

Shared drive link: [CS417 A1 Group 2 data folder](https://drive.google.com/drive/folders/1OILdOvAOzwMP5oOT8TVbpmCCFXzPRS_6?usp=drive_link). The folder holds CS417\_A1\_Group2\_455280\_455706\_Drive.zip (13.2 GB), which contains the files above, the raw HTML of our crawl and a SHA256 checksum for every file.

**Rebuilding the tokenizer.** The exact commands are listed step by step in README.md. In short, the corpus is rebuilt by running all stages of cleaning/pipeline.py, the tokenizer is trained with train\_tokenizer.py on data/final/train.txt, and the whole second half of the build (crawl export, cleaning, dedup, split, verification, training, encoding, analysis, data card and report) runs with bash scripts/finish\_a1.sh.
