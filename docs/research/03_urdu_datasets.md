# Research: Urdu pretraining corpora (verified survey, 2026-10-11)

> Each entry was checked against its dataset card / HF API file listing / paper / robots.txt. "Stated" = number given by the source; "Files" = on-disk size measured from the HF API. **UNVERIFIED** = could not confirm. All subsets are Arabic-script Urdu (Roman-Urdu configs excluded).

## 1. Large web corpora (mostly Common Crawl derived → heavy mutual overlap)

| Dataset | Urdu config | Urdu size | Licence | Notes |
|---|---|---|---|---|
| **FineWeb-2 v2.1.1** `HuggingFaceFW/fineweb-2` | `urd_Arab` | **2.73B words, 4.81M docs, 21.4 GB text**, 6.4 GiB parquet; `urd_Arab_removed` 3.39M docs | ODC-By 1.0 + CC ToU | 96 CC snapshots 2013–Apr 2024; GlotLID, per-language filters, global MinHash dedup; keeps `language_score`, `minhash_cluster_size`. **Best-documented pipeline.** |
| **FineTranslations** `HuggingFaceFW/finetranslations` | `urd_Arab` | 4.79M docs, 36.3 GB | ODC-By | FineWeb-2 Urdu translated to English by Gemma-3-27B; keeps original Urdu (`og_full_text`) and an **`edu_score` 0–4** → a FineWeb-Edu-style quality label for almost every FineWeb-2 Urdu doc. |
| **HPLT v3.0** `HPLT/HPLT3.0`, files at `data.hplt-project.org/three/sorted/urd_Arab*` | `urd_Arab` | **7.21M docs, 19.25B chars**, 10.05 GB zstd | CC0 packaging | Internet Archive + CC 2012–2024; trafilatura; OpenLID-2; **sorted into WDS quality bins** (bin 10 = 16 MB, 9 = 2.11 GB, 8 = 4.13 GB, 7 = 2.44 GB, …). |
| HPLT v2.0 cleaned | `urd_Arab` | 3.19M docs, 2.13B words | CC0 packaging | Superseded by v3. |
| **MADLAD-400** `allenai/MADLAD-400` | `ur` | clean 467K docs / 2.7B chars (1.31 GB gz); noisy 967K docs | ODC-By | CC to Aug 2022; manual audit "ur: ok". |
| CulturaX `uonlp/CulturaX` (gated) | `ur` | 2.76M docs, 2.70B tokens | mC4 + OSCAR terms | Mostly overlaps FineWeb-2/MADLAD. |
| mC4 | `ur` | 3.78 GB gz | ODC-By | Noisy; superseded. |
| OSCAR-23.01 | `ur_meta` | 887K docs | CC0 packaging | Gated, access suspended; inside CulturaX. |
| CC-100 | `ur` | 730M tokens | "no IP claimed" | Line-level, 2018 crawl. Low priority. |
| GlotCC-V1, Glot500-c, MaLA | | | | Small / sentence-level / aggregators with MT spam. **Avoid.** |
| FineWeb2-HQ | none | | | No Urdu subset. |

## 2. Curated / non-web

| Dataset | Urdu part | Size | Licence | Notes |
|---|---|---|---|---|
| **FinePDFs** `HuggingFaceFW/finepdfs` | `urd_Arab` | **118,768 docs, 4.23B tokens, 4.10 GB** | ODC-By | Books, legal, government, education PDFs; long docs; little overlap with HTML corpora. |
| **FinePDFs-Edu** `HuggingFaceFW/finepdfs-edu` | `urd_Arab` | 14,778 docs, 0.65 GB parquet | ODC-By | Top 10% by an edu classifier (Qwen3-235B annotations). **High value for annealing.** |
| Sangraha `ai4bharat/sangraha` | `verified/urd`, `unverified/urd`, `synthetic/urd_Arab` | verified 3.66B tokens (12.8 GB) | CC-BY-4.0 | Verified includes noisy OCR and some Persian → re-run language ID. Synthetic = translationese. |
| IndicCorp v2 `ai4bharat/IndicCorpV2` | `data/ur.txt` | 5.59 GB text | CC-0 | Indic news crawl, line format. |
| Aya Collection | `urdu` | 4.46M rows | Apache-2.0 | Instruction pairs → SFT, not pretraining. |

## 3. Classic / small corpora (incl. those in the brief)

| Corpus | Size | Licence | Verdict |
|---|---|---|---|
| Urdu Wikipedia (dump 2026-10-01, 477 MB bz2) | 305k articles after our filter | CC BY-SA 4.0 | Use. High quality. |
| Wikisource / Wikibooks / Wikiquote | 10.5 / 1.6 / 1.0 MB bz2 | CC BY-SA | Tiny, clean. (No Urdu Wikinews.) |
| UFAL Urdu Monolingual Corpus | 95.4M tokens, 5.46M sentences | CC BY-NC-SA 3.0 | 2014, sentence-level. Medium. |
| Urdu News Dataset 1M (Mendeley) | 1.04M articles | non-commercial research | **Punctuation stripped and آ flattened to ا** → teaches broken text. Avoid. |
| **Makhzan** (github.com/zeerakahmed/makhzan) | 6.26M words, editorially curated | free to use, **not to be republished** | Excellent; upsample, never publish. |
| XL-Sum Urdu | 84.6k BBC articles | CC BY-NC-SA; BBC copyright | BBC forbids dataset creation → skip. |
| Rekhta | — | ToS forbids non-UI access and redistribution | **Do not scrape.** |

## 4. What recent Urdu LLMs used

| Model | Data |
|---|---|
| **Qalb** (Llama-3.1-8B CPT, [arXiv 2601.08141](https://arxiv.org/abs/2601.08141)) | 9.09 GB / 1.97B tokens: BBC Urdu, Jang, Dunya, UrduPoint, Islamic books, Rekhta, Makhzan + English replay. Not released. |
| **Alif-1.0-8B** ([arXiv 2510.09051](https://arxiv.org/abs/2510.09051)) | Urdu Wikipedia only for CPT; Urdu-Instruct (51.7k) for SFT. |
| **UrduLLaMA 1.0** ([arXiv 2502.16961](https://arxiv.org/abs/2502.16961)) | 1.08B tokens after dedup (in-house + CC-100, OSCAR, XL-Sum, Leipzig). |
| ALIF Urdu Corpus (Orature AI) | 33 GB described; only a 5k-row preview released. |
| **UrduLM** ([arXiv 2601.17664](https://arxiv.org/abs/2601.17664)) | 33 GB incl. translated FineWeb-Edu. |

## 5. robots.txt of Urdu news sites (fetched 2026-10-11)

robots.txt is a crawling convention, not a licence: all sites except VOA are copyrighted. We keep crawled text private and never redistribute it.

| Site | Rules for `*` | Verdict |
|---|---|---|
| BBC Urdu | Header: "No scraping… no use for training… no datasets"; blocks AI crawlers | **Do not scrape** |
| **VOA Urdu** (urduvoa.com) | Article pages `/a/...` allowed | **Public domain** (VOA-produced text); drop AP/AFP/Reuters-credited items. Archive frozen since ~Mar 2025. |
| Express (express.pk) | Empty disallow | Allowed |
| Dawn News Urdu | Disallows print, archive, search | Articles allowed |
| Geo Urdu | `Allow: /` | Allowed |
| Jang | Empty disallow | Allowed |
| Independent Urdu / Urdu News | `Crawl-delay: 10` | Allowed, slowly |
| ARY, Dunya, Samaa, Aaj | Allow (minus admin/search) | Allowed |
| Daily Pakistan, Nawa-i-Waqt, Naya Daur | Explicitly allow AI crawlers | Allowed |
| Humsub (blogs) | `Crawl-delay: 20` | Allowed, slowly |
| DW Urdu, UrduPoint, 92 News | Could not fetch / Cloudflare | UNVERIFIED → skip |

## 6. Overlap and dedup

FineWeb-2, HPLT, MADLAD, CulturaX, mC4, OSCAR, CC-100 and FineTranslations all derive from Common Crawl. FinePDFs, Sangraha-verified, IndicCorp, Makhzan, Wikipedia and our own scrape are the complementary ones. → Global MinHash dedup in source-priority order (curated first, crawl last).

## 7. Recommended mix (survey's recommendation; our final mix is in `docs/high_level_plans/`)

FineWeb-2 (core, quality-ranked via FineTranslations `edu_score`) + HPLT v3 top WDS bins + Wikimedia ×2 + FinePDFs/FinePDFs-Edu + own scrape (VOA + permissive outlets) + MADLAD clean (new docs only) + Makhzan ×3–4. Leave out Urdu-News-1M, Glot500/MaLA, Sangraha-synthetic, BBC/XL-Sum/Rekhta.
