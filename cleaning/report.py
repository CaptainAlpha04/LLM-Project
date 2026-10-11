"""Build ``DATA_CARD.md`` from the pipeline's stats files.

Reads ``data/work/stats/{filter,dedup}_<source>.json``, ``data/final/manifest.json``
and (optionally) the tokenizer's pre-token counts, and writes the tables the
brief asks for: sources (URL, licence, collection date, raw and cleaned size),
corpus totals (MB, documents, words, unique words), every cleaning step with
how much text it removed, and known gaps and biases.

Usage::

    python -m cleaning.report --counts artifacts/urdu_bpe_50k.counts.pkl --out DATA_CARD.md
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import regex

from cleaning.filters import CURATED, WEB
from cleaning.sources import SOURCES
from cleaning.pipeline import FINAL, WORK

MB = 2**20
_URDU_WORD = regex.compile(r"^[\p{L}\p{M}‌]+$")

COLLECTED = {
    "scraped_news": "2026-10-11 (crawl)",
    "makhzan": "2026-10-11 (git HEAD)",
    "wikisource": "2026-10-01 dump", "wikipedia": "2026-10-01 dump",
    "wikibooks": "2026-10-01 dump", "wikiquote": "2026-10-01 dump",
    "finepdfs_edu": "2026-10-11 (v1.5)", "finepdfs": "2026-10-11 (v1.5)",
    "fineweb2": "2026-10-11 (v2.1.1)", "hplt3": "2026-10-11 (v3.0)", "madlad": "2026-10-11",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _mb(x: float) -> str:
    return f"{x / MB:,.1f}"


def build(counts_path: Path | None) -> str:
    manifest = _load(FINAL / "manifest.json")
    totals = manifest.get("totals", {})
    rows, steps = [], Counter()
    for src in SOURCES:
        f = _load(WORK / "stats" / f"filter_{src.name}.json")
        d = _load(WORK / "stats" / f"dedup_{src.name}.json")
        if not f:
            continue
        final_bytes = sum(totals.get(split, {}).get(f"bytes_{src.name}", 0) for split in ("train", "val", "test"))
        rows.append((src, f, d, final_bytes))
        for k, v in f.items():
            if k.startswith("bytes_line_") or k.startswith("bytes_doc_"):
                steps[k] += v
        steps["bytes_normalization"] += f.get("bytes_raw", 0) - f.get("bytes_normalized", 0)
        steps["bytes_exact_dup"] += d.get("bytes_exact_dup", 0)
        steps["bytes_near_dup"] += d.get("bytes_near_dup", 0)

    out = ["# DATA_CARD: Urdu pretraining corpus (CS 417, Assignment 1)\n\n"]
    out.append("## Sources\n\n| Source | Genre | URL | Licence / terms | Collected | Raw (MB) | Cleaned (MB) | Docs kept |\n"
               "|---|---|---|---|---|---:|---:|---:|\n")
    raw_total = clean_total = 0
    for src, f, d, final_bytes in rows:
        raw_total += f.get("bytes_raw", 0)
        clean_total += final_bytes
        out.append(f"| {src.name} | {src.genre} | {src.url} | {src.licence} | {COLLECTED.get(src.name, '')} | "
                   f"{_mb(f.get('bytes_raw', 0))} | {_mb(final_bytes)} | {d.get('docs_after_dedup', 0):,} |\n")
    out.append(f"| **total** | | | | | **{_mb(raw_total)}** | **{_mb(clean_total)}** | |\n\n")
    out.append("Raw = extracted plain text before our cleaning (HTML/wiki markup already stripped). "
               "No corpus text is redistributed; everything stays inside the course.\n\n")

    excluded = [s for s in SOURCES if s.excluded]
    if excluded:
        out.append("### Evaluated and excluded\n\n| Source | URL | Why |\n|---|---|---|\n")
        for s in excluded:
            out.append(f"| {s.name} | {s.url} | {s.excluded} |\n")
        out.append("\nAlso excluded after review (see docs/research/03_urdu_datasets.md): Urdu-News-1M "
                   "(punctuation stripped), BBC Urdu / XL-Sum (BBC forbids dataset creation), Rekhta (terms "
                   "forbid non-UI access), Glot500/MaLA (sentence-level MT noise), Sangraha-synthetic "
                   "(translationese).\n\n")
    out.append("## Corpus totals\n\n| Split | MB | Documents | Words |\n|---|---:|---:|---:|\n")
    for split in ("train", "val", "test"):
        t = totals.get(split, {})
        out.append(f"| {split} | {_mb(t.get('bytes', 0))} | {t.get('docs', 0):,} | {t.get('words', 0):,} |\n")
    if counts_path and counts_path.exists():
        # Self-written pickle from train_tokenizer.py on this machine (trusted).
        with counts_path.open("rb") as fh:
            counts = pickle.load(fh)
        unique = {w.lstrip(" ") for w in counts if _URDU_WORD.match(w.lstrip(" "))}
        out.append(f"\nUnique words in `train.txt` (letter-only pre-tokens, leading space removed): **{len(unique):,}**.\n")
    out.append(f"\nSplit: by document, 98 / 1 / 1, `random.Random({manifest.get('seed', 1337)})`; "
               "`<|endoftext|>` after every document.\n\n")

    out.append("## Cleaning steps and what each removed\n\n| Step | Removed (MB) | Notes |\n|---|---:|---|\n")
    notes = {
        "bytes_normalization": "Unicode normalisation (normalize.py): invisible chars, tatweel, whitespace runs",
        "bytes_line_boilerplate": "lines repeated in >= 10 documents of the same source",
        "bytes_line_ui_phrase": "short navigation / share / copyright lines",
        "bytes_line_not_urdu": "lines with < 50% Arabic-script letters (code-mixed lines kept)",
        "bytes_line_pii": "e-mails, URLs, phone numbers scrubbed",
        "bytes_exact_dup": "exact duplicate documents (xxh64)",
        "bytes_near_dup": "near duplicates (MinHash, 5-gram, 14x8 bands)",
    }
    for k in ["bytes_normalization", "bytes_line_boilerplate", "bytes_line_ui_phrase", "bytes_line_not_urdu",
              "bytes_line_pii"]:
        out.append(f"| {k.removeprefix('bytes_')} | {_mb(steps.get(k, 0))} | {notes[k]} |\n")
    for k in sorted(x for x in steps if x.startswith("bytes_doc_")):
        out.append(f"| {k.removeprefix('bytes_')} | {_mb(steps[k])} | document quality filter |\n")
    for k in ["bytes_exact_dup", "bytes_near_dup"]:
        out.append(f"| {k.removeprefix('bytes_')} | {_mb(steps.get(k, 0))} | {notes[k]} |\n")
    out.append("\nFilter profiles: *curated* sources get only sanity checks "
               f"(min {CURATED.min_words} words, stop-word ratio >= {CURATED.min_stopword_ratio}); *web* sources add "
               f"repetition filters calibrated at the p99 of curated Urdu (top-2/3/4-gram {WEB.max_top_2gram_frac}/"
               f"{WEB.max_top_3gram_frac}/{WEB.max_top_4gram_frac}, dup-5/10-gram {WEB.max_dup_5gram_frac}/"
               f"{WEB.max_dup_10gram_frac}).\n\n")

    out.append("## Known gaps and biases\n\n")
    if clean_total:
        shares = sorted(((final, src.name, src.genre) for src, _, _, final in rows), reverse=True)
        top = ", ".join(f"{n} {final / clean_total:.0%}" for final, n, _ in shares[:4])
        out.append(f"* **Web text dominates** ({top}). Common Crawl Urdu over-represents news, religion and "
                   "e-commerce, and under-represents fiction, science and conversation.\n")
    out.append("* **Time**: FineWeb-2 stops at April 2024 and HPLT v3 in late 2024; our own crawl adds 2025–2026 news. "
               "VOA Urdu stopped publishing in March 2025.\n"
               "* **Region and register**: Pakistani formal written Urdu dominates; Indian Urdu, colloquial and "
               "social-media Urdu are thin; Roman Urdu is excluded by design.\n"
               "* **Literature**: classical poetry and prose come mainly from Wikisource and Makhzan (small).\n"
               "* **Residual noise**: OCR errors in PDF-derived text (FinePDFs), occasional Persian/Arabic passages "
               "in religious text, machine-translated pages in web crawls.\n"
               "* **Normalisation choices** (ASCII digits, Urdu yeh/kaf/heh, kept diacritics) mean raw "
               "text typed with Arabic code points looks out-of-distribution to the model.\n")
    return "".join(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", type=Path, default=Path("artifacts/urdu_bpe_50k.counts.pkl"))
    ap.add_argument("--out", type=Path, default=Path("DATA_CARD.md"))
    args = ap.parse_args()
    args.out.write_text(build(args.counts), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
