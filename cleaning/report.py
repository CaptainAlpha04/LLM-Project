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
_URDU_WORD = regex.compile(r"^[\p{L}\p{M}\u200c]+$")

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


LICENCE_SHORT = {
    "scraped_news": "VOA: public domain; others: (c) publishers, robots.txt obeyed",
    "makhzan": "free for R&D; no republishing",
    "wikisource": "CC BY-SA 4.0 / PD", "wikipedia": "CC BY-SA 4.0, GFDL",
    "wikibooks": "CC BY-SA 4.0", "wikiquote": "CC BY-SA 4.0",
    "fineweb2": "ODC-By 1.0 + CC ToU", "hplt3": "CC0 packaging + CC/IA ToU", "madlad": "ODC-By 1.0 + CC ToU",
}
URL_SHORT = {
    "scraped_news": "6 news/blog sites (table below)",
    "makhzan": "github.com/zeerakahmed/makhzan",
    "wikisource": "dumps.wikimedia.org/urwikisource", "wikipedia": "dumps.wikimedia.org/urwiki",
    "wikibooks": "dumps.wikimedia.org/urwikibooks", "wikiquote": "dumps.wikimedia.org/urwikiquote",
    "fineweb2": "hf.co/datasets/HuggingFaceFW/fineweb-2 (urd_Arab)",
    "hplt3": "data.hplt-project.org/three (urd_Arab, bins 10+9)",
    "madlad": "hf.co/datasets/allenai/MADLAD-400 (ur clean)",
}
SITE_URL = {"voa": "urduvoa.com", "express": "express.pk", "ary": "urdu.arynews.tv",
            "dailypakistan": "dailypakistan.com.pk", "nawaiwaqt": "nawaiwaqt.com.pk", "humsub": "humsub.com.pk"}


def crawl_evidence() -> list[tuple[str, int, int, float, str, str]]:
    """Per-site (site, pages ok, robots-disallowed, MB text, first, last) from the crawl logs."""
    rows = []
    for site_dir in sorted(Path("data/raw/scrape").glob("*")):
        log = site_dir / "crawl_log.jsonl"
        if not log.exists():
            continue
        ok = disallowed = tb = 0
        first = last = ""
        for line in log.open(encoding="utf-8"):
            r = json.loads(line)
            first = first or r["fetched_at"]
            last = r["fetched_at"]
            ok += r.get("status") == 200
            disallowed += r.get("robots") == "disallowed"
            tb += r.get("text_bytes", 0)
        rows.append((site_dir.name, ok, disallowed, tb / MB, first[:16], last[:16]))
    return rows


def build(counts_path: Path | None) -> str:
    manifest = _load(FINAL / "manifest.json")
    totals = manifest.get("totals", {})
    rows, steps = [], Counter()
    for src in SOURCES:
        f = _load(WORK / "stats" / f"filter_{src.name}.json")
        d = _load(WORK / "stats" / f"dedup_{src.name}.json")
        if not f or src.excluded:
            continue
        final_bytes = sum(totals.get(sp, {}).get(f"bytes_{src.name}", 0) for sp in ("train", "val", "test"))
        rows.append((src, f, d, final_bytes))
        for k, v in f.items():
            if k.startswith("bytes_line_") or k.startswith("bytes_doc_"):
                steps[k] += v
        steps["bytes_normalization"] += f.get("bytes_raw", 0) - f.get("bytes_normalized", 0)
        steps["bytes_exact_dup"] += d.get("bytes_exact_dup", 0)
        steps["bytes_near_dup"] += d.get("bytes_near_dup", 0)

    o = ["# DATA_CARD: Urdu pretraining corpus (CS 417, Assignment 1)\n\n"]
    o.append("## Sources\n\n| Source | Genre | Where | Licence / terms | Collected | Raw MB | Final MB | Docs |\n"
             "|---|---|---|---|---|---:|---:|---:|\n")
    raw_total = clean_total = 0
    for src, f, d, final_bytes in rows:
        raw_total += f.get("bytes_raw", 0)
        clean_total += final_bytes
        o.append(f"| {src.name} | {src.genre} | {URL_SHORT.get(src.name, src.url)} | "
                 f"{LICENCE_SHORT.get(src.name, src.licence)} | {COLLECTED.get(src.name, '')} | "
                 f"{_mb(f.get('bytes_raw', 0))} | {_mb(final_bytes)} | {d.get('docs_after_dedup', 0):,} |\n")
    o.append(f"| **total** | 7 genres | | | | **{_mb(raw_total)}** | **{_mb(clean_total)}** | |\n\n")

    ev = crawl_evidence()
    if ev:
        o.append("**Own collection** (evidence: `data/raw/scrape/<site>/crawl_log.jsonl` + raw HTML):\n\n"
                 "| Site | Pages | robots-blocked | Text MB | Crawled (UTC) |\n|---|---:|---:|---:|---|\n")
        for site, ok, dis, mb, first, last in ev:
            o.append(f"| {SITE_URL.get(site, site)} | {ok:,} | {dis} | {mb:.1f} | {first} to {last[11:]} |\n")
        o.append(f"| **total** | {sum(r[1] for r in ev):,} | | **{sum(r[3] for r in ev):.1f}** | |\n\n")

    o.append("**Excluded after review:** FinePDFs / FinePDFs-Edu (79-89% VLM-OCR hallucinations, broken RTL text "
             "layers), Urdu-News-1M (punctuation stripped), BBC Urdu / XL-Sum and Rekhta (terms forbid it), "
             "Glot500 / MaLA (sentence-level MT noise). Nothing is redistributed; `data/` stays private.\n\n")

    o.append("**Large files** (train/val/test text, train.bin, val.bin, raw crawl HTML, SHA-256 sums): "
             "[shared drive folder](https://drive.google.com/drive/folders/1OILdOvAOzwMP5oOT8TVbpmCCFXzPRS_6?usp=drive_link).\n\n")
    o.append("## Corpus totals\n\n| Split | MB | Documents | Words |\n|---|---:|---:|---:|\n")
    for sp in ("train", "val", "test"):
        t = totals.get(sp, {})
        o.append(f"| {sp} | {_mb(t.get('bytes', 0))} | {t.get('docs', 0):,} | {t.get('words', 0):,} |\n")
    if counts_path and counts_path.exists():
        # Self-written pickle from train_tokenizer.py on this machine (trusted).
        with counts_path.open("rb") as fh:
            counts = pickle.load(fh)
        unique = {w.lstrip(" ") for w in counts if _URDU_WORD.match(w.lstrip(" "))}
        o.append(f"\nUnique words in train (letter-only, leading space removed): **{len(unique):,}**. ")
    o.append(f"Split by document 98/1/1 with `random.Random({manifest.get('seed', 1337)})`; "
             "`<|endoftext|>` after every document.\n\n")

    doc_total = sum(v for k, v in steps.items() if k.startswith("bytes_doc_"))
    top_doc = sorted(((v, k.removeprefix("bytes_doc_")) for k, v in steps.items() if k.startswith("bytes_doc_")),
                     reverse=True)[:3]
    norm = steps.get("bytes_normalization", 0)
    o.append("## Cleaning steps (in order) and what each removed\n\n| Step | Removed MB | What |\n|---|---:|---|\n")
    o.append("| 1 extract | n/a | HTML (trafilatura), wiki markup (mwparserfromhell + regex), XML / parquet fields |\n")
    o.append(f"| 2 normalise | {_mb(max(norm, 0))} | net {'+' if norm < 0 else '-'}{_mb(abs(norm))} MB: removals "
             "(tatweel, bidi / zero-width chars, space runs) offset by ligature expansion (e.g. U+FDFA) |\n")
    o.append(f"| 3 boilerplate lines | {_mb(steps.get('bytes_line_boilerplate', 0))} | line seen in >= 10 docs of a source |\n")
    o.append(f"| 3 UI lines | {_mb(steps.get('bytes_line_ui_phrase', 0))} | short share / subscribe / copyright lines |\n")
    o.append(f"| 3 non-Urdu lines | {_mb(steps.get('bytes_line_not_urdu', 0))} | < 50% Arabic-script letters (code-mixing kept) |\n")
    o.append(f"| 3 PII | {_mb(steps.get('bytes_line_pii', 0))} | e-mails, URLs, phone numbers |\n")
    o.append(f"| 3 doc quality | {_mb(doc_total)} | " + ", ".join(f"{k} {_mb(v)}" for v, k in top_doc)
             + "; web thresholds = p99 of curated Urdu |\n")
    o.append(f"| 4 exact dedup | {_mb(steps.get('bytes_exact_dup', 0))} | xxh64 of cleaned text, across all sources |\n")
    o.append(f"| 4 near dedup | {_mb(steps.get('bytes_near_dup', 0))} | MinHash 5-gram shingles, 14x8 bands; curated sources win |\n\n")

    o.append("## Known gaps and biases\n\n")
    if clean_total:
        shares = sorted(((final, src.name) for src, _, _, final in rows), reverse=True)
        top = ", ".join(f"{n} {final / clean_total:.0%}" for final, n in shares[:4])
        o.append(f"* **Web text dominates** ({top}): news, religion and commerce are over-represented; fiction, "
                 "science and conversation are thin.\n")
    o.append("* **Time:** FineWeb-2 ends Apr 2024, HPLT late 2024; our crawl adds 2025-26 news (VOA archive ends Mar 2025).\n"
             "* **Register / region:** formal Pakistani written Urdu dominates; Indian, colloquial and social-media Urdu "
             "are thin; Roman Urdu is excluded by design.\n"
             "* **Literature** comes mainly from Wikisource and Makhzan (small).\n"
             "* **Residual noise:** some machine-translated web pages and Persian / Arabic quotations in religious text.\n"
             "* **Normalisation** (ASCII digits, Urdu yeh/kaf/heh) makes raw Arabic-code-point text out-of-distribution; "
             "apply `normalize()` to prompts.\n")
    return "".join(o)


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
