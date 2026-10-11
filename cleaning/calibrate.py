"""Calibrate web-profile repetition thresholds on curated Urdu text.

Gopher's thresholds were tuned on English web pages. Urdu has short words
and very frequent function-word n-grams, so the same numbers reject good
Urdu prose. Here we measure every document metric on curated sources
(Wikipedia, Wikisource, Wikibooks) and report percentiles. A web threshold
is set to ``max(Gopher default, curated p99.5)``: anything that well-edited
Urdu routinely produces is allowed, only extreme outliers are removed.

Usage::

    python -m cleaning.calibrate --sources wikipedia wikisource wikibooks \\
        --compare fineweb2 --max-docs 40000
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cleaning import filters
from cleaning.pipeline import INTERIM, WORK, _doc_text, _iter_docs
from normalize import normalize

METRICS = ["dup_line_char_frac", "top_2gram_frac", "top_3gram_frac", "top_4gram_frac",
           "dup_5gram_frac", "dup_10gram_frac", "stopword_ratio", "mean_word_len", "letter_frac"]
GOPHER = {"dup_line_char_frac": 0.30, "top_2gram_frac": 0.20, "top_3gram_frac": 0.18,
          "top_4gram_frac": 0.16, "dup_5gram_frac": 0.15, "dup_10gram_frac": 0.10}


def _metrics(doc: dict) -> dict | None:
    text = normalize(_doc_text(doc))
    lines = [ln for ln in text.split("\n") if ln and not filters.line_reject_reason(ln)]
    body = "\n".join(lines)
    m = filters.doc_metrics(body)
    return m if m.get("words", 0) >= 30 else None


def collect(sources: list[str], max_docs: int, workers: int) -> dict[str, np.ndarray]:
    docs = itertools.islice(
        (d for s in sources for p in sorted((INTERIM / s).glob("*.jsonl.gz")) for d in _iter_docs(p)),
        max_docs,
    )
    rows = []
    with Pool(workers) as pool:
        for m in pool.imap_unordered(_metrics, docs, chunksize=64):
            if m:
                rows.append(m)
    return {k: np.array([r[k] for r in rows]) for k in METRICS}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=["wikipedia", "wikisource", "wikibooks"])
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--max-docs", type=int, default=40_000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    ref = collect(args.sources, args.max_docs, args.workers)
    cmp = {s: collect([s], args.max_docs, args.workers) for s in args.compare}
    report: dict = {"reference_sources": args.sources, "n_reference_docs": len(ref[METRICS[0]]), "metrics": {}}
    print(f"reference docs: {report['n_reference_docs']:,}")
    print(f"{'metric':<20}{'p50':>8}{'p90':>8}{'p99':>8}{'p99.5':>8}{'gopher':>8}{'chosen':>8}  "
          + "  ".join(f"rej%{s}" for s in cmp))
    for k in METRICS:
        p50, p90, p99, p995 = np.percentile(ref[k], [50, 90, 99, 99.5])
        chosen = max(GOPHER[k], round(float(p995), 3)) if k in GOPHER else None
        row = {"p50": p50, "p90": p90, "p99": p99, "p99.5": p995, "gopher": GOPHER.get(k), "chosen": chosen}
        extra = ""
        if chosen is not None:
            row["ref_reject_pct_gopher"] = float((ref[k] > GOPHER[k]).mean() * 100)
            for s, arr in cmp.items():
                row[f"{s}_reject_pct_chosen"] = float((arr[k] > chosen).mean() * 100)
                extra += f"  {row[f'{s}_reject_pct_chosen']:>8.2f}"
        report["metrics"][k] = {kk: (float(v) if v is not None else None) for kk, v in row.items()}
        print(f"{k:<20}{p50:>8.3f}{p90:>8.3f}{p99:>8.3f}{p995:>8.3f}"
              f"{(GOPHER.get(k) or float('nan')):>8.3f}{(chosen or float('nan')):>8.3f}{extra}")
    out = WORK / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
