"""Fetch FineWeb-Edu-style quality scores for FineWeb-2 Urdu documents.

``HuggingFaceFW/finetranslations`` (``urd_Arab``) translated every FineWeb-2
Urdu document to English and scored the translation with the FineWeb-Edu
classifier (``edu_score`` 0-4, ``edu_score_raw`` continuous). Parquet column
projection over HTTP range requests lets us read only the ``id`` and score
columns (a few MB) instead of downloading 34 GB.

The scores are joined to our FineWeb-2 documents by ``id`` (the Common Crawl
record UUID) and used in Assignment 2 to upweight the best web text during
the learning-rate decay. Licence: ODC-By 1.0.

Usage::

    python -m collection.edu_scores --out data/work/edu_scores.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from tqdm import tqdm

REPO = "HuggingFaceFW/finetranslations"
COLUMNS = ["id", "edu_score", "edu_score_raw", "og_language_score"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="urd_Arab")
    ap.add_argument("--out", type=Path, default=Path("data/work/edu_scores.parquet"))
    args = ap.parse_args()

    files = sorted(f.path for f in HfApi().list_repo_tree(REPO, repo_type="dataset",
                   path_in_repo=f"data/{args.config}", recursive=True) if f.path.endswith(".parquet"))
    fs = HfFileSystem()
    tables = []
    for path in tqdm(files, desc="files"):
        with fs.open(f"datasets/{REPO}/{path}", "rb", block_size=4 << 20) as fh:
            tables.append(pq.read_table(fh, columns=COLUMNS))
    table = pa.concat_tables(tables)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.out)
    scores = table.column("edu_score").to_pylist()
    hist = {s: scores.count(s) for s in sorted(set(scores), key=lambda x: (x is None, x))}
    print(f"{len(scores):,} scores -> {args.out}; histogram {hist}")


if __name__ == "__main__":
    main()
