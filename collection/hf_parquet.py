"""Convert published Hugging Face parquet corpora into interim shards.

Works for any parquet dataset with a text column. Extra columns that are
useful downstream (e.g. FineWeb-2's ``language_score`` and
``minhash_cluster_size``) are kept under ``doc["meta"]``.

Usage::

    python -m collection.hf_parquet "data/raw/fineweb2/data/urd_Arab/train/*.parquet" \\
        --source fineweb2 --out data/interim/fineweb2 --keep language_score minhash_cluster_size date
"""

from __future__ import annotations

import argparse
import glob
import sys

import pyarrow.parquet as pq
from tqdm import tqdm

from collection.common import ShardWriter


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern", help="glob of parquet files")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--url-col", default="url")
    ap.add_argument("--title-col", default=None)
    ap.add_argument("--keep", nargs="*", default=[], help="extra columns kept in doc['meta']")
    args = ap.parse_args()

    files = sorted(glob.glob(args.pattern))
    if not files:
        raise SystemExit(f"no files match {args.pattern}")

    n = 0
    with ShardWriter(args.out) as w:
        for path in files:
            pf = pq.ParquetFile(path)
            cols = [c for c in {args.text_col, args.id_col, args.url_col, args.title_col, *args.keep}
                    if c and c in pf.schema_arrow.names]
            for batch in tqdm(pf.iter_batches(batch_size=20_000, columns=cols),
                              total=pf.metadata.num_row_groups, desc=path.rsplit("/", 1)[-1]):
                rows = batch.to_pylist()
                for row in rows:
                    text = row.get(args.text_col) or ""
                    if not text:
                        continue
                    n += 1
                    w.write({
                        "id": f"{args.source}-{row.get(args.id_col) or n}",
                        "source": args.source,
                        "url": row.get(args.url_col) or "",
                        "title": row.get(args.title_col) or "" if args.title_col else "",
                        "text": text,
                        "meta": {k: row.get(k) for k in args.keep if k in row},
                    })
    print(f"{args.source}: {w.docs:,} docs, {w.text_bytes / 2**30:,.2f} GiB of text")


if __name__ == "__main__":
    main()
