"""Convert HPLT v3.0 ``urd_Arab`` shards (``*.jsonl.zst``) to interim shards.

HPLT v3 sorts each language into Web-Docs-Scorer (WDS) quality bins
(``10_1`` is the best, then ``9_1``, ...). We download only the top bins,
keep documents HPLT itself marked ``filter == "keep"``, and record the bin
and crawl timestamp in ``meta`` for later quality-aware sampling.

Licence: CC0 for the packaging; the text is as crawled (Common Crawl and
Internet Archive terms apply). Used for coursework only, not redistributed.

Usage::

    python -m collection.hplt data/raw/hplt3/10_1.jsonl.zst data/raw/hplt3/9_1.jsonl.zst \\
        --out data/interim/hplt3
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import zstandard
from tqdm import tqdm

from collection.common import ShardWriter


def iter_records(path: Path):
    with path.open("rb") as fh:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        for line in reader:
            yield json.loads(line)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("data/interim/hplt3"))
    args = ap.parse_args()
    skipped = 0
    with ShardWriter(args.out) as w:
        for path in args.files:
            wds_bin = path.name.split("_", 1)[0]
            for rec in tqdm(iter_records(path), desc=path.name):
                if rec.get("filter", "keep") != "keep" or not rec.get("text"):
                    skipped += 1
                    continue
                w.write({"id": f"hplt3-{rec.get('id')}", "source": "hplt3", "url": rec.get("u", ""),
                         "title": "", "text": rec["text"],
                         "meta": {"wds_bin": int(wds_bin), "ts": rec.get("ts", ""),
                                  "crawl_id": rec.get("crawl_id", ""),
                                  "cluster_size": rec.get("cluster_size")}})
    print(f"hplt3: {w.docs:,} docs, {w.text_bytes / 2**30:,.2f} GiB ({skipped:,} skipped)")


if __name__ == "__main__":
    main()
