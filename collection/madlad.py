"""Convert MADLAD-400 ``ur`` (clean split) to interim shards.

MADLAD stores each document as one JSON line whose ``text`` encodes line
breaks as the two characters backslash + ``n``; we turn them back into real
newlines. Licence: ODC-By (Common Crawl terms apply).

Usage::

    python -m collection.madlad data/raw/madlad/ur_clean_0000.jsonl.gz --out data/interim/madlad
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

from tqdm import tqdm

from collection.common import ShardWriter

_ESCAPED_NEWLINE = chr(92) + "n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("data/interim/madlad"))
    args = ap.parse_args()
    n = 0
    with ShardWriter(args.out) as w:
        for path in args.files:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                for line in tqdm(fh, desc=path.name):
                    text = json.loads(line).get("text", "").replace(_ESCAPED_NEWLINE, "\n")
                    if text:
                        n += 1
                        w.write({"id": f"madlad-{n}", "source": "madlad", "url": "", "title": "", "text": text})
    print(f"madlad: {w.docs:,} docs, {w.text_bytes / 2**30:,.2f} GiB")


if __name__ == "__main__":
    main()
