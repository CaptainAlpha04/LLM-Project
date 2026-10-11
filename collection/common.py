"""Shared I/O for collection scripts.

Every source is converted into the same intermediate format before cleaning:
gzip-compressed JSON Lines shards under ``data/interim/<source>/``, one
document per line::

    {"id": "...", "source": "...", "url": "...", "title": "...", "text": "..."}

Keeping sources separate until the cleaning stage lets the data card report
raw and cleaned sizes per source, and lets dedup prefer higher-quality
sources when two documents collide.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

INTERIM_DIR = Path("data/interim")


class ShardWriter:
    """Write documents to numbered ``.jsonl.gz`` shards of bounded size."""

    def __init__(self, out_dir: str | Path, shard_bytes: int = 256 << 20):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_bytes = shard_bytes
        self._index = 0
        self._written = 0
        self._fh: gzip.GzipFile | None = None
        self.docs = 0
        self.text_bytes = 0

    def _open_next(self) -> None:
        if self._fh:
            self._fh.close()
        path = self.out_dir / f"part-{self._index:05d}.jsonl.gz"
        self._fh = gzip.open(path, "wt", encoding="utf-8", compresslevel=3)  # type: ignore[assignment]
        self._index += 1
        self._written = 0

    def write(self, doc: dict) -> None:
        if self._fh is None or self._written >= self.shard_bytes:
            self._open_next()
        line = json.dumps(doc, ensure_ascii=False) + "\n"
        self._fh.write(line)  # type: ignore[union-attr]
        n = len(doc.get("text", "").encode("utf-8"))
        self._written += len(line)
        self.docs += 1
        self.text_bytes += n

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def iter_shards(source_dir: str | Path) -> Iterator[dict]:
    """Yield documents from every shard in ``source_dir`` (sorted order)."""
    for path in sorted(Path(source_dir).glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)


def write_docs(docs: Iterable[dict], out_dir: str | Path) -> tuple[int, int]:
    """Convenience wrapper: write all ``docs``; return (docs, text bytes)."""
    with ShardWriter(out_dir) as w:
        for d in docs:
            w.write(d)
    return w.docs, w.text_bytes
