"""Streaming helpers for the large ``train.txt`` / ``val.txt`` files.

The corpus files store documents back to back, each followed by
``<|endoftext|>``. Reading them in chunks that end exactly after an
``<|endoftext|>`` marker is safe for both counting and encoding, because the
special token is a hard boundary that no pre-token or merge ever crosses:
the chunked result is identical to processing the whole file at once.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from bpe import EOT

_EOT_BYTES = EOT.encode("utf-8")


def iter_chunks(path: str | Path, chunk_bytes: int = 16 << 20) -> Iterator[str]:
    """Yield decoded text chunks of roughly ``chunk_bytes`` that end on a
    document boundary (right after ``<|endoftext|>``).

    If a single document is larger than ``chunk_bytes`` the chunk simply
    grows until the next marker (or EOF), so no document is ever split.
    """
    buf = b""
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk_bytes)
            if not block:
                break
            buf += block
            cut = buf.rfind(_EOT_BYTES)
            if cut == -1:
                continue  # keep reading: no complete document yet
            cut += len(_EOT_BYTES)
            yield buf[:cut].decode("utf-8")
            buf = buf[cut:]
    if buf:
        yield buf.decode("utf-8")
