"""Encode corpus files to flat ``uint16`` token arrays (``train.bin``, ``val.bin``).

Each worker process loads the tokenizer once and keeps its own per-pre-token
cache, so a word is run through the merge loop at most once per worker.
Chunks end on document boundaries (see :mod:`corpus_io`) and are written in
their original order, so the output equals ``tok.encode(whole_file)``.

Example::

    python encode_corpus.py --tokenizer artifacts/urdu_bpe_50k.json \\
        data/final/train.txt data/final/val.txt
"""

from __future__ import annotations

import os

# numpy's OpenBLAS reserves buffers for every CPU thread in *each* process
# (~770 MB of committed memory per worker on a 32-thread machine). Our worker
# processes never do linear algebra, so pin BLAS to one thread before numpy is
# imported: this drops each worker to ~30 MB and lets 28+ workers run at once.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from bpe import BPETokenizer
from corpus_io import iter_chunks

_tok: BPETokenizer | None = None


def _init(tokenizer_path: str) -> None:
    global _tok
    _tok = BPETokenizer.load(tokenizer_path)


def _encode(text: str) -> tuple[bytes, int]:
    assert _tok is not None
    ids = np.asarray(_tok.encode(text), dtype=np.uint16)
    return ids.tobytes(), len(text.encode("utf-8"))


def encode_file(src: Path, dst: Path, tokenizer: Path, workers: int, chunk_mb: int) -> dict:
    tok = BPETokenizer.load(tokenizer)
    if tok.vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError("vocabulary does not fit in uint16")

    t0 = time.perf_counter()
    n_tokens = n_bytes = 0
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with Pool(workers, initializer=_init, initargs=(str(tokenizer),)) as pool, \
            tmp.open("wb") as out, \
            tqdm(total=src.stat().st_size, unit="B", unit_scale=True, desc=src.name) as bar:
        # imap (not imap_unordered) keeps chunk order.
        for raw, nb in pool.imap(_encode, iter_chunks(src, chunk_mb << 20), chunksize=1):
            out.write(raw)
            n_tokens += len(raw) // 2
            n_bytes += nb
            bar.update(nb)
    os.replace(tmp, dst)

    stats = {
        "source": str(src),
        "output": str(dst),
        "tokens": n_tokens,
        "bytes": n_bytes,
        "bytes_per_token": round(n_bytes / max(n_tokens, 1), 4),
        "seconds": round(time.perf_counter() - t0, 1),
        "dtype": "uint16",
        "tokenizer": str(tokenizer),
    }
    dst.with_suffix(".json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    # Windows consoles default to a legacy code page that cannot print Urdu.
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path, nargs="+", help="text files, e.g. train.txt val.txt")
    ap.add_argument("--tokenizer", type=Path, default=Path("artifacts/urdu_bpe_50k.json"))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: next to each input")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args()

    for src in args.inputs:
        out_dir = args.out_dir or src.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        stats = encode_file(src, out_dir / f"{src.stem}.bin", args.tokenizer, args.workers, args.chunk_mb)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
