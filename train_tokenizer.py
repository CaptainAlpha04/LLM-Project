"""Train the 50,000-token Urdu byte-level BPE tokenizer on ``train.txt``.

Two stages:

1. **Count pre-tokens** in parallel. The file is streamed in chunks that end
   on document boundaries; each worker runs the pre-tokenisation regex and
   returns a ``Counter``. The merged table is cached to disk so training can
   be re-run without re-reading the corpus.
2. **Learn merges** with :meth:`bpe.BPETokenizer.train_from_counts`.

Examples::

    # Full training run (the deliverable)
    python train_tokenizer.py --train data/final/train.txt \\
        --out artifacts/urdu_bpe_50k.json

    # Check that the fast trainer reproduces the reference trainer on a
    # 1 MB sample of the corpus.
    python train_tokenizer.py --train data/final/train.txt --verify-mb 1 \\
        --verify-vocab 2000
"""

from __future__ import annotations

import argparse
import os
import sys
import pickle
import platform
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

from bpe import BPETokenizer
from corpus_io import iter_chunks

_worker_tok: BPETokenizer | None = None


def _init_worker() -> None:
    global _worker_tok
    _worker_tok = BPETokenizer()


def _count_chunk(text: str) -> tuple[Counter[str], int]:
    assert _worker_tok is not None
    return _worker_tok.count_words(text), len(text.encode("utf-8"))


def count_words(path: Path, workers: int, chunk_mb: int) -> Counter[str]:
    """Count every pre-token of ``path`` using ``workers`` processes."""
    total = Counter()
    size = path.stat().st_size
    with Pool(workers, initializer=_init_worker) as pool, tqdm(
        total=size, unit="B", unit_scale=True, desc="count"
    ) as bar:
        chunks = iter_chunks(path, chunk_mb << 20)
        for counts, n_bytes in pool.imap_unordered(_count_chunk, chunks, chunksize=1):
            total.update(counts)
            bar.update(n_bytes)
    return total


def machine_info() -> dict[str, str | int]:
    info: dict[str, str | int] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count() or 0,
    }
    try:  # Windows: friendlier CPU name
        import subprocess

        name = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if name:
            info["processor"] = name
    except Exception:
        pass
    return info


def verify(path: Path, sample_mb: float, vocab_size: int) -> None:
    """Train both trainers on the first ``sample_mb`` MB and compare merges."""
    sample = ""
    for chunk in iter_chunks(path, 1 << 20):
        sample += chunk
        if len(sample.encode("utf-8")) >= sample_mb * (1 << 20):
            break
    sample = sample.encode("utf-8")[: int(sample_mb * (1 << 20))].decode("utf-8", "ignore")
    print(f"verify: {len(sample.encode('utf-8')) / 2**20:.2f} MB sample, vocab {vocab_size}")

    t = time.perf_counter()
    fast = BPETokenizer()
    fast.train(sample, vocab_size)
    t_fast = time.perf_counter() - t

    t = time.perf_counter()
    ref = BPETokenizer()
    ref.train_reference(sample, vocab_size, verbose=True)
    t_ref = time.perf_counter() - t

    fast_list = sorted(fast.merges.items(), key=lambda kv: kv[1])
    ref_list = sorted(ref.merges.items(), key=lambda kv: kv[1])
    same = fast_list == ref_list
    print(f"reference: {t_ref:,.1f}s   fast: {t_fast:,.1f}s   identical merges: {same}")
    if not same:
        first = next(i for i, (a, b) in enumerate(zip(fast_list, ref_list)) if a != b)
        raise SystemExit(f"Merges diverge at merge #{first + 1}")


def main() -> None:
    # Windows consoles default to a legacy code page that cannot print Urdu.
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True, help="path to train.txt")
    ap.add_argument("--out", type=Path, default=Path("artifacts/urdu_bpe_50k.json"))
    ap.add_argument("--vocab-size", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--chunk-mb", type=int, default=16)
    ap.add_argument("--counts-cache", type=Path, default=None,
                    help="pickle of pre-token counts (default: next to --out)")
    ap.add_argument("--verify-mb", type=float, default=0,
                    help="only run the fast-vs-reference check on this many MB")
    ap.add_argument("--verify-vocab", type=int, default=2000)
    args = ap.parse_args()

    if args.verify_mb:
        verify(args.train, args.verify_mb, args.verify_vocab)
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cache = args.counts_cache or args.out.with_suffix(".counts.pkl")

    t0 = time.perf_counter()
    # The counts cache is a pickle this script wrote itself on this machine
    # (never downloaded), so unpickling it is safe. It is invalidated
    # whenever train.txt is newer than the cache.
    if cache.exists() and cache.stat().st_mtime > args.train.stat().st_mtime:
        print(f"loading cached counts from {cache}")
        with cache.open("rb") as fh:
            counts = pickle.load(fh)
    else:
        counts = count_words(args.train, args.workers, args.chunk_mb)
        with cache.open("wb") as fh:
            pickle.dump(counts, fh, protocol=pickle.HIGHEST_PROTOCOL)
    t_count = time.perf_counter() - t0
    print(f"{len(counts):,} distinct pre-tokens, {sum(counts.values()):,} total ({t_count:,.0f}s)")

    n_distinct, n_total = len(counts), sum(counts.values())
    tok = BPETokenizer()
    # consume=True frees the (multi-GB) count table once it is converted.
    stats = tok.train_from_counts(counts, args.vocab_size, verbose=True, consume=True)
    wall = time.perf_counter() - t0

    meta = {
        "train_file": str(args.train),
        "train_bytes": args.train.stat().st_size,
        "distinct_pretokens": n_distinct,
        "total_pretokens": n_total,
        "seconds_counting": round(t_count, 1),
        "seconds_merging": round(stats["total_seconds"], 1),
        "seconds_total": round(wall, 1),
        "workers": args.workers,
        "machine": machine_info(),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }
    tok.save(args.out, metadata=meta)
    assert tok.vocab_size == args.vocab_size
    print(f"saved {args.out} (vocab {tok.vocab_size:,}) in {wall / 60:,.1f} min")


if __name__ == "__main__":
    main()
