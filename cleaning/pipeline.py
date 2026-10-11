"""Corpus cleaning pipeline: interim shards -> train.txt / val.txt / test.txt.

Stages (each can be run on its own; outputs are cached on disk):

``linecount``
    Normalise every document and hash every distinct line it contains.
    Lines that appear in at least ``--boilerplate-min-docs`` different
    documents *of the same source* are boilerplate (menus, footers, stub
    notices, "share this" bars).

``filter``
    Normalise, drop boilerplate / UI / non-Urdu lines, scrub PII, apply the
    document quality filters, and compute an exact hash and MinHash band
    hashes for every surviving document.

``dedup``
    Global exact and near-duplicate removal across *all* sources at once,
    keeping the copy from the highest-priority source
    (:data:`cleaning.sources.SOURCES` order).

``split``
    Assign every kept document to train / val / test (98 / 1 / 1) with a
    seeded RNG, and write the three text files with ``<|endoftext|>`` after
    each document. ``train.txt`` is written source by source and a manifest
    records where each source's block starts, so the next assignment can
    re-weight sources without re-reading text.

Every stage writes a JSON stats file; :mod:`cleaning.report` turns them into
the data card tables.

Usage::

    python -m cleaning.pipeline all --sources wikipedia wikisource fineweb2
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
import gzip
import json
import random
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import xxhash
from tqdm import tqdm

from bpe import EOT
from cleaning import filters
from cleaning.minhash import BANDS, band_hashes
from cleaning.sources import ACTIVE, BY_NAME, priority
from normalize import normalize

INTERIM = Path("data/interim")
WORK = Path("data/work")
CLEANED = Path("data/cleaned")
FINAL = Path("data/final")


def _shards(source: str, root: Path = INTERIM) -> list[Path]:
    return sorted((root / source).glob("*.jsonl.gz"))


def _iter_docs(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def _doc_text(doc: dict) -> str:
    """Raw text of a document, with its title prepended where useful."""
    text = doc.get("text", "")
    src = BY_NAME.get(doc.get("source", ""))
    title = (doc.get("title") or "").strip()
    if src and src.prepend_title and title and not text.startswith(title):
        text = f"{title}\n{text}"
    return text


def _line_hash(line: str) -> int:
    return xxhash.xxh64_intdigest(line.encode("utf-8"))


# =========================================================================== #
# Stage 1: boilerplate line counting
# =========================================================================== #
def _linecount_shard(path: Path) -> np.ndarray:
    """Return the hashes of distinct lines per document, concatenated."""
    out: list[np.ndarray] = []
    for doc in _iter_docs(path):
        lines = {ln for ln in normalize(_doc_text(doc)).split("\n") if ln}
        if lines:
            out.append(np.fromiter((_line_hash(ln) for ln in lines), dtype=np.uint64, count=len(lines)))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.uint64)


def stage_linecount(sources: list[str], workers: int, min_docs: int) -> None:
    for source in sources:
        shards = _shards(source)
        hashes = []
        with Pool(workers) as pool:
            for arr in tqdm(pool.imap_unordered(_linecount_shard, shards), total=len(shards), desc=f"linecount {source}"):
                hashes.append(arr)
        all_h = np.concatenate(hashes) if hashes else np.zeros(0, dtype=np.uint64)
        uniq, counts = np.unique(all_h, return_counts=True)
        boiler = uniq[counts >= min_docs]
        (WORK / "boilerplate").mkdir(parents=True, exist_ok=True)
        np.save(WORK / "boilerplate" / f"{source}.npy", np.sort(boiler))
        print(f"{source}: {len(all_h):,} doc-lines, {len(uniq):,} distinct, "
              f"{len(boiler):,} boilerplate lines (in >= {min_docs} docs)")


# =========================================================================== #
# Stage 2: normalise + filter + signatures
# =========================================================================== #
_boiler_cache: dict[str, np.ndarray] = {}


def _is_boiler(source: str, h: int) -> bool:
    arr = _boiler_cache.get(source)
    if arr is None:
        p = WORK / "boilerplate" / f"{source}.npy"
        arr = np.load(p) if p.exists() else np.zeros(0, dtype=np.uint64)
        _boiler_cache[source] = arr
    if len(arr) == 0:
        return False
    i = int(np.searchsorted(arr, np.uint64(h)))
    return i < len(arr) and int(arr[i]) == h


def _filter_shard(args: tuple[str, Path]) -> dict:
    source, path = args
    out_dir = CLEANED / source
    sig_dir = WORK / "signatures" / source
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_dir.mkdir(parents=True, exist_ok=True)

    cfg = filters.PROFILES[BY_NAME[source].profile] if source in BY_NAME else filters.WEB
    stats: Counter = Counter()
    exact: list[int] = []
    bands: list[np.ndarray] = []
    sizes: list[int] = []
    out_path = out_dir / path.name
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=3) as out:
        for doc in _iter_docs(path):
            raw = _doc_text(doc)
            stats["docs_in"] += 1
            stats["bytes_raw"] += len(raw.encode("utf-8"))
            text = normalize(raw)
            stats["bytes_normalized"] += len(text.encode("utf-8"))

            kept: list[str] = []
            for line in text.split("\n"):
                if not line:
                    continue
                nb = len(line.encode("utf-8")) + 1
                if _is_boiler(source, _line_hash(line)):
                    stats["bytes_line_boilerplate"] += nb
                    continue
                reason = filters.line_reject_reason(line, cfg)
                if reason:
                    stats[f"bytes_line_{reason}"] += nb
                    continue
                clean = filters.scrub_pii(line).strip()
                stats["bytes_line_pii"] += nb - len(clean.encode("utf-8")) - 1
                if clean:
                    kept.append(clean)
            body = "\n".join(kept)

            reason = filters.doc_reject_reason(body, cfg)
            if reason:
                stats[f"docs_doc_{reason}"] += 1
                stats[f"bytes_doc_{reason}"] += len(body.encode("utf-8"))
                continue

            stats["docs_kept"] += 1
            nbytes = len(body.encode("utf-8"))
            stats["bytes_kept"] += nbytes
            out.write(json.dumps({
                "id": doc.get("id"), "source": source, "url": doc.get("url", ""),
                "text": body, "meta": doc.get("meta", {}),
            }, ensure_ascii=False) + "\n")
            exact.append(xxhash.xxh64_intdigest(body.encode("utf-8")))
            bands.append(band_hashes(body))
            sizes.append(nbytes)

    np.savez(
        sig_dir / (path.name.replace(".jsonl.gz", ".npz")),
        exact=np.asarray(exact, dtype=np.uint64),
        bands=np.stack(bands) if bands else np.zeros((0, BANDS), dtype=np.uint64),
        sizes=np.asarray(sizes, dtype=np.int64),
    )
    return {"source": source, "shard": path.name, **stats}


def stage_filter(sources: list[str], workers: int) -> None:
    tasks = [(s, p) for s in sources for p in _shards(s)]
    per_source: dict[str, Counter] = defaultdict(Counter)
    with Pool(workers) as pool:
        for res in tqdm(pool.imap_unordered(_filter_shard, tasks), total=len(tasks), desc="filter"):
            src = res.pop("source")
            res.pop("shard")
            per_source[src].update(res)
    (WORK / "stats").mkdir(parents=True, exist_ok=True)
    for src, c in per_source.items():
        (WORK / "stats" / f"filter_{src}.json").write_text(json.dumps(dict(c), indent=2), encoding="utf-8")
        print(f"{src}: kept {c['docs_kept']:,}/{c['docs_in']:,} docs, "
              f"{c['bytes_kept'] / 2**20:,.1f} / {c['bytes_raw'] / 2**20:,.1f} MiB")


# =========================================================================== #
# Stage 3: global exact + near dedup
# =========================================================================== #
def stage_dedup(sources: list[str]) -> None:
    ordered = sorted(sources, key=priority)
    index: list[tuple[str, str, int]] = []  # (source, shard file, n docs)
    exact_parts, band_parts, size_parts = [], [], []
    for src in ordered:
        for p in sorted((WORK / "signatures" / src).glob("*.npz")):
            z = np.load(p)
            index.append((src, p.name, len(z["exact"])))
            exact_parts.append(z["exact"])
            band_parts.append(z["bands"])
            size_parts.append(z["sizes"])
    exact = np.concatenate(exact_parts)
    bands = np.concatenate(band_parts)
    sizes = np.concatenate(size_parts)
    n = len(exact)
    print(f"dedup over {n:,} documents from {len(ordered)} sources")

    # Exact duplicates: keep the first occurrence (highest priority source).
    _, first = np.unique(exact, return_index=True)
    is_exact_dup = np.ones(n, dtype=bool)
    is_exact_dup[first] = False

    # Near duplicates: a document is dropped if any of its band hashes was
    # already seen in an earlier (higher-priority) surviving document.
    # A stable sort keeps the original (priority) order inside equal runs.
    alive = np.flatnonzero(~is_exact_dup)
    is_near_dup = np.zeros(n, dtype=bool)
    for j in range(bands.shape[1]):
        col = bands[alive, j]
        order = np.argsort(col, kind="stable")
        sorted_col = col[order]
        repeat = np.zeros(len(order), dtype=bool)
        repeat[1:] = sorted_col[1:] == sorted_col[:-1]
        is_near_dup[alive[order[repeat]]] = True

    keep = ~(is_exact_dup | is_near_dup)
    stats: dict[str, dict] = defaultdict(lambda: Counter())
    offset = 0
    keep_dir = WORK / "keep"
    for src, shard, k in index:
        sl = slice(offset, offset + k)
        (keep_dir / src).mkdir(parents=True, exist_ok=True)
        np.save(keep_dir / src / shard.replace(".npz", ".npy"), keep[sl])
        s = stats[src]
        s["docs_exact_dup"] += int(is_exact_dup[sl].sum())
        s["bytes_exact_dup"] += int(sizes[sl][is_exact_dup[sl]].sum())
        near_only = is_near_dup[sl] & ~is_exact_dup[sl]
        s["docs_near_dup"] += int(near_only.sum())
        s["bytes_near_dup"] += int(sizes[sl][near_only].sum())
        s["docs_after_dedup"] += int(keep[sl].sum())
        s["bytes_after_dedup"] += int(sizes[sl][keep[sl]].sum())
        offset += k
    for src, s in stats.items():
        (WORK / "stats" / f"dedup_{src}.json").write_text(json.dumps(dict(s), indent=2), encoding="utf-8")
        print(f"{src}: -{s['docs_exact_dup']:,} exact, -{s['docs_near_dup']:,} near, "
              f"{s['docs_after_dedup']:,} docs / {s['bytes_after_dedup'] / 2**20:,.1f} MiB left")


# =========================================================================== #
# Stage 4: split and write
# =========================================================================== #
def stage_split(sources: list[str], seed: int, val_frac: float, test_frac: float) -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    files = {name: (FINAL / f"{name}.txt").open("w", encoding="utf-8", newline="")
             for name in ("train", "val", "test")}
    manifest: dict = {"seed": seed, "fractions": {"train": 1 - val_frac - test_frac, "val": val_frac, "test": test_frac},
                      "train_blocks": [], "totals": {}}
    totals = {name: Counter() for name in files}
    try:
        for src in sorted(sources, key=priority):
            start_byte = files["train"].tell()
            start_docs = totals["train"]["docs"]
            for shard in sorted((CLEANED / src).glob("*.jsonl.gz")):
                keep = np.load(WORK / "keep" / src / shard.name.replace(".jsonl.gz", ".npy"))
                for k, doc in zip(keep, _iter_docs(shard)):
                    if not k:
                        continue
                    r = rng.random()
                    split = "test" if r < test_frac else "val" if r < test_frac + val_frac else "train"
                    text = doc["text"]
                    files[split].write(text + EOT)
                    t = totals[split]
                    t["docs"] += 1
                    t["bytes"] += len(text.encode("utf-8"))
                    t["words"] += len(text.split())
                    t[f"bytes_{src}"] += len(text.encode("utf-8"))
            files["train"].flush()
            manifest["train_blocks"].append({
                "source": src, "start_byte": start_byte, "end_byte": files["train"].tell(),
                "docs": totals["train"]["docs"] - start_docs,
            })
    finally:
        for fh in files.values():
            fh.close()
    manifest["totals"] = {k: dict(v) for k, v in totals.items()}
    (FINAL / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name, t in totals.items():
        print(f"{name}: {t['docs']:,} docs, {t['bytes'] / 2**20:,.1f} MiB, {t['words']:,} words")


# =========================================================================== #
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["linecount", "filter", "dedup", "split", "all"])
    ap.add_argument("--sources", nargs="+", default=[s.name for s in ACTIVE if _shards(s.name)])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--boilerplate-min-docs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--test-frac", type=float, default=0.01)
    args = ap.parse_args()

    print("sources:", ", ".join(args.sources))
    t0 = time.perf_counter()
    if args.stage in ("linecount", "all"):
        stage_linecount(args.sources, args.workers, args.boilerplate_min_docs)
    if args.stage in ("filter", "all"):
        stage_filter(args.sources, args.workers)
    if args.stage in ("dedup", "all"):
        stage_dedup(args.sources)
    if args.stage in ("split", "all"):
        stage_split(args.sources, args.seed, args.val_frac, args.test_frac)
    print(f"done in {(time.perf_counter() - t0) / 60:,.1f} min")


if __name__ == "__main__":
    main()
