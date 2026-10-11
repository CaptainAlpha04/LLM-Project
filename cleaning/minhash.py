"""MinHash signatures for near-duplicate detection (numpy, no extra deps).

Parameters follow FineWeb: 5-word shingles, 112 hash functions split into
14 bands of 8 rows. Two documents become candidates when any band matches;
the probability of that for Jaccard similarity ``s`` is ``1 - (1 - s^8)^14``
(about 0.77 at s = 0.75 and 0.92 at s = 0.8).

Hash functions are multiply-add permutations over ``uint64`` with natural
wrap-around, ``h_i(x) = a_i * x + b_i (mod 2^64)``, which is cheap to
vectorise and plenty good for MinHash.
"""

from __future__ import annotations

import numpy as np
import xxhash

SHINGLE = 5
NUM_PERM = 112
BANDS = 14
ROWS = NUM_PERM // BANDS

_rng = np.random.default_rng(20261011)
_A = _rng.integers(1, np.iinfo(np.int64).max, NUM_PERM, dtype=np.int64).astype(np.uint64) | np.uint64(1)
_B = _rng.integers(0, np.iinfo(np.int64).max, NUM_PERM, dtype=np.int64).astype(np.uint64)
_SHINGLE_MIX = _rng.integers(1, np.iinfo(np.int64).max, SHINGLE, dtype=np.int64).astype(np.uint64) | np.uint64(1)
_BAND_MIX = _rng.integers(1, np.iinfo(np.int64).max, ROWS, dtype=np.int64).astype(np.uint64) | np.uint64(1)


def band_hashes(text: str) -> np.ndarray:
    """Return the ``BANDS`` band hashes (``uint64``) of ``text``."""
    words = text.split()
    if not words:
        words = [""]
    wh = np.fromiter((xxhash.xxh64_intdigest(w.encode("utf-8")) for w in words), dtype=np.uint64, count=len(words))
    if len(wh) >= SHINGLE:
        n = len(wh) - SHINGLE + 1
        sh = np.zeros(n, dtype=np.uint64)
        for k in range(SHINGLE):  # order-sensitive combination of 5 words
            sh += wh[k : k + n] * _SHINGLE_MIX[k]
    else:
        sh = np.array([int((wh * _SHINGLE_MIX[: len(wh)]).sum())], dtype=np.uint64)
    sh = np.unique(sh)
    with np.errstate(over="ignore"):
        sig = (sh[:, None] * _A[None, :] + _B[None, :]).min(axis=0)
        bands = (sig.reshape(BANDS, ROWS) * _BAND_MIX[None, :]).sum(axis=1)
    return bands.astype(np.uint64)


def jaccard_estimate(a: str, b: str) -> float:
    """Rough similarity from band agreement (for debugging only)."""
    return float((band_hashes(a) == band_hashes(b)).mean())
