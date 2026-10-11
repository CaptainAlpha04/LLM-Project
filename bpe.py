"""Byte-level BPE tokenizer for Urdu, written from scratch.

Only the standard library and ``regex`` are used (``numpy`` is used by the
corpus encoder, not here).

Vocabulary layout
-----------------
* IDs ``0..255``      the 256 single bytes, so every string is encodable
                      and the tokenizer can never meet an unknown token;
* ID  ``256``         ``<|endoftext|>``, never split and never merged;
* IDs ``257..49999``  the 49,743 learned merges, in the order they were learned.

Training rules (from the assignment brief)
------------------------------------------
* Text is first split into pre-tokens ("words") by :data:`URDU_PATTERN`;
  merges never cross a pre-token boundary.
* At every step the most frequent adjacent pair is merged. Ties are broken by
  taking the *greater* pair, comparing pairs as tuples of bytes
  ``(bytes(left), bytes(right))``, which makes training fully deterministic.

Two trainers are provided and must learn identical merges:

* :meth:`BPETokenizer.train_reference` - recounts every pair after every merge.
  Simple and obviously correct, but far too slow for the full corpus.
* :meth:`BPETokenizer.train_from_counts` - the fast version, with the three
  optimisations the brief requires:

  1. each distinct word is stored once and its pairs are weighted by the
     word's frequency;
  2. an index ``pair -> {word ids}`` means a merge only touches words that
     contain the merged pair; pair counts are updated incrementally;
  3. (encoding) every pre-token's ids are cached after the first encode.

  It additionally keeps a max-heap of pair counts with *lazy deletion*, so
  finding the best pair is ``O(log P)`` instead of a scan over all pairs.
"""

from __future__ import annotations

import heapq
import json
from array import array
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

import regex

__all__ = [
    "BPETokenizer",
    "URDU_PATTERN",
    "GPT2_PATTERN",
    "EOT",
    "EOT_ID",
]

EOT = "<|endoftext|>"
EOT_ID = 256
NUM_BYTES = 256
FIRST_MERGE_ID = 257

# GPT-2's original pattern, kept for comparison in the analysis.
GPT2_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

# Pre-tokenisation pattern designed for Urdu. Alternatives are tried left to
# right; each line below is one alternative.
URDU_PATTERN = "|".join(
    [
        # English contractions (case-insensitive), as in GPT-2, so code-mixed
        # English such as "it's" behaves like it does in English tokenizers.
        r"'(?i:[sdmt]|ll|ve|re)",
        # A word: an optional leading space, then a letter or combining mark,
        # then any run of letters, combining marks (\p{M}: zabar, zer, pesh,
        # shadda, hamza-above, ...) and ZWNJ (U+200C). GPT-2 uses \p{L}+ and
        # so cuts ا\u064fرد\u064fو at every diacritic; including \p{M} and ZWNJ keeps
        # Urdu words whole. The word may start with a mark so that a stray
        # diacritic still attaches to its word rather than to punctuation.
        r" ?[\p{L}\p{M}][\p{L}\p{M}\u200c]*",
        # Numbers are split into single digits. For sub-billion-parameter
        # models trained from scratch, one-digit tokens give the best number
        # understanding (Yang et al., "Number Cookbook", ICLR 2025), and it
        # stops the vocabulary from memorising arbitrary strings like "2019".
        r" ?\p{N}",
        # A run of punctuation/symbols (، ۔ ؟ " ( ...) with an optional
        # leading space, plus any newlines that directly follow it, so
        # "۔\n" (sentence end + line break) can become one token.
        r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
        # Newline runs, together with the spaces before them.
        r"\s*[\r\n]+",
        # Trailing spaces not followed by a word (so the last space of a run
        # stays attached to the next word, as in GPT-2), then any spaces.
        r"\s+(?!\S)",
        r"\s+",
    ]
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _merge_ids(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` (left to right)."""
    a, b = pair
    out: list[int] = []
    i, n = 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _contains_pair(ids: list[int], pair: tuple[int, int]) -> bool:
    a, b = pair
    for i in range(len(ids) - 1):
        if ids[i] == a and ids[i + 1] == b:
            return True
    return False


class _Desc:
    """Wrap a sort key so that *greater* keys sort *first* in a min-heap.

    ``heapq`` is a min-heap. Counts are negated to get "highest count first";
    the tie-break key (a tuple of ``bytes``) cannot be negated, so this
    wrapper inverts its comparison instead. It is only consulted when two
    heap entries have equal counts.
    """

    __slots__ = ("key",)

    def __init__(self, key: tuple[bytes, bytes]):
        self.key = key

    def __lt__(self, other: "_Desc") -> bool:
        return self.key > other.key

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Desc) and self.key == other.key


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
class BPETokenizer:
    """Byte-level BPE tokenizer with one special token, ``<|endoftext|>``."""

    def __init__(self, pattern: str = URDU_PATTERN):
        self.pattern = pattern
        self._compiled = regex.compile(pattern)
        self._special_re = regex.compile(regex.escape(EOT))
        # (left_id, right_id) -> merged_id. A merged id is also its rank:
        # lower ids were learned earlier and must be applied first.
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {}
        self._cache: dict[str, list[int]] = {}
        self._rebuild_vocab()

    # ------------------------------------------------------------------ #
    # Vocabulary bookkeeping
    # ------------------------------------------------------------------ #
    def _rebuild_vocab(self) -> None:
        """Recompute ``id -> bytes`` from the merge list."""
        vocab = {i: bytes([i]) for i in range(NUM_BYTES)}
        vocab[EOT_ID] = EOT.encode("utf-8")
        for (a, b), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            vocab[idx] = vocab[a] + vocab[b]
        self.vocab = vocab
        self._cache.clear()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ------------------------------------------------------------------ #
    # Pre-tokenisation
    # ------------------------------------------------------------------ #
    def split_special(self, text: str) -> list[str]:
        """Split ``text`` around ``<|endoftext|>``, keeping the specials."""
        return [part for part in regex.split(f"({regex.escape(EOT)})", text) if part]

    def pretokenize(self, text: str) -> list[str]:
        """Split ordinary text (no special tokens) into pre-tokens."""
        return self._compiled.findall(text)

    def count_words(self, text: str) -> Counter[str]:
        """Count pre-tokens in ``text``, ignoring ``<|endoftext|>`` markers."""
        counts: Counter[str] = Counter()
        for part in self._special_re.split(text):
            counts.update(self._compiled.findall(part))
        return counts

    # ------------------------------------------------------------------ #
    # Training: reference version
    # ------------------------------------------------------------------ #
    def train_reference(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Train by recounting every pair after every merge (slow, simple).

        Every pre-token occurrence is kept separately (no frequency
        weighting), and all pair counts are rebuilt from scratch each step.
        """
        num_merges = self._check_vocab_size(vocab_size)
        chunks: list[list[int]] = [
            list(word.encode("utf-8"))
            for part in self._special_re.split(text)
            for word in self._compiled.findall(part)
        ]
        self.merges = {}
        vocab = {i: bytes([i]) for i in range(NUM_BYTES)}
        vocab[EOT_ID] = EOT.encode("utf-8")

        for k in range(num_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for ids in chunks:
                counts.update(zip(ids, ids[1:]))
            if not counts:
                raise ValueError(
                    f"Ran out of pairs after {k} merges; the training text is "
                    f"too small for vocab_size={vocab_size}."
                )
            # Highest count; ties -> greater pair compared as tuples of bytes.
            best = max(counts, key=lambda p: (counts[p], vocab[p[0]], vocab[p[1]]))
            new_id = FIRST_MERGE_ID + k
            chunks = [_merge_ids(ids, best, new_id) if len(ids) > 1 else ids for ids in chunks]
            self.merges[best] = new_id
            vocab[new_id] = vocab[best[0]] + vocab[best[1]]
            if verbose and (k < 10 or (k + 1) % 100 == 0):
                print(f"[ref] merge {k + 1}/{num_merges}: {vocab[new_id]!r} count={counts[best]}")
        self._rebuild_vocab()

    # ------------------------------------------------------------------ #
    # Training: fast version
    # ------------------------------------------------------------------ #
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Fast training on an in-memory string (see :meth:`train_from_counts`)."""
        self.train_from_counts(self.count_words(text), vocab_size, verbose=verbose)

    def train_from_counts(
        self,
        word_counts: Mapping[str, int] | Mapping[bytes, int],
        vocab_size: int,
        verbose: bool = False,
        log_every: int = 1000,
        consume: bool = False,
    ) -> dict[str, float]:
        """Fast BPE training from a ``pre-token -> frequency`` table.

        Data structures:

        * ``words[i]``       current token ids of the i-th distinct word;
        * ``freqs[i]``       how often that word occurs in the corpus;
        * ``pair_counts[p]`` frequency-weighted count of adjacent pair ``p``;
        * ``where[p]``       ids of words that contain (or once contained)
                             ``p``, as a compact ``array('i')`` (4 bytes per
                             entry instead of ~40 for a ``set``). Entries are
                             never removed eagerly; a word that no longer
                             contains ``p`` (stale or duplicate entry) is
                             simply skipped, so correctness never depends on
                             the index being exact;
        * ``heap``           ``(-count, _Desc(pair bytes), pair)`` entries.
                             An entry may be stale. Counts only *decrease* for
                             pairs that do not involve the new token, so a
                             stale entry always over-estimates; when it is
                             popped we re-push it with its true count. Pairs
                             that involve the new token are pushed fresh.

        With ``consume=True`` the ``word_counts`` mapping is cleared once it
        has been converted, freeing its memory before merging starts.

        Returns a dict of timing statistics.
        """
        num_merges = self._check_vocab_size(vocab_size)
        t0 = time.perf_counter()

        # Optimisation 1: one entry per distinct word, weighted by frequency.
        words: list[list[int]] = []
        freqs: list[int] = []
        for word, freq in word_counts.items():
            raw = word.encode("utf-8") if isinstance(word, str) else word
            if len(raw) >= 2 and freq > 0:  # single bytes have no pairs
                words.append(list(raw))
                freqs.append(freq)
        if consume and hasattr(word_counts, "clear"):
            word_counts.clear()  # type: ignore[union-attr]

        pair_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
        where: defaultdict[tuple[int, int], array] = defaultdict(lambda: array("i"))
        for i, ids in enumerate(words):
            f = freqs[i]
            pairs = list(zip(ids, ids[1:]))
            for pair in pairs:
                pair_counts[pair] += f
            for pair in set(pairs):
                where[pair].append(i)

        vocab = {i: bytes([i]) for i in range(NUM_BYTES)}
        vocab[EOT_ID] = EOT.encode("utf-8")

        def entry(pair: tuple[int, int], count: int):
            return (-count, _Desc((vocab[pair[0]], vocab[pair[1]])), pair)

        heap = [entry(p, c) for p, c in pair_counts.items()]
        heapq.heapify(heap)
        t_init = time.perf_counter() - t0
        if verbose:
            print(
                f"[fast] {len(words):,} distinct words, {len(pair_counts):,} distinct pairs, "
                f"init {t_init:.1f}s"
            )

        self.merges = {}
        for k in range(num_merges):
            # Pop until we find an entry whose count is current.
            while True:
                if not heap:
                    raise ValueError(
                        f"Ran out of pairs after {k} merges; the training text is "
                        f"too small for vocab_size={vocab_size}."
                    )
                neg_count, _, best = heapq.heappop(heap)
                true_count = pair_counts.get(best, 0)
                if true_count == -neg_count:
                    break
                if true_count > 0:  # stale over-estimate: re-queue honestly
                    heapq.heappush(heap, entry(best, true_count))

            new_id = FIRST_MERGE_ID + k
            self.merges[best] = new_id
            vocab[new_id] = vocab[best[0]] + vocab[best[1]]

            # Optimisation 2: only revisit words that contain the pair.
            touched_pairs: set[tuple[int, int]] = set()
            for i in where.pop(best, ()):
                ids = words[i]
                if not _contains_pair(ids, best):
                    continue  # stale index entry
                new_ids = _merge_ids(ids, best, new_id)
                f = freqs[i]
                for pair in zip(ids, ids[1:]):
                    pair_counts[pair] -= f
                fresh: set[tuple[int, int]] = set()
                for pair in zip(new_ids, new_ids[1:]):
                    pair_counts[pair] += f
                    # Only pairs containing the new token can be new to this
                    # word; every other pair was already indexed for it.
                    if pair[0] == new_id or pair[1] == new_id:
                        fresh.add(pair)
                for pair in fresh:
                    where[pair].append(i)
                touched_pairs |= fresh
                words[i] = new_ids

            pair_counts.pop(best, None)
            for pair in touched_pairs:
                c = pair_counts[pair]
                if c > 0:
                    heapq.heappush(heap, entry(pair, c))

            if verbose and (k < 20 or (k + 1) % log_every == 0):
                el = time.perf_counter() - t0
                tok = vocab[new_id].decode("utf-8", errors="replace")
                print(f"[fast] merge {k + 1:>6}/{num_merges}  count={-neg_count:<10,} {tok!r}  ({el:,.0f}s)")

        self._rebuild_vocab()
        return {"init_seconds": t_init, "total_seconds": time.perf_counter() - t0}

    @staticmethod
    def _check_vocab_size(vocab_size: int) -> int:
        if vocab_size <= FIRST_MERGE_ID:
            raise ValueError(f"vocab_size must exceed {FIRST_MERGE_ID}")
        return vocab_size - FIRST_MERGE_ID

    # ------------------------------------------------------------------ #
    # Encoding / decoding
    # ------------------------------------------------------------------ #
    def _encode_word(self, word: str) -> list[int]:
        """Encode one pre-token by applying learned merges in rank order."""
        ids = list(word.encode("utf-8"))
        merges = self.merges
        while len(ids) >= 2:
            # The pair with the lowest merged id was learned first.
            best = None
            best_rank = None
            for pair in zip(ids, ids[1:]):
                rank = merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best, best_rank = pair, rank
            if best is None:
                break
            ids = _merge_ids(ids, best, best_rank)
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating ``<|endoftext|>`` as plain characters."""
        out: list[int] = []
        cache = self._cache
        for word in self._compiled.findall(text):
            ids = cache.get(word)
            if ids is None:  # Optimisation 3: cache per pre-token
                ids = self._encode_word(word)
                cache[word] = ids
            out.extend(ids)
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode ``text`` to token ids.

        With ``allow_special`` (the default) every literal ``<|endoftext|>``
        becomes id 256; otherwise it is encoded as ordinary bytes.
        Either way ``decode(encode(text)) == text``.
        """
        if not allow_special:
            return self.encode_ordinary(text)
        out: list[int] = []
        for part in self.split_special(text):
            if part == EOT:
                out.append(EOT_ID)
            else:
                out.extend(self.encode_ordinary(part))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        vocab = self.vocab
        return b"".join(vocab[i] for i in ids)

    def decode(self, ids: Iterable[int]) -> str:
        """Decode ids to text. Invalid UTF-8 (only possible for an arbitrary
        id sequence, never for the output of :meth:`encode`) becomes U+FFFD."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_str(self, idx: int) -> str:
        """Human-readable form of one token (for analysis / debugging)."""
        return self.vocab[idx].decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        """Save as JSON: pattern, special tokens and merges in learned order.

        A companion ``.vocab`` file lists every token id and its decoded text
        for human inspection; it is not needed to load the tokenizer.
        """
        path = Path(path)
        ordered = sorted(self.merges.items(), key=lambda kv: kv[1])
        payload = {
            "format": "urdu-byte-bpe/v1",
            "pattern": self.pattern,
            "special_tokens": {EOT: EOT_ID},
            "num_merges": len(ordered),
            "vocab_size": self.vocab_size,
            "metadata": metadata or {},
            "merges": [[a, b] for (a, b), _ in ordered],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        with path.with_suffix(".vocab").open("w", encoding="utf-8") as fh:
            for idx in range(self.vocab_size):
                fh.write(f"{idx}\t{self.vocab[idx]!r}\t{self.token_str(idx)!r}\n")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "urdu-byte-bpe/v1":
            raise ValueError(f"Unrecognised tokenizer file: {path}")
        tok = cls(pattern=payload["pattern"])
        tok.merges = {
            (a, b): FIRST_MERGE_ID + i for i, (a, b) in enumerate(payload["merges"])
        }
        tok._rebuild_vocab()
        return tok
