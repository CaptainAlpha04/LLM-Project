"""Part C: what did the tokenizer learn, and how does it compare?

Produces ``analysis/results/`` with JSON, Markdown tables and PNG figures:

* **Q1 merges**: merges 1-50 and every 5,000th merge, decoded; which early
  merges rebuild a two-byte Urdu letter; which tokens are not valid UTF-8
  on their own; the first merge that produces a whole word; the 20 longest
  tokens.
* **Q2 comparison**: tokens/word (fertility), characters/token and
  bytes/token on ``test.txt`` and the seven hand-picked inputs, for our
  tokenizer, GPT-2 (``gpt2``), ``cl100k_base`` and ``o200k_base``.
  (``tiktoken`` is used here only for comparison, as the brief allows.)
* **Q3 failure cases**: stress inputs ranked by fertility.
* **Extras**: share of partial-UTF-8 tokens, vocabulary utilisation on
  ``test.txt``, Rényi efficiency (alpha = 2.5, Zouhar et al. 2023), and the
  effect of our pre-tokenisation regex vs GPT-2's.

Usage::

    python -m analysis.analyze_tokenizer --tokenizer artifacts/urdu_bpe_50k.json \\
        --test data/final/test.txt --max-test-mb 20
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import regex

from analysis.samples import SAMPLES, STRESS
from bpe import EOT, EOT_ID, FIRST_MERGE_ID, GPT2_PATTERN, BPETokenizer
from normalize import normalize

OUT = Path("analysis/results")
_WORD = regex.compile(r"\S+")


# --------------------------------------------------------------------------- #
# Tokenizer adapters
# --------------------------------------------------------------------------- #
class Ours:
    name = "ours (urdu-bpe-50k)"

    def __init__(self, tok: BPETokenizer):
        self.tok = tok

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, allow_special=False)


class Tiktoken:
    def __init__(self, encoding: str):
        import tiktoken

        self.name = encoding
        self.enc = tiktoken.get_encoding(encoding)

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(text, disallowed_special=())


def load_comparators(tok: BPETokenizer):
    out = [Ours(tok)]
    for name in ("gpt2", "cl100k_base", "o200k_base"):
        try:
            out.append(Tiktoken(name))
        except Exception as exc:  # offline: tiktoken downloads its files once
            print(f"skipping {name}: {exc!r}")
    return out


# --------------------------------------------------------------------------- #
# Q1: merges
# --------------------------------------------------------------------------- #
def _is_valid_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def _describe(b: bytes) -> str:
    """Readable form: text when valid UTF-8, else hex bytes."""
    if _is_valid_utf8(b):
        s = b.decode("utf-8")
        return s.replace(" ", "␣").replace("\n", "\\n")
    return "0x" + b.hex(" ")


def merges_report(tok: BPETokenizer, frequent_words: set[str]) -> dict:
    ordered = sorted(tok.merges.items(), key=lambda kv: kv[1])
    rows = []
    first_word = None
    letter_rebuilds = []
    invalid_alone = 0
    for k, ((a, b), idx) in enumerate(ordered, start=1):
        bts = tok.vocab[idx]
        valid = _is_valid_utf8(bts)
        invalid_alone += not valid
        # A two-byte letter is rebuilt when two single bytes merge into one
        # valid UTF-8 character (all Arabic-script letters are 2 bytes).
        rebuilds_letter = a < 256 and b < 256 and valid and len(bts.decode("utf-8")) == 1
        if rebuilds_letter:
            letter_rebuilds.append(k)
        # A "whole word" token is a space-prefixed token whose text is a
        # frequent standalone word. Fragments such as the "ور" of "اور" also
        # occur as standalone strings, so we require the leading space that
        # GPT-2-style pre-tokenisation gives to word-initial tokens.
        text = bts.decode("utf-8") if valid else ""
        if first_word is None and text.startswith(" ") and text[1:] in frequent_words and len(text) >= 3:
            first_word = {"merge": k, "token": _describe(bts)}
        if k <= 50 or k % 5000 == 0:
            rows.append({
                "merge": k, "id": idx,
                "left": _describe(tok.vocab[a]), "right": _describe(tok.vocab[b]),
                "token": _describe(bts), "valid_utf8": valid,
                "rebuilds_letter": rebuilds_letter,
                "chars": [unicodedata.name(c, "?") for c in bts.decode("utf-8")] if valid and len(bts) <= 4 else None,
            })
    longest = sorted(range(FIRST_MERGE_ID, tok.vocab_size),
                     key=lambda i: (len(tok.vocab[i].decode("utf-8", "replace")), i), reverse=True)[:20]
    return {
        "listed_merges": rows,
        "letter_rebuild_merges": letter_rebuilds,
        "first_letter_rebuild_merge": letter_rebuilds[0] if letter_rebuilds else None,
        "n_letter_rebuilds_in_first_100": sum(1 for k in letter_rebuilds if k <= 100),
        "invalid_utf8_tokens": invalid_alone,
        "invalid_utf8_share": invalid_alone / max(len(ordered), 1),
        "first_whole_word": first_word,
        "longest_tokens": [{"id": i, "token": _describe(tok.vocab[i]),
                            "chars": len(tok.vocab[i].decode("utf-8", "replace"))} for i in longest],
    }


# --------------------------------------------------------------------------- #
# Q2: comparison
# --------------------------------------------------------------------------- #
def stats(enc, text: str) -> dict:
    ids = enc.encode(text)
    words = len(_WORD.findall(text))
    chars = len(text)
    nbytes = len(text.encode("utf-8"))
    return {"tokens": len(ids), "words": words, "tokens_per_word": len(ids) / max(words, 1),
            "chars_per_token": chars / max(len(ids), 1), "bytes_per_token": nbytes / max(len(ids), 1)}


def load_test(path: Path, max_mb: float) -> str:
    raw = path.read_bytes()[: int(max_mb * 2**20)].decode("utf-8", "ignore")
    docs = [d for d in raw.split(EOT) if d.strip()]
    return "\n".join(docs[:-1] if len(docs) > 1 else docs)  # drop a possibly cut last doc


def renyi_efficiency(counts: Counter, vocab_size: int, alpha: float = 2.5) -> float:
    total = sum(counts.values())
    p = [c / total for c in counts.values()]
    h = math.log(sum(x**alpha for x in p)) / (1 - alpha)
    return h / math.log(vocab_size)


# --------------------------------------------------------------------------- #
def markdown_table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(
        (f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])).replace("|", "\\|") for c in cols) + " |\n"
        for r in rows)
    return head + body


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, default=Path("artifacts/urdu_bpe_50k.json"))
    ap.add_argument("--test", type=Path, default=Path("data/final/test.txt"))
    ap.add_argument("--max-test-mb", type=float, default=20)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tok = BPETokenizer.load(args.tokenizer)
    test = load_test(args.test, args.max_test_mb)
    word_freq = Counter(w for w in regex.findall(r"[\p{L}\p{M}\u200c]+", test))
    frequent = {w for w, _ in word_freq.most_common(1000)}  # the 1,000 most frequent words

    results: dict = {"tokenizer": str(args.tokenizer), "test_chars": len(test)}
    results["q1"] = merges_report(tok, frequent)

    encs = load_comparators(tok)
    q2 = []
    inputs = {"test.txt": test, **SAMPLES}
    for label, text in inputs.items():
        for norm in (False, True):
            if label == "test.txt" and not norm:
                continue  # test.txt is already normalised
            t = normalize(text) if norm else text
            for enc in encs:
                q2.append({"input": label, "normalised": norm, "tokenizer": enc.name, **stats(enc, t)})
    results["q2"] = q2

    q3 = []
    for label, text in {**STRESS, **SAMPLES}.items():
        s = stats(encs[0], text)
        q3.append({"input": label, "text": text, **s,
                   "tokens": [_describe(tok.vocab[i]) for i in encs[0].encode(text)][:60]})
    q3.sort(key=lambda r: r["tokens_per_word"], reverse=True)
    results["q3_ranked"] = q3

    # Extras
    ids = tok.encode(test, allow_special=False)
    counts = Counter(ids)
    used = len(counts)
    results["extras"] = {
        "test_tokens": len(ids),
        "vocab_used_on_test": used,
        "vocab_unused_on_test": tok.vocab_size - used,
        "merged_tokens_seen_fewer_than_5_times": sum(
            1 for i in range(FIRST_MERGE_ID, tok.vocab_size) if counts.get(i, 0) < 5),
        "renyi_efficiency_alpha_2.5": renyi_efficiency(counts, tok.vocab_size),
    }
    gpt2_regex = BPETokenizer(GPT2_PATTERN)
    ours_regex = BPETokenizer()
    results["extras"]["pretokens_per_word"] = {
        "gpt2_regex": len(gpt2_regex.pretokenize(test[:2_000_000])) / max(len(_WORD.findall(test[:2_000_000])), 1),
        "our_regex": len(ours_regex.pretokenize(test[:2_000_000])) / max(len(_WORD.findall(test[:2_000_000])), 1),
    }

    (args.out / "analysis.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown summary
    md = ["# Tokenizer analysis\n"]
    q1 = results["q1"]
    md.append("## Q1: merges\n")
    md.append(markdown_table(q1["listed_merges"], ["merge", "left", "right", "token", "valid_utf8", "rebuilds_letter"]))
    md.append(f"\nFirst merge rebuilding a 2-byte letter: **{q1['first_letter_rebuild_merge']}**; "
              f"{q1['n_letter_rebuilds_in_first_100']} of the first 100 merges rebuild a letter.  \n")
    md.append(f"Tokens that are not valid UTF-8 on their own: **{q1['invalid_utf8_tokens']}** "
              f"({q1['invalid_utf8_share']:.2%}).  \n")
    md.append(f"First whole word: **{q1['first_whole_word']}**\n")
    md.append("\n### 20 longest tokens\n")
    md.append(markdown_table(q1["longest_tokens"], ["id", "token", "chars"]))
    md.append("\n## Q2: comparison (normalised inputs)\n")
    md.append(markdown_table([r for r in q2 if r["normalised"]],
                             ["input", "tokenizer", "tokens", "tokens_per_word", "chars_per_token", "bytes_per_token"]))
    md.append("\n## Q3: hardest inputs for our tokenizer\n")
    md.append(markdown_table(q3[:8], ["input", "tokens_per_word", "chars_per_token"]))
    md.append("\n## Extras\n```json\n" + json.dumps(results["extras"], indent=2) + "\n```\n")
    (args.out / "analysis.md").write_text("".join(md), encoding="utf-8")

    _plots(results, args.out)
    print(f"wrote {args.out / 'analysis.md'}")


def _plots(results: dict, out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = [r for r in results["q2"] if r["normalised"]]
    inputs = list(dict.fromkeys(r["input"] for r in rows))
    toks = list(dict.fromkeys(r["tokenizer"] for r in rows))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    width = 0.8 / len(toks)
    for j, t in enumerate(toks):
        vals = [next(r["tokens_per_word"] for r in rows if r["input"] == i and r["tokenizer"] == t) for i in inputs]
        ax.bar([x + j * width for x in range(len(inputs))], vals, width, label=t)
    ax.set_xticks([x + width * (len(toks) - 1) / 2 for x in range(len(inputs))])
    ax.set_xticklabels(inputs, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("tokens per word")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fertility.png", dpi=200)


if __name__ == "__main__":
    main()
