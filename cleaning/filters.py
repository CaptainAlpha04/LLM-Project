"""Line- and document-level filters for Urdu text.

All functions expect text that has already been passed through
:func:`normalize.normalize`. Thresholds live in :data:`DEFAULTS` so they can
be reported in the data card and tuned from one place.

Line filters (applied to every line of a document)
--------------------------------------------------
* **Repeated boilerplate**: lines that occur in many different documents of
  the corpus (menus, footers, "share this" bars). Detected in a separate
  counting pass, see :mod:`cleaning.pipeline`.
* **UI phrases**: short lines containing navigation / social / copyright
  phrases ("مزید پڑھیں", "شیئر کریں", "جملہ حقوق محفوظ", "Copyright", ...).
* **Mostly not Urdu**: lines where fewer than half of the letters are in the
  Arabic script. English words *inside* an Urdu line survive, as the brief
  requires; whole English lines do not.
* **PII**: e-mail addresses and phone-number-like digit runs are removed.

Document filters (applied after line filtering)
-----------------------------------------------
Adapted from Gopher (Rae et al., 2021) and FineWeb/FineWeb-2 quality rules,
re-tuned for Urdu, whose words are short and whose function words are
extremely frequent:

* minimum length in words and characters;
* Urdu function-word ratio (rejects Arabic / Persian text that slipped
  through script-based checks, and keyword-stuffed spam);
* duplicate-line and repeated n-gram fractions (rejects spam and lists);
* mean word length (rejects concatenated junk or letter soup);
* letter fraction (rejects number/symbol tables).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import regex


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds for one filtering profile. ``None`` disables a check."""

    name: str = "web"
    # line level
    min_urdu_letter_ratio: float = 0.5
    ui_line_max_chars: int = 100
    # document level: sanity
    min_words: int = 30
    min_chars: int = 150
    min_stopword_ratio: float = 0.06
    min_mean_word_len: float = 2.0
    max_mean_word_len: float = 10.0
    min_letter_frac: float = 0.65
    # document level: repetition (spam, lists, templated pages)
    max_dup_line_char_frac: float | None = 0.30
    max_top_2gram_frac: float | None = 0.20
    max_top_3gram_frac: float | None = 0.18
    max_top_4gram_frac: float | None = 0.16
    max_dup_5gram_frac: float | None = 0.15
    max_dup_10gram_frac: float | None = 0.10

    def as_dict(self) -> dict:
        return asdict(self)


#: Edited / curated sources (Wikimedia, Makhzan, our own news crawl): only
#: sanity checks. Repetition is *normal* there: a ghazal repeats its radif in
#: every couplet, and Urdu prose repeats short function-word n-grams
#: ("کیا جاتا ہے"). Gopher-style repetition filters rejected Mir, Ghalib,
#: Quran translations and good encyclopedia articles in our first run.
CURATED = FilterConfig(
    name="curated", min_words=10, min_chars=50, min_stopword_ratio=0.03, min_letter_frac=0.5,
    max_dup_line_char_frac=None, max_top_2gram_frac=None, max_top_3gram_frac=None,
    max_top_4gram_frac=None, max_dup_5gram_frac=None, max_dup_10gram_frac=None,
)

#: Web crawls. Repetition thresholds are calibrated on curated Urdu so that
#: well-formed Urdu passes and only extreme outliers (spam, keyword lists,
#: templated pages) are removed; see ``python -m cleaning.calibrate``.
WEB = FilterConfig(
    # Curated-Urdu p99 values from ``python -m cleaning.calibrate`` (59,564
    # Wikipedia/Wikisource/Wikibooks docs, 2026-10-11), versus Gopher's
    # 0.20 / 0.18 / 0.16 / 0.15 / 0.10, which reject 5-10% of edited Urdu.
    name="web",
    max_dup_line_char_frac=0.30,
    max_top_2gram_frac=0.25,
    max_top_3gram_frac=0.33,
    max_top_4gram_frac=0.29,
    max_dup_5gram_frac=0.40,
    max_dup_10gram_frac=0.16,
)

PROFILES = {"curated": CURATED, "web": WEB}
DEFAULTS = WEB

# Arabic-script letters (Arabic, Arabic Supplement, Extended-A, presentation
# forms). Normalisation has already folded presentation forms, but keep the
# full ranges so the filter is robust on its own.
_ARABIC_SCRIPT = regex.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]")
_LETTER = regex.compile(r"\p{L}")
_ARABIC_LETTER = regex.compile(r"(?=\p{L})[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]")

# High-frequency Urdu function words (post-normalisation spellings). Persian
# and Arabic share the script but almost none of these words.
URDU_STOPWORDS = frozenset(
    """
    ہے ہیں تھا تھی تھے ہو ہوں ہوا ہوئی ہوئے ہوتا ہوتی ہوتے کے کی کا کو نے سے
    میں پر اور بھی یہ وہ جو کہ تو نہیں گیا گئی گئے کر کیا کیے رہا رہی رہے
    ایک اس ان جس جن کسی سکتا سکتی سکتے لیے والے والی والا اپنے اپنی اپنا ہم
    آپ مگر لیکن یا بعد ساتھ تک جب اب
    """.split()
)

_UI_PHRASES = regex.compile(
    r"مزید پڑھ|یہ بھی پڑھ|یہ بھی دیکھ|شیئر کر|شئیر کر|فالو کر|سبسکرائب|لاگ ان|"
    r"جملہ حقوق|کاپی رائٹ|تمام حقوق|تبصرہ کر|تبصرے|اپنی رائے|ہمارے ساتھ رابطہ|"
    r"ڈاؤن لوڈ کر|کلک کر|اشتہار|"
    r"copyright|©|all rights reserved|cookie|javascript|privacy policy|terms of use|"
    r"facebook|twitter|whatsapp|instagram|youtube|telegram|tiktok|linkedin|"
    r"read more|click here|subscribe|share this|sign in|log in|newsletter",
    regex.I,
)
_EMAIL = regex.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = regex.compile(r"(?<!\d)(?:\+?\d[\d\- ]{8,}\d)(?!\d)")
_URL = regex.compile(r"https?://\S+|www\.\S+")
_WORD = regex.compile(r"[\p{L}\p{M}\u200c]+")


# --------------------------------------------------------------------------- #
# Line level
# --------------------------------------------------------------------------- #
def urdu_letter_ratio(line: str) -> float:
    """Fraction of letters in ``line`` that are in the Arabic script."""
    letters = len(_LETTER.findall(line))
    if letters == 0:
        return 0.0
    return len(_ARABIC_LETTER.findall(line)) / letters


def scrub_pii(line: str) -> str:
    """Remove e-mail addresses, URLs and phone-number-like digit runs."""
    line = _EMAIL.sub("", line)
    line = _URL.sub("", line)
    line = _PHONE.sub("", line)
    return line


def line_reject_reason(line: str, cfg: FilterConfig = DEFAULTS) -> str | None:
    """Return why ``line`` should be dropped, or ``None`` to keep it."""
    if len(line) <= cfg.ui_line_max_chars and _UI_PHRASES.search(line):
        return "ui_phrase"
    if urdu_letter_ratio(line) < cfg.min_urdu_letter_ratio:
        return "not_urdu"
    return None


# --------------------------------------------------------------------------- #
# Document level
# --------------------------------------------------------------------------- #
def _top_ngram_frac(words: list[str], n: int) -> float:
    """Characters covered by the most frequent n-gram / all word characters."""
    if len(words) < n + 1:
        return 0.0
    grams = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    gram, count = grams.most_common(1)[0]
    if count < 2:
        return 0.0
    total = sum(len(w) for w in words)
    return count * sum(len(w) for w in gram) / max(total, 1)


def _dup_ngram_frac(words: list[str], n: int) -> float:
    """Fraction of word characters inside n-grams that occur more than once."""
    if len(words) < n + 1:
        return 0.0
    grams = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    covered = [False] * len(words)
    for i in range(len(words) - n + 1):
        if grams[tuple(words[i : i + n])] > 1:
            for j in range(i, i + n):
                covered[j] = True
    total = sum(len(w) for w in words)
    dup = sum(len(w) for w, c in zip(words, covered) if c)
    return dup / max(total, 1)


def doc_metrics(text: str) -> dict[str, float]:
    """All document-level statistics used by :func:`doc_reject_reason`."""
    words = _WORD.findall(text)
    n = len(words)
    m: dict[str, float] = {"chars": len(text), "words": n}
    if n == 0:
        return m
    m["stopword_ratio"] = sum(1 for w in words if w in URDU_STOPWORDS) / n
    m["mean_word_len"] = sum(len(w) for w in words) / n
    non_space = sum(1 for ch in text if not ch.isspace())
    m["letter_frac"] = len(_LETTER.findall(text)) / max(non_space, 1)
    lines = text.split("\n")
    counts = Counter(lines)
    dup_chars = sum(len(ln) * (c - 1) for ln, c in counts.items() if c > 1)
    m["dup_line_char_frac"] = dup_chars / max(len(text), 1)
    for k in (2, 3, 4):
        m[f"top_{k}gram_frac"] = _top_ngram_frac(words, k)
    for k in (5, 10):
        m[f"dup_{k}gram_frac"] = _dup_ngram_frac(words, k)
    return m


def doc_reject_reason(text: str, cfg: FilterConfig = DEFAULTS) -> str | None:
    """Return why the (line-filtered) document should be dropped, or ``None``."""
    if len(text) < cfg.min_chars:
        return "too_short"
    m = doc_metrics(text)
    if m["words"] < cfg.min_words:
        return "too_short"
    if m["stopword_ratio"] < cfg.min_stopword_ratio:
        return "few_urdu_stopwords"
    if not cfg.min_mean_word_len <= m["mean_word_len"] <= cfg.max_mean_word_len:
        return "mean_word_length"
    if m["letter_frac"] < cfg.min_letter_frac:
        return "low_letter_fraction"
    checks = [
        ("duplicate_lines", "dup_line_char_frac", cfg.max_dup_line_char_frac),
        ("top_2gram", "top_2gram_frac", cfg.max_top_2gram_frac),
        ("top_3gram", "top_3gram_frac", cfg.max_top_3gram_frac),
        ("top_4gram", "top_4gram_frac", cfg.max_top_4gram_frac),
        ("dup_5gram", "dup_5gram_frac", cfg.max_dup_5gram_frac),
        ("dup_10gram", "dup_10gram_frac", cfg.max_dup_10gram_frac),
    ]
    for reason, key, limit in checks:
        if limit is not None and m[key] > limit:
            return reason
    return None
