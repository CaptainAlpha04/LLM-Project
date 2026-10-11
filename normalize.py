"""Urdu Unicode normalisation.

The same Urdu word is routinely typed with different code points that render
identically (Arabic yeh vs Urdu yeh, Arabic kaf vs Urdu kaf, presentation-form
glyphs copied out of PDFs, invisible direction marks, ...). If those variants
reach the tokenizer it spends vocabulary slots learning each spelling
separately. :func:`normalize` maps every variant to one canonical form.

Normalisation is deliberately kept *outside* the tokenizer: the tokenizer is
lossless on any string, while this module is a lossy, Urdu-specific cleaning
step applied once to the corpus (and to any prompt before encoding).

Pipeline (applied in this order by :func:`normalize`):

1. Line endings      CRLF / CR / U+2028 / U+2029 / U+0085 -> ``\\n``.
2. Character table   One ``str.translate`` pass that
                     a. expands Arabic presentation forms (U+FB50-U+FDFF,
                        U+FE70-U+FEFE) to their base letters (per-character
                        NFKC, *not* whole-string NFKC, which would also rewrite
                        Latin ligatures, superscripts, full-width forms, ...);
                     b. maps Arabic letters to their Urdu equivalents;
                     c. unifies digits to ASCII;
                     d. deletes invisible / formatting characters;
                     e. turns every exotic space into U+0020.
3. NFC               Canonical composition, e.g. ہ + hamza-above -> ۂ, and
                     canonical re-ordering of stacked diacritics.
4. Hamza fix-up      ی + U+0654 -> ئ (the precomposed letter Urdu uses).
5. ZWJ/ZWNJ         Drop ZWJ next to Arabic script (kept in emoji); drop
                     ZWNJ where it is a visual no-op (see below).
6. Whitespace        Collapse runs of spaces, strip lines, drop blank lines.

ZWNJ decision (U+200C)
----------------------
Urdu uses ZWNJ on purpose: it stops a joining letter from connecting to the
next one inside a compound (e.g. the two halves of a compound noun), so
deleting it would change how the word is *rendered*. We therefore keep it,
and the tokenizer's pre-tokenisation regex treats it as part of a word.
But ZWNJ is only meaningful between a letter that can join forward and a
following letter. Everywhere else it is invisible noise that would otherwise
create duplicate spellings, so we remove it:

* next to whitespace, punctuation, digits, or the start/end of text;
* after a right-joining-only letter (ا د ڈ ذ ر ڑ ز ژ و ے ء ...), which
  never connects forward anyway;
* repeated ZWNJs collapse to one.

Diacritics (zabar, zer, pesh, shadda, ...) are *kept*: they are rare in
running text, carry meaning in poetry and religious text, and the brief asks
us to measure how the tokenizer copes with them.
"""

from __future__ import annotations

import unicodedata

import regex

__all__ = ["normalize", "NORMALIZATION_TABLE"]

# ---------------------------------------------------------------------------
# 2b. Arabic -> Urdu letter mapping
# ---------------------------------------------------------------------------
_LETTER_MAP: dict[str, str] = {
    "ي": "ی",  # ي Arabic yeh            -> ی Urdu (Farsi) yeh
    "ى": "ی",  # ى Arabic alef maksura   -> ی Urdu yeh
    "ك": "ک",  # ك Arabic kaf            -> ک Urdu kaf (keheh)
    "ه": "ہ",  # ه Arabic heh            -> ہ gol heh (heh goal)
    "ە": "ہ",  # ە Arabic letter ae      -> ہ (seen as word-final heh)
    "ۀ": "ۂ",  # ۀ heh + yeh above       -> ۂ heh goal + hamza above
    "ة": "ۃ",  # ة Arabic teh marbuta    -> ۃ Urdu teh marbuta goal
    # Note: ھ (U+06BE, do-chashmi heh) is a *different* letter in Urdu; it
    # marks aspiration (بھی, کھانا) and must never be merged with ہ.
}

# ---------------------------------------------------------------------------
# 2c. Digits -> ASCII. ASCII is the most common convention in modern Urdu
#     news/web text, it is shared with code-mixed English, and it means the
#     tokenizer learns one set of number tokens instead of three.
# ---------------------------------------------------------------------------
_DIGIT_MAP: dict[str, str] = {}
for _i in range(10):
    _DIGIT_MAP[chr(0x0660 + _i)] = str(_i)  # Arabic-Indic digits \u0660-\u0669
    _DIGIT_MAP[chr(0x06F0 + _i)] = str(_i)  # Extended Arabic-Indic (Urdu) \u06f0-\u06f9
_DIGIT_MAP["٫"] = "."  # ٫ Arabic decimal separator
_DIGIT_MAP["٬"] = ","  # ٬ Arabic thousands separator
_DIGIT_MAP["٪"] = "%"  # ٪ Arabic percent sign

# ---------------------------------------------------------------------------
# 2d. Invisible / formatting characters to delete outright.
# ---------------------------------------------------------------------------
_DELETE: list[str] = [
    "ـ",  # ـ tatweel (kashida): purely typographic stretching
    "\u00ad",  # soft hyphen
    "\u061c",  # Arabic letter mark (bidi)
    "\u200b",  # zero-width space
    "\u200e", "\u200f",  # LRM / RLM
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",  # bidi embeddings/overrides
    "\u2060",  # word joiner
    "\u2066", "\u2067", "\u2068", "\u2069",  # bidi isolates
    "\ufeff",  # byte-order mark / zero-width no-break space
]

# ---------------------------------------------------------------------------
# 2e. Every Unicode space separator (plus tab/vt/ff) becomes a plain space.
# ---------------------------------------------------------------------------
_SPACES: list[str] = [
    "\t", "\v", "\f",
    "\u00a0",  # no-break space (very common in scraped HTML: &nbsp;)
    "\u1680",
    *[chr(c) for c in range(0x2000, 0x200B)],  # en/em/thin/hair spaces, ...
    "\u202f",  # narrow no-break space
    "\u205f",  # medium mathematical space
    "\u3000",  # ideographic space
]


def _build_table() -> dict[int, str | None]:
    """Build the single ``str.translate`` table used by :func:`normalize`."""
    table: dict[int, str | None] = {}

    # (a) Arabic presentation forms -> base letters. Each glyph is decomposed
    # with NFKC on its own and the result is then passed through the letter
    # and digit maps, so e.g. the isolated-form Arabic yeh (U+FEF1) lands on
    # Urdu yeh in one step.
    follow_up = {**_LETTER_MAP, **_DIGIT_MAP}
    for start, end in ((0xFB50, 0xFDFF), (0xFE70, 0xFEFE)):
        for cp in range(start, end + 1):
            ch = chr(cp)
            if unicodedata.category(ch) == "Cn":  # unassigned code point
                continue
            expanded = unicodedata.normalize("NFKC", ch)
            # Isolated harakat (U+FE70-FE7F) and shadda ligatures
            # (U+FC5E-FC63) decompose to " " + mark; the space is an artefact
            # of the isolated glyph, not text, so drop it.
            if expanded[:1] == " " and len(expanded) > 1:
                expanded = expanded.lstrip(" ")
            if expanded != ch:
                table[cp] = "".join(follow_up.get(c, c) for c in expanded)

    for src, dst in follow_up.items():
        table[ord(src)] = dst
    for ch in _DELETE:
        table[ord(ch)] = None
    for ch in _SPACES:
        table[ord(ch)] = " "
    # Remaining C0/C1 control characters (except \n, which we keep, and the
    # whitespace controls mapped above) carry no text.
    for cp in list(range(0x00, 0x20)) + list(range(0x7F, 0xA0)):
        if cp not in table and cp != 0x0A:
            table[cp] = None
    return table


#: The full translation table, exposed so the report/data card can list it.
NORMALIZATION_TABLE: dict[int, str | None] = _build_table()

# ---------------------------------------------------------------------------
# Regexes for steps 1, 4, 5, 6 (compiled once at import time).
# ---------------------------------------------------------------------------
_NEWLINES = regex.compile(r"\r\n?|[\u2028\u2029\u0085]")

_ZWNJ = "\u200c"
# Letters that only join to the *previous* letter. A ZWNJ after one of these
# can never change rendering, so it is redundant.
_RIGHT_JOINING = "آأإاٱدڈذرڑزژوؤۓےۃءة"
_ZWNJ_RUN = regex.compile(r"\u200c{2,}")
_ZWNJ_REDUNDANT = regex.compile(
    rf"(?<=[{_RIGHT_JOINING}]\p{{M}}*)\u200c"  # after a non-forward-joining letter
    r"|(?<![\p{L}\p{M}])\u200c"                 # not preceded by a letter/mark
    r"|\u200c(?![\p{L}\p{M}])"                  # not followed by a letter/mark
)

# ZWJ is meaningless between Arabic-script letters (they join anyway) but is
# essential inside emoji sequences such as 👩\u200d👩\u200d👧, so only remove it next to
# Arabic script.
_ARABIC_CHAR = r"[\u0600-\u06ff\u0750-\u077f]"
_ZWJ_ARABIC = regex.compile(rf"(?<={_ARABIC_CHAR})\u200d|\u200d(?={_ARABIC_CHAR})")

_MULTI_SPACE = regex.compile(r" {2,}")
_SPACE_AROUND_NL = regex.compile(r" *\n *")
_MULTI_NEWLINE = regex.compile(r"\n{2,}")


def normalize(text: str) -> str:
    """Return ``text`` in canonical Urdu form.

    The function is idempotent: ``normalize(normalize(t)) == normalize(t)``.

    >>> normalize("كتاب") == "کتاب"          # Arabic kaf -> Urdu kaf
    True
    >>> normalize("پاکستان   ۲۰۲۶") == "پاکستان 2026"
    True
    """
    if not text:
        return ""

    # 1. Line endings.
    text = _NEWLINES.sub("\n", text)

    # 2. Presentation forms, letter/digit maps, deletions, exotic spaces.
    text = text.translate(NORMALIZATION_TABLE)

    # 3. Canonical composition and diacritic ordering.
    text = unicodedata.normalize("NFC", text)

    # 4. Yeh + hamza-above has no precomposed form after we mapped Arabic yeh
    #    to Urdu yeh, so rebuild the standard Urdu letter ئ (U+0626).
    text = text.replace("ی\u0654", "ئ")

    # 5. ZWJ next to Arabic script is a no-op; ZWNJ is kept only where it
    #    actually prevents a join.
    if "\u200d" in text:
        text = _ZWJ_ARABIC.sub("", text)
    if _ZWNJ in text:
        text = _ZWNJ_RUN.sub(_ZWNJ, text)
        text = _ZWNJ_REDUNDANT.sub("", text)

    # 6. Whitespace: single spaces, no padding around newlines, no blank lines.
    text = _MULTI_SPACE.sub(" ", text)
    text = _SPACE_AROUND_NL.sub("\n", text)
    text = _MULTI_NEWLINE.sub("\n", text)
    return text.strip()


if __name__ == "__main__":
    # Normalise stdin to stdout:  python normalize.py < raw.txt > clean.txt
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.write(normalize(sys.stdin.read()))
