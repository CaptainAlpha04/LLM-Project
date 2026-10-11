"""Rewrite hard-to-read characters in Python sources as escape sequences.

Invisible characters (ZWNJ, ZWJ, BOM, bidi marks, exotic spaces, line
separators), Arabic presentation-form glyphs, and non-ASCII characters used
as regex range endpoints (e.g. ``[\\u0600-\\u06FF]``) are replaced by
``\\uXXXX`` escapes so code review shows exactly which code point is
meant. Ordinary Urdu words (stopword lists, headings) are left readable.

Usage::

    python scripts/escape_invisible.py            # fix files in place
    python scripts/escape_invisible.py --check    # exit 1 if anything would change
"""

from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

BACKSLASH = chr(92)
ROOTS = [".", "tests", "cleaning", "collection", "analysis", "scripts", "model"]


def _needs_escape(text: str, i: int) -> bool:
    c = text[i]
    if ord(c) < 128:
        return False
    cat = unicodedata.category(c)
    if cat in ("Cf", "Zs", "Zl", "Zp", "Cc", "Cn", "Co", "Cs"):
        return True
    if 0xFB50 <= ord(c) <= 0xFEFF:  # presentation forms: look like base letters
        return True
    if cat.startswith("M"):  # a *lone* combining mark would render on the quote/space before it
        prev_cat = unicodedata.category(text[i - 1]) if i else "Zs"
        return not (prev_cat.startswith("L") or prev_cat.startswith("M"))
    prev_c = text[i - 1] if i else ""
    next_c = text[i + 1] if i + 1 < len(text) else ""
    return prev_c == "-" or next_c == "-"  # regex range endpoint


def _escape_char(c: str) -> str:
    cp = ord(c)
    return f"{BACKSLASH}u{cp:04x}" if cp <= 0xFFFF else f"{BACKSLASH}U{cp:08x}"


def escape(text: str) -> str:
    return "".join(_escape_char(c) if _needs_escape(text, i) else c for i, c in enumerate(text))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    changed = []
    for root in ROOTS:
        for path in sorted(Path(root).glob("*.py")):
            old = path.read_text(encoding="utf-8")
            new = escape(old)
            if new != old:
                changed.append(path)
                if not args.check:
                    path.write_text(new, encoding="utf-8")
    for p in changed:
        print(("would fix " if args.check else "fixed ") + str(p))
    sys.exit(1 if (args.check and changed) else 0)


if __name__ == "__main__":
    main()
