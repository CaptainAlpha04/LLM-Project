"""Extract plain text from Urdu Wikimedia XML dumps.

Works for Wikipedia, Wikisource, Wikibooks and Wikiquote dumps
(``<project>-latest-pages-articles.xml.bz2`` from dumps.wikimedia.org).

Markup stripping is done in two passes:

1. **Regex pre-pass** removes constructs whose *content* we never want:
   ``<ref>`` footnotes, comments, ``{| tables |}``, galleries, math, file /
   image / category links (in both English and Urdu namespace names).
2. **mwparserfromhell** parses what is left and ``strip_code`` drops
   templates while keeping the visible text of links and formatting.

Afterwards everything from a trailing "references / external links / see
also" heading onwards is cut, headings are turned into plain lines, and list
bullets are removed. Redirects and non-article namespaces are skipped.

Usage::

    python -m collection.wikimedia data/raw/wikimedia/urwiki-latest-pages-articles.xml.bz2 \\
        --source wikipedia --out data/interim/wikipedia
"""

from __future__ import annotations

import argparse
import bz2
import os
import re
import sys
from defusedxml import ElementTree as ET  # hardened against XXE / entity expansion
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

import mwparserfromhell
from tqdm import tqdm

from collection.common import ShardWriter

LICENCE = "CC BY-SA 4.0 (text), GFDL; https://dumps.wikimedia.org/legal.html"

# Namespace prefixes for files, images and categories (English + Urdu).
_MEDIA_NS = r"(?:File|Image|Category|Media|فائل|تصویر|زمرہ|ملف)"

_PRE_PASS = [
    re.compile(r"<!--.*?-->", re.S),                                  # comments
    re.compile(r"<ref[^>/]*/>", re.I),                                # <ref name=x />
    re.compile(r"<ref[^>]*>.*?</ref>", re.I | re.S),                  # <ref>...</ref>
    re.compile(r"<(gallery|math|chem|score|timeline|syntaxhighlight|source|code|imagemap)[^>]*>.*?</\1>", re.I | re.S),
    re.compile(r"\{\|.*?\|\}", re.S),                                 # tables (non-nested)
    re.compile(rf"\[\[\s*{_MEDIA_NS}\s*:[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", re.I),  # files/cats
    re.compile(r"__[A-Z]+__"),                                       # __NOTOC__ etc.
]

# Headings after which the rest of an article is apparatus, not prose.
_TAIL_HEADINGS = re.compile(
    r"^=+\s*(حوالہ جات|حوالے|حواشی|بیرونی روابط|بیرونی رابط|بیرونی ربط|مزید دیکھیے|مزید دیکھیں|مزید پڑھیے|"
    r"کتابیات|ماخذ|مآخذ|References|External links|See also|Notes|Bibliography)\s*=+\s*$",
    re.M,
)
_HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$", re.M)
_LIST_MARK = re.compile(r"^[*#:;]+\s*", re.M)
_LEFTOVER = re.compile(r"\[\[|\]\]|\{\{|\}\}|'''|''")
_BLANKS = re.compile(r"\n{2,}")


def wikitext_to_plain(wikitext: str) -> str:
    """Convert one page's wikitext to plain text."""
    text = wikitext
    for pat in _PRE_PASS:
        text = pat.sub("", text)
    m = _TAIL_HEADINGS.search(text)
    if m:
        text = text[: m.start()]
    try:
        text = mwparserfromhell.parse(text).strip_code(normalize=True, collapse=True)
    except Exception:  # pathological markup: fall back to the regex-only text
        pass
    text = _HEADING.sub(lambda mm: mm.group(2), text)
    text = _LIST_MARK.sub("", text)
    text = _LEFTOVER.sub("", text)
    lines = [ln.strip() for ln in text.split("\n")]
    return _BLANKS.sub("\n", "\n".join(ln for ln in lines if ln)).strip()


def iter_pages(dump_path: Path) -> Iterator[tuple[str, str, str]]:
    """Stream ``(page_id, title, wikitext)`` for main-namespace, non-redirect pages."""
    opener = bz2.open if dump_path.suffix == ".bz2" else open
    with opener(dump_path, "rb") as fh:
        ns = ""
        for event, elem in ET.iterparse(fh, events=("start", "end")):
            tag = elem.tag.rsplit("}", 1)[-1]
            if event == "start":
                if not ns and elem.tag.startswith("{"):
                    ns = elem.tag[: elem.tag.index("}") + 1]
                continue
            if tag != "page":
                continue
            if elem.findtext(f"{ns}ns") == "0" and elem.find(f"{ns}redirect") is None:
                text = elem.findtext(f"{ns}revision/{ns}text") or ""
                yield elem.findtext(f"{ns}id") or "", elem.findtext(f"{ns}title") or "", text
            elem.clear()


def _convert(item: tuple[str, str, str]) -> tuple[str, str, str]:
    pid, title, wikitext = item
    return pid, title, wikitext_to_plain(wikitext)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", type=Path)
    ap.add_argument("--source", required=True, help="e.g. wikipedia, wikisource")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lang-host", default="ur", help="subdomain used to build page URLs")
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    project = {"wikipedia": "wikipedia", "wikisource": "wikisource",
               "wikibooks": "wikibooks", "wikiquote": "wikiquote"}.get(args.source, args.source)
    kept = skipped = 0
    with ShardWriter(args.out) as w, Pool(args.workers) as pool:
        for pid, title, text in tqdm(pool.imap(_convert, iter_pages(args.dump), chunksize=64), desc=args.source):
            if len(text) < args.min_chars:
                skipped += 1
                continue
            w.write({
                "id": f"{args.source}-{pid}",
                "source": args.source,
                "title": title,
                "url": f"https://{args.lang_host}.{project}.org/wiki/{title.replace(' ', '_')}",
                "text": text,
            })
            kept += 1
    print(f"{args.source}: kept {kept:,} pages ({w.text_bytes / 2**20:,.1f} MiB), skipped {skipped:,} short pages")


if __name__ == "__main__":
    main()
