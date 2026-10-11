"""Convert the Makhzan corpus (github.com/zeerakahmed/makhzan) to interim shards.

Each ``text/NNNN.xml`` file is one edited article::

    <document><meta><title>...</title>...</meta>
      <body><section><heading>...</heading><p>...</p>...</section></body></document>

We keep the title, section headings and paragraphs, one per line.

Licence: free to use for research and development, but the raw text must
not be redistributed or republished; we only use it inside the course.

Usage::

    python -m collection.makhzan data/raw/makhzan/text --out data/interim/makhzan
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from defusedxml import ElementTree as ET

from collection.common import ShardWriter


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split())


def parse(path: Path) -> dict | None:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return None
    title = _text(root.find("meta/title")) if root.find("meta/title") is not None else ""
    lines = [title] if title else []
    body = root.find("body")
    if body is None:
        return None
    for el in body.iter():
        if el.tag in ("heading", "p", "blockquote", "li"):
            t = _text(el)
            if t:
                lines.append(t)
    link = root.findtext("meta/publication/link") or ""
    return {"id": f"makhzan-{path.stem}", "source": "makhzan", "url": link.strip(),
            "title": title, "text": "\n".join(lines)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/interim/makhzan"))
    args = ap.parse_args()
    bad = 0
    with ShardWriter(args.out) as w:
        for path in sorted(args.text_dir.glob("*.xml")):
            doc = parse(path)
            if doc and doc["text"]:
                w.write(doc)
            else:
                bad += 1
    print(f"makhzan: {w.docs:,} docs, {w.text_bytes / 2**20:,.1f} MiB ({bad} unparsable)")


if __name__ == "__main__":
    main()
