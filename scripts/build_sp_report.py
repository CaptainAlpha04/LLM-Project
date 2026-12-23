"""Render the semester-project report (Markdown) to an A4 PDF, in the Assignment 1 house style.

Adds the university cover page, embeds every figure (Markdown image syntax,
alt text = caption) as a data URI, sets Urdu runs right-to-left, and prints
with headless Edge (page numbers in the footer).

Usage::

    python scripts/build_sp_report.py --kind assignment   # 4-6 page submission report
    python scripts/build_sp_report.py --kind research     # full research report
"""

from __future__ import annotations

import argparse
import base64
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

sys.path.insert(0, str(Path(__file__).parent))
from build_detailed_report import BROWSERS, CSS, LOGO, _URDU_RUN  # noqa: E402  same look as A1

COVER = """
<section class="cover">
  <img class="logo" src="{logo}" alt="NUST logo">
  <div class="uni">NATIONAL UNIVERSITY OF SCIENCES AND TECHNOLOGY</div>
  <div>School of Electrical Engineering and Computer Science</div>
  <div>Department of Computing</div>
  <div class="gap"></div>
  <div>CS 417: Large Language Models (2+1)</div>
  <div class="gap"></div>
  <div class="title">Semester Project: {kind}<br>Small but Fluent: Adapting Qwen2.5-0.5B into a<br>Bilingual Urdu–English Assistant</div>
  <div class="gap"></div>
  <div class="label">Submitted by</div>
  <div>Muhammad Ali Imran (Qalam ID 455280), BSCS 13E, Group 2</div>
  <div>Muhammad Waleed (Qalam ID 455706), BSCS 13C, Group 2</div>
  <div class="gap-sm"></div>
  <div class="label">Submitted to</div>
  <div>Dr. Naima Iltaf</div>
  <div class="gap-sm"></div>
  <div>24 December 2026</div>
</section>
"""

EXTRA_CSS = """
@page { size: A4; margin: 18mm 20mm 20mm 20mm; }
body { font-size: 11pt; line-height: 1.24; }
h2 { font-size: 13pt; margin: 14px 0 5px; }
h3 { font-size: 11pt; margin: 10px 0 3px; }
table { font-size: 9.5pt; page-break-inside: avoid; margin: 6px 0 8px; }
th, td { padding: 2px 5px; }
figure { margin: 8px 0; }
figure img { width: 88%; }
figcaption { text-align: left; font-size: 10pt; }
p.tcap { font-size: 10pt; margin-top: -6px; text-align: left; }
h2 + p, h3 + p { margin-top: 0; }
td, th { white-space: normal; }
"""


KINDS = {
    "assignment": ("Technical Report", "docs/reports/assignment_report.md", "submission/CS417_SP_Group2_Technical_Report.pdf"),
    "research": ("Research Report", "docs/reports/research_report.md", "submission/CS417_SP_Group2_Research_Report.pdf"),
}


def build_html(md_text: str, root: Path, kind: str = "Technical Report") -> str:
    logo_uri = "data:image/svg+xml;base64," + base64.b64encode(LOGO.read_bytes()).decode()

    def figure(m: re.Match) -> str:
        cap, path = m.group(1), root / m.group(2)
        img = base64.b64encode(path.read_bytes()).decode()
        num, _, rest = cap.partition(":")
        return (f'<figure><img src="data:image/png;base64,{img}" alt="{html.escape(rest.strip())}">'
                f"<figcaption><b>{html.escape(num)}.</b> {html.escape(rest.strip())}</figcaption></figure>")

    md_text = re.sub(r"^!\[([^\]]+)\]\(([^)]+)\)\s*$", figure, md_text, flags=re.M)
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body = re.sub(r"<p><em>(Table \d+\..*?)</em></p>", r'<p class="tcap"><em>\1</em></p>', body)
    parts = re.split(r"(<pre>.*?</pre>|<img [^>]*>)", body, flags=re.S)
    body = "".join(part if part.startswith(("<pre>", "<img")) else
                   _URDU_RUN.sub(lambda m: f'<span class="ur">{m.group(0)}</span>', part) for part in parts)
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            f"<style>{CSS}{EXTRA_CSS}</style></head><body>{COVER.replace('{logo}', logo_uri).replace('{kind}', kind)}{body}</body></html>")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=list(KINDS), default="assignment")
    ap.add_argument("--md", type=Path, default=None, help="override the kind's Markdown source")
    ap.add_argument("--out", type=Path, default=None, help="override the kind's output PDF")
    ap.add_argument("--keep-html", action="store_true")
    a = ap.parse_args()
    label, md_default, out_default = KINDS[a.kind]
    a.md, a.out = a.md or Path(md_default), a.out or Path(out_default)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    html_path = a.out.with_suffix(".html")
    html_path.write_text(build_html(a.md.read_text(encoding="utf-8"), Path("."), label), encoding="utf-8")
    browser = next(b for b in BROWSERS if Path(b).exists() or shutil.which(b))
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--virtual-time-budget=15000", f"--print-to-pdf={a.out.resolve()}",
                    html_path.resolve().as_uri()], check=True, timeout=240)
    if not a.keep_html:
        html_path.unlink()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
