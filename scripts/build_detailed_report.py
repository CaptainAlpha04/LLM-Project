"""Render the detailed report (Markdown export of our write-up) to an A4 PDF.

Adds a standalone university cover page, puts the comparison chart back in
place of the export's placeholder, sets Urdu in Noto Nastaliq Urdu, and
prints with headless Edge (page numbers in the footer).

Usage::

    python scripts/build_detailed_report.py \\
        --md docs/reports/detailed_report.md --chart docs/reports/fertility_chart.png \\
        --out submission/CS417_A1_Group2_Detailed_Report.pdf
"""

from __future__ import annotations

import argparse
import base64
import html
import re
import shutil
import subprocess
from pathlib import Path

import markdown

LOGO = Path("docs/reports/nust_logo.svg")

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "msedge", "chromium", "google-chrome",
]

COVER = """
<section class="cover">
  <img class="logo" src="{logo}" alt="NUST logo">
  <div class="uni">NATIONAL UNIVERSITY OF SCIENCES AND TECHNOLOGY</div>
  <div>School of Electrical Engineering and Computer Science</div>
  <div>Department of Computing</div>
  <div class="gap"></div>
  <div>CS 417: Large Language Models (2+1)</div>
  <div class="gap"></div>
  <div class="title">Assignment 1<br>Build an Urdu BPE Tokenizer from Scratch</div>
  <div class="gap"></div>
  <div class="label">Submitted by</div>
  <div>Muhammad Ali Imran (Qalam ID 455280), BSCS 13E, Group 2</div>
  <div>Muhammad Waleed (Qalam ID 455706), BSCS 13C, Group 2</div>
  <div class="gap-sm"></div>
  <div class="label">Submitted to</div>
  <div>Dr. Naima Iltaf</div>
  <div class="gap-sm"></div>
  <div>11 October 2026</div>
</section>
"""

CSS = """
@page { size: A4; margin: 25mm 25mm 25mm 25mm;
        @bottom-center { content: counter(page); font: 11pt 'Times New Roman', Times, serif; } }
@page :first { @bottom-center { content: none; } }
body { font-family: 'Times New Roman', Times, serif; font-size: 12pt; line-height: 1.28; color: #000; }
h2 { font-size: 14pt; font-weight: bold; margin: 20px 0 6px; }
h3 { font-size: 12pt; font-weight: bold; font-style: italic; margin: 14px 0 4px; }
p { margin: 0 0 8px; text-align: justify; }
ul, ol { margin: 4px 0 8px; padding-left: 26px; }
li { margin: 2px 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 10px 0 12px; font-size: 10.5pt;
        border-top: 1.5px solid #000; border-bottom: 1.5px solid #000; }
tr { page-break-inside: avoid; }
th, td { padding: 3px 6px; vertical-align: top; text-align: left; border: none; }
th { border-bottom: 1px solid #000; font-weight: bold; }
code, pre { font-family: 'Courier New', Courier, monospace; font-size: 10pt; }
pre { margin: 8px 0; padding: 0 0 0 12px; white-space: pre-wrap; word-break: break-all; }
figure { margin: 12px 0; text-align: center; page-break-inside: avoid; }
figure img { width: 92%; }
figcaption { font-size: 10.5pt; margin-top: 4px; }
a { color: #000; }
.ur { font-family: 'Times New Roman', Times, serif; direction: rtl; unicode-bidi: isolate; }
.cover { height: 245mm; display: flex; flex-direction: column; align-items: center; justify-content: center;
         text-align: center; page-break-after: always; font-size: 13pt; line-height: 1.5; }
.cover .logo { width: 38mm; margin-bottom: 18px; }
.cover .uni { font-size: 15pt; font-weight: bold; }
.cover .title { font-size: 18pt; font-weight: bold; line-height: 1.4; }
.cover .label { font-weight: bold; }
.cover .gap { height: 46px; } .cover .gap-sm { height: 18px; }
"""


_ARABIC = "[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff\u200c]"
_URDU_RUN = re.compile(f"{_ARABIC}+(?:[ ]+{_ARABIC}+)*")


def build_html(md_text: str, chart_png: Path) -> str:
    # The NUST crest (from Wikipedia, NUST_Vector.svg) is embedded as a data URI.
    logo_uri = "data:image/svg+xml;base64," + base64.b64encode(LOGO.read_bytes()).decode()
    md_text = md_text.replace("\ufffd", "\u00b7")
    # The cover page replaces the doc title, byline and title block.
    md_text = md_text[md_text.index("## 1. Summary"):]
    # Put the chart back where the export left a placeholder.
    img = base64.b64encode(chart_png.read_bytes()).decode()

    def figure(m: re.Match) -> str:
        cap = html.unescape(m.group(1)).replace("\\]", "").strip()
        return (f'<figure><img src="data:image/png;base64,{img}" alt="Tokens per word by tokenizer">'
                f"<figcaption>Figure 1: Tokens per word for four tokenizers on normalised text (lower is better).</figcaption></figure>")

    md_text = re.sub(r"^&#91;embedded content: (.*)$", figure, md_text, flags=re.M)
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    # Set Urdu runs (letters, marks, ZWNJ, spaces between Urdu words) in Nastaliq;
    # English and digits stay in the body font. Code blocks are left alone.
    parts = re.split(r"(<pre>.*?</pre>)", body, flags=re.S)
    body = "".join(part if part.startswith("<pre>") else _URDU_RUN.sub(lambda m: f'<span class="ur">{m.group(0)}</span>', part)
                   for part in parts)
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{COVER.replace('{logo}', logo_uri)}{body}</body></html>"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", type=Path, default=Path("docs/reports/detailed_report_short.md"))
    ap.add_argument("--chart", type=Path, default=Path("docs/reports/fertility_chart.png"))
    ap.add_argument("--out", type=Path, default=Path("submission/CS417_A1_Group2_Detailed_Report.pdf"))
    args = ap.parse_args()
    html_path = args.out.with_suffix(".html")
    html_path.write_text(build_html(args.md.read_text(encoding="utf-8"), args.chart), encoding="utf-8")
    browser = next(b for b in BROWSERS if Path(b).exists() or shutil.which(b))
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--virtual-time-budget=15000", f"--print-to-pdf={args.out.resolve()}",
                    html_path.resolve().as_uri()], check=True, timeout=240)
    html_path.unlink()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
