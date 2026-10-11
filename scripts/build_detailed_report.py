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

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "msedge", "chromium", "google-chrome",
]

COVER = """
<section class="cover">
  <div class="uni">National University of Sciences and Technology (NUST)</div>
  <div class="school">School of Electrical Engineering and Computer Science (SEECS)</div>
  <div class="dept">Department of Computing</div>
  <div class="rule"></div>
  <div class="course">CS 417: Large Language Models (2+1)<br>Spring 2026</div>
  <div class="title">Assignment 1<br>Build an Urdu BPE Tokenizer from Scratch</div>
  <div class="clo">CLO 3: Develop and apply LLM based solutions for practical NLP problems
     using suitable interaction and adaptation strategies.</div>
  <table class="members">
    <tr><th>Group 2</th><th>Name</th><th>Class</th><th>Qalam ID</th></tr>
    <tr><td>Member 1</td><td>Muhammad Ali Imran</td><td>BSCS 13E</td><td>455280</td></tr>
    <tr><td>Member 2</td><td>Muhammad Waleed</td><td>BSCS 13C</td><td>455706</td></tr>
  </table>
  <div class="meta"><b>Submitted to:</b> Naima Iltaf</div>
  <div class="meta"><b>Date of submission:</b> 11 October 2026</div>
</section>
"""

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm;
        @bottom-center { content: "Page " counter(page) " of " counter(pages);
                         font: 9pt 'Segoe UI', sans-serif; color: #666; } }
@page :first { @bottom-center { content: none; } }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.5; color: #111; }
h2 { font-size: 15pt; margin: 22px 0 6px; padding-bottom: 3px; border-bottom: 1.5px solid #1f3b70; color: #1f3b70; }
h3 { font-size: 12pt; margin: 14px 0 4px; color: #222; }
p { margin: 5px 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 10px; font-size: 9pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #c8c8c8; padding: 3px 6px; vertical-align: top; }
th { background: #eef1f7; text-align: left; }
code, pre { font-family: Consolas, 'Courier New', monospace; font-size: 8.6pt; }
pre { background: #f5f5f5; border: 1px solid #ddd; padding: 8px; white-space: pre-wrap; word-break: break-all; }
figure { margin: 10px 0; text-align: center; page-break-inside: avoid; }
figure img { width: 100%; }
figcaption { font-size: 8.5pt; color: #555; }
a { color: #1f3b70; }
.ur { font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; unicode-bidi: isolate; line-height: 1.2; }
.cover { height: 247mm; display: flex; flex-direction: column; align-items: center; justify-content: center;
         text-align: center; page-break-after: always; font-family: 'Segoe UI', Arial, sans-serif; }
.cover .uni { font-size: 20pt; font-weight: 700; color: #1f3b70; }
.cover .school { font-size: 13pt; margin-top: 6px; }
.cover .dept { font-size: 12pt; margin-top: 2px; }
.cover .rule { width: 60%; border-top: 2px solid #1f3b70; margin: 26px 0; }
.cover .course { font-size: 14pt; font-weight: 600; }
.cover .title { font-size: 22pt; font-weight: 700; margin: 26px 0 14px; line-height: 1.3; }
.cover .clo { font-size: 10.5pt; color: #444; width: 75%; margin-bottom: 34px; }
.cover table.members { width: 80%; font-size: 11pt; margin-bottom: 26px; }
.cover table.members th, .cover table.members td { padding: 6px 10px; text-align: center; }
.cover .meta { font-size: 12pt; margin: 3px 0; }
"""


_ARABIC = "[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff\u200c]"
_URDU_RUN = re.compile(f"{_ARABIC}+(?:[ ]+{_ARABIC}+)*")


def build_html(md_text: str, chart_png: Path) -> str:
    md_text = md_text.replace("\ufffd", "\u00b7")
    # The cover page replaces the doc title, byline and title block.
    md_text = md_text[md_text.index("## 1. Summary"):]
    # Put the chart back where the export left a placeholder.
    img = base64.b64encode(chart_png.read_bytes()).decode()

    def figure(m: re.Match) -> str:
        cap = html.unescape(m.group(1)).replace("\\]", "").strip()
        return (f'<figure><img src="data:image/png;base64,{img}" alt="Tokens per word by tokenizer">'
                f"<figcaption>Figure 1. Tokens per word on normalised text (lower is better). Source: {html.escape(cap)}</figcaption></figure>")

    md_text = re.sub(r"^&#91;embedded content: (.*)$", figure, md_text, flags=re.M)
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    # Set Urdu runs (letters, marks, ZWNJ, spaces between Urdu words) in Nastaliq;
    # English and digits stay in the body font. Code blocks are left alone.
    parts = re.split(r"(<pre>.*?</pre>)", body, flags=re.S)
    body = "".join(part if part.startswith("<pre>") else _URDU_RUN.sub(lambda m: f'<span class="ur">{m.group(0)}</span>', part)
                   for part in parts)
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<link href='https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&display=swap' rel='stylesheet'>"
        f"<style>{CSS}</style></head><body>{COVER}{body}</body></html>"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", type=Path, default=Path("docs/reports/detailed_report.md"))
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
