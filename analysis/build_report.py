"""Assemble ``report.pdf`` (at most four pages) from the analysis outputs.

Inputs: ``analysis/results/analysis.json`` (from :mod:`analysis.analyze_tokenizer`),
the tokenizer file's metadata (training time and machine), and
``data/final/manifest.json``. The report is rendered as HTML (Noto Nastaliq
Urdu for Urdu text, right-to-left where needed) and printed to PDF with a
headless Chromium-based browser (Edge on Windows).

Usage::

    python -m analysis.build_report --out report.pdf
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

from bpe import URDU_PATTERN

RESULTS = Path("analysis/results")
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "msedge", "chromium", "google-chrome", "chrome",
]

CSS = """
@page { size: A4; margin: 14mm 13mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.6pt; line-height: 1.32; color: #111; }
h1 { font-size: 14pt; margin: 0 0 2px; } h2 { font-size: 10.5pt; margin: 9px 0 3px; border-bottom: 1px solid #999; }
.sub { color: #555; margin-bottom: 6px; }
table { border-collapse: collapse; width: 100%; margin: 3px 0 5px; font-size: 7.8pt; }
th, td { border: 1px solid #bbb; padding: 1.5px 4px; text-align: left; vertical-align: top; }
th { background: #eee; } td.n { text-align: right; font-variant-numeric: tabular-nums; }
.ur { font-family: 'Noto Nastaliq Urdu', 'Segoe UI', serif; direction: rtl; unicode-bidi: isolate; }
.mono { font-family: Consolas, monospace; font-size: 7.4pt; }
.cols { display: flex; gap: 10px; } .cols > div { flex: 1; min-width: 0; }
img { width: 100%; } p { margin: 3px 0; }
"""


def _esc(s: object) -> str:
    return html.escape(str(s))


def _tok(s: str) -> str:
    """Render a token: Urdu in Nastaliq, hex bytes in monospace."""
    if s.startswith("0x"):
        return f'<span class="mono">{_esc(s)}</span>'
    return f'<span class="ur">{_esc(s)}</span>'


def _table(head: list[str], rows: list[list[str]], numeric: set[int] = frozenset()) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join(
        "<tr>" + "".join(f'<td class="n">{c}</td>' if i in numeric else f"<td>{c}</td>" for i, c in enumerate(r)) + "</tr>"
        for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def build_html(res: dict, meta: dict, manifest: dict) -> str:
    q1, q2, extras = res["q1"], res["q2"], res["extras"]
    tr = manifest.get("totals", {}).get("train", {})
    m = meta.get("metadata", {})
    mach = m.get("machine", {})

    # ---------------- Q2 tables ----------------
    def row(inp, tok):
        return next((r for r in q2 if r["input"] == inp and r["tokenizer"] == tok and
                     (r["normalised"] or inp == "test.txt")), None)

    toks = list(dict.fromkeys(r["tokenizer"] for r in q2))
    inputs = list(dict.fromkeys(r["input"] for r in q2))
    fert_rows = [[_esc(i)] + [f"{row(i, t)['tokens_per_word']:.2f}" if row(i, t) else "" for t in toks] for i in inputs]
    ours_test, o200k_test = row("test.txt", toks[0]), row("test.txt", "o200k_base")
    gpt2_test = row("test.txt", "gpt2")
    saving = 1 - ours_test["tokens"] / o200k_test["tokens"] if o200k_test else 0

    # ---------------- Q1 table ----------------
    listed = q1["listed_merges"]
    first50 = [r for r in listed if r["merge"] <= 50]
    every5k = [r for r in listed if r["merge"] > 50]
    def mrow(r):
        flag = "letter" if r["rebuilds_letter"] else ("partial" if not r["valid_utf8"] else "")
        return [str(r["merge"]), _tok(r["left"]), _tok(r["right"]), _tok(r["token"]), flag]
    half = (len(first50) + 1) // 2
    longest = q1["longest_tokens"]

    # ---------------- Q3 ----------------
    q3 = res["q3_ranked"]

    img = ""
    fig = RESULTS / "fertility.png"
    if fig.exists():
        img = f'<img src="data:image/png;base64,{base64.b64encode(fig.read_bytes()).decode()}">'

    first_word = q1.get("first_whole_word") or {}
    out = [f"<html><head><meta charset='utf-8'>"
           "<link href='https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap' rel='stylesheet'>"
           f"<style>{CSS}</style></head><body>"]
    out.append("<h1>Urdu Byte-Level BPE Tokenizer from Scratch: Report</h1>"
               "<div class='sub'>CS 417 Large Language Models, Assignment 1</div>")

    out.append("<h2>Setup</h2><p>"
               f"Corpus: <b>{tr.get('bytes', 0) / 2**30:.2f} GiB</b> train text, {tr.get('docs', 0):,} documents, "
               f"{tr.get('words', 0) / 1e9:.2f}B words (see DATA_CARD.md). "
               f"Tokenizer: 256 bytes + <code>&lt;|endoftext|&gt;</code> (256) + 49,743 merges, trained on the full "
               f"<code>train.txt</code> ({m.get('distinct_pretokens', 0):,} distinct pre-tokens) in "
               f"<b>{m.get('seconds_total', 0) / 60:.1f} min</b> wall-clock "
               f"({m.get('seconds_counting', 0) / 60:.1f} min parallel counting, {m.get('seconds_merging', 0) / 60:.1f} min "
               f"merging) on {_esc(mach.get('processor', ''))}, {mach.get('logical_cpus', '')} threads, Python "
               f"{_esc(mach.get('python', ''))}. The fast trainer reproduces the reference trainer's merges exactly on a "
               "1 MB sample.</p>")
    out.append("<p><b>Pre-tokenisation.</b> <span class='mono'>" + _esc(URDU_PATTERN) + "</span><br>"
               "Words are <span class='mono'>[\\p{L}\\p{M}][\\p{L}\\p{M}\\u200c]*</span>: combining marks (zabar, zer, "
               "pesh, shadda, hamza) and ZWNJ stay inside the word, whereas GPT-2's <span class='mono'>\\p{L}+</span> "
               f"cuts <span class='ur'>اُردُو</span> into five pieces. Digits are single pre-tokens (best for "
               f"sub-billion LMs, Yang et al. ICLR 2025). Our pattern gives {extras['pretokens_per_word']['our_regex']:.3f} "
               f"pre-tokens/word vs {extras['pretokens_per_word']['gpt2_regex']:.3f} for GPT-2's.</p>")

    out.append("<h2>Q1. What did the merges learn?</h2><div class='cols'><div>")
    out.append(_table(["#", "left", "right", "token", ""], [mrow(r) for r in first50[:half]], {0}))
    out.append("</div><div>")
    out.append(_table(["#", "left", "right", "token", ""], [mrow(r) for r in first50[half:]], {0}))
    out.append("</div></div>")
    out.append(_table(["merge", "left", "right", "token"], [mrow(r)[:4] for r in every5k], {0}))
    out.append(f"<p><b>Letter rebuilds.</b> Merge {q1['first_letter_rebuild_merge']} is the first to rebuild a two-byte "
               f"letter; {q1['n_letter_rebuilds_in_first_100']} of the first 100 merges complete an Arabic-script letter "
               "(lead byte 0xD8–0xDB + continuation byte). Merges that join a space or letter to a bare lead byte "
               f"(e.g. <span class='mono'>␣ + 0xD8</span>) are not valid UTF-8 alone; {q1['invalid_utf8_tokens']} tokens "
               f"({q1['invalid_utf8_share']:.2%} of merges) are such partial tokens. The first whole word is "
               f"{_tok(first_word.get('token', ''))} at merge {first_word.get('merge', '?')}.</p>")
    out.append("<p><b>20 longest tokens:</b> " + ", ".join(
        f"{_tok(t['token'])} ({t['chars']})" for t in longest) + ". The longest tokens are long Urdu compounds and "
        "transliterated proper nouns, code-mixed English words, and runs of dots (table-of-contents leaders): "
        "a visible fingerprint of the web-crawl share of the corpus.</p>")

    out.append("<h2>Q2. Comparison with existing tokenizers</h2><div class='cols'><div>")
    out.append(_table(["input (normalised)"] + [_esc(t) for t in toks], fert_rows, set(range(1, len(toks) + 1))))
    out.append("<p>Tokens per whitespace word (lower is better).</p></div><div>" + img + "</div></div>")
    if ours_test and o200k_test and gpt2_test:
        out.append(f"<p>On <code>test.txt</code> our tokenizer needs <b>{ours_test['tokens_per_word']:.2f}</b> tokens/word "
                   f"({ours_test['bytes_per_token']:.2f} bytes/token) vs {o200k_test['tokens_per_word']:.2f} for o200k and "
                   f"{gpt2_test['tokens_per_word']:.2f} for GPT-2: <b>{saving:.0%} fewer tokens than o200k</b> and "
                   f"{gpt2_test['tokens'] / ours_test['tokens']:.1f}× fewer than GPT-2, so a model sees that much more Urdu "
                   "per context window and per FLOP. The gains are largest on names and diacritised text, which GPT-2-style "
                   "patterns fragment. English-heavy and Roman-Urdu text favour o200k, whose vocabulary is mostly Latin "
                   f"script. Rényi efficiency (α = 2.5) on test.txt: {extras['renyi_efficiency_alpha_2.5']:.3f}; "
                   f"{extras['vocab_used_on_test']:,} of 50,000 tokens are used on the test sample.</p>")

    out.append("<h2>Q3. Inputs our tokenizer handles badly</h2>")
    chosen = [next(r for r in q3 if r["input"] == name) for name in res.get("q3_inputs", []) if any(
        r["input"] == name for r in q3)] or q3[:3]
    q3_rows = [[_esc(r["input"]), f"<span class='ur'>{_esc(r['text'][:70])}</span>", f"{r['tokens_per_word']:.2f}",
                " · ".join(_tok(t) for t in r["tokens"][:12])] for r in chosen]
    out.append(_table(["input", "text", "tok/word", "first tokens"], q3_rows, {2}))
    out.append("<p>" + _esc(res.get("q3_notes", "")) + "</p>")
    out.append("</body></html>")
    return "".join(out)


def to_pdf(html_path: Path, pdf_path: Path) -> None:
    browser = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if browser is None:
        raise SystemExit("No Chromium-based browser found; open the HTML and print to PDF manually.")
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path.resolve()}", html_path.resolve().as_uri()],
                   check=True, timeout=180)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS / "analysis.json")
    ap.add_argument("--tokenizer", type=Path, default=Path("artifacts/urdu_bpe_50k.json"))
    ap.add_argument("--manifest", type=Path, default=Path("data/final/manifest.json"))
    ap.add_argument("--notes", type=Path, default=Path("docs/reports/q3_notes.md"),
                    help="hand-written interpretation of the Q3 failure cases")
    ap.add_argument("--q3", nargs="+", default=["roman_urdu", "arabic_codepoints", "numbers_and_dates"],
                    help="inputs from analysis/samples.py to discuss as failure cases")
    ap.add_argument("--out", type=Path, default=Path("report.pdf"))
    args = ap.parse_args()

    res = json.loads(args.results.read_text(encoding="utf-8"))
    if args.notes.exists():
        res["q3_notes"] = args.notes.read_text(encoding="utf-8").strip()
    res["q3_inputs"] = args.q3
    meta = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest.exists() else {}
    html_path = args.out.with_suffix(".html")
    html_path.write_text(build_html(res, meta, manifest), encoding="utf-8")
    to_pdf(html_path, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
