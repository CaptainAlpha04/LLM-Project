"""Build the two submission archives without touching the original files.

* ``<name>_LMS.zip``   everything uploaded to the LMS: every git-tracked file
  (code, tokenizer, data card, report, README, docs, tests) plus the crawl
  evidence (per-request logs and robots.txt copies) and any extra files given
  with ``--extra`` (e.g. the detailed report PDF).
* ``<name>_Drive.zip`` the large files shared by link: train/val/test text,
  train/val token arrays, the split manifest, the raw HTML of our own crawl,
  a SHA-256 checksum list and a short README.

Files are streamed into the archives in chunks, so memory stays flat even
for the 23 GB ``train.txt``. Already-compressed files (``.gz``) and the
token arrays (``.bin``) are stored; text is deflated.

Usage::

    python scripts/package_submission.py --out submission \\
        --extra "submission/CS417_A1_Detailed_Report.pdf"
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
import zipfile
from pathlib import Path

NAME = "CS417_A1_Group2_455280_455706"
CHUNK = 16 << 20

DRIVE_FILES = [
    "data/final/train.txt",
    "data/final/val.txt",
    "data/final/test.txt",
    "data/final/train.bin",
    "data/final/val.bin",
    "data/final/manifest.json",
    "data/final/train.json",
    "data/final/val.json",
]

DRIVE_README = """CS 417 Assignment 1 - large files (Group 2: Muhammad Ali Imran 455280, Muhammad Waleed 455706)

train.txt / val.txt / test.txt   cleaned Urdu corpus, UTF-8, <|endoftext|> after every document
                                 (98 / 1 / 1 document split, random.Random(1337))
train.bin / val.bin              token ids from artifacts/urdu_bpe_50k.json, flat numpy uint16 arrays
                                 load with: numpy.memmap("train.bin", dtype=numpy.uint16, mode="r")
manifest.json                    per-split totals and the byte range of each source inside train.txt
train.json / val.json            encoding statistics (tokens, bytes, bytes per token)
scrape_raw/<site>/               raw HTML + extracted text of our own crawl (evidence for the 50 MB rule)
SHA256SUMS.txt                   checksums of every file above

The corpus is shared for grading only and must not be redistributed (see DATA_CARD.md).
"""


def _store(path: Path) -> bool:
    return path.suffix in {".gz", ".bin", ".zst", ".zip", ".pdf", ".png"}


def add_file(zf: zipfile.ZipFile, src: Path, arcname: str, digests: dict[str, str] | None = None) -> None:
    """Stream ``src`` into the archive, hashing it on the way if asked."""
    method = zipfile.ZIP_STORED if _store(src) else zipfile.ZIP_DEFLATED
    info = zipfile.ZipInfo.from_file(src, arcname)
    info.compress_type = method
    h = hashlib.sha256()
    with src.open("rb") as fin, zf.open(info, "w", force_zip64=True) as fout:
        while block := fin.read(CHUNK):
            fout.write(block)
            h.update(block)
    if digests is not None:
        digests[arcname] = h.hexdigest()


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout
    return [Path(p) for p in out.decode("utf-8").split("\0") if p]


def build_lms(out_dir: Path, extras: list[Path]) -> Path:
    dst = out_dir / f"{NAME}_LMS.zip"
    with zipfile.ZipFile(dst, "w", compresslevel=6) as zf:
        for p in tracked_files():
            add_file(zf, p, f"{NAME}/{p.as_posix()}")
        for site in sorted(Path("data/raw/scrape").glob("*")):
            for fname in ("crawl_log.jsonl", "robots.txt"):
                p = site / fname
                if p.exists():
                    add_file(zf, p, f"{NAME}/crawl_evidence/{site.name}/{fname}")
        for p in extras:
            add_file(zf, p, f"{NAME}/{p.name}")
    return dst


def build_drive(out_dir: Path) -> Path:
    dst = out_dir / f"{NAME}_Drive.zip"
    digests: dict[str, str] = {}
    with zipfile.ZipFile(dst, "w", compresslevel=6, allowZip64=True) as zf:
        for f in DRIVE_FILES:
            p = Path(f)
            t = time.perf_counter()
            add_file(zf, p, p.name, digests)
            print(f"  {p.name}: {p.stat().st_size / 2**20:,.0f} MiB in {time.perf_counter() - t:,.0f}s", flush=True)
        for p in sorted(Path("data/raw/scrape").glob("*/pages-*.jsonl.gz")):
            add_file(zf, p, f"scrape_raw/{p.parent.name}/{p.name}", digests)
        zf.writestr("README.txt", DRIVE_README)
        zf.writestr("SHA256SUMS.txt", "".join(f"{d}  {n}\n" for n, d in digests.items()))
    return dst


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("submission"))
    ap.add_argument("--extra", type=Path, nargs="*", default=[])
    ap.add_argument("--only", choices=["lms", "drive"], default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "lms"):
        p = build_lms(args.out, args.extra)
        print(f"wrote {p} ({p.stat().st_size / 2**20:,.1f} MiB)")
    if args.only in (None, "drive"):
        p = build_drive(args.out)
        print(f"wrote {p} ({p.stat().st_size / 2**30:,.2f} GiB)")


if __name__ == "__main__":
    main()
