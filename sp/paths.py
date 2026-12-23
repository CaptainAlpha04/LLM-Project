"""Shared paths and constants for the semester project.

Everything large lives under ``data/sp/`` (git-ignored); checkpoints under
``checkpoints/``; small results (metrics JSON, plots) under ``results/``.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DATA = ROOT / "data" / "sp"
RAW = DATA / "raw"          # downloaded third-party files, untouched
CPT = DATA / "cpt"          # tokenised CPT mixes
SFT = DATA / "sft"          # chat-formatted SFT jsonl
EVAL = DATA / "eval"        # eval sets (held-out)
CKPT = ROOT / "checkpoints"
RESULTS = ROOT / "results"

A1_FINAL = ROOT / "data" / "final"
A1_CLEANED = ROOT / "data" / "cleaned"
A1_WORK = ROOT / "data" / "work"

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 1337

for _p in (RAW, CPT, SFT, EVAL, CKPT, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)
