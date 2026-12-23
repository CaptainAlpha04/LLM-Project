"""LLM-as-a-judge: single-answer grading of every model's responses to the 64 judge prompts.

Any OpenAI-compatible chat endpoint works (default: a local LM Studio server).
The judge sees the user prompt, the reference when one exists (summaries,
translations) and one response at a time, and returns JSON scores (1-10):

  helpfulness  - does it do what was asked, correctly and completely?
  fluency      - is it natural, grammatical text in the response language?
  language     - is it in the language the prompt calls for?
  overall      - holistic score

Responses are graded independently (no positional bias) and the model name is
never shown to the judge. Results: ``results/judge/<judge_tag>/<model>.jsonl``.

Usage::

    python -m sp.eval.judge --models base instruct sft_cpt sft_base \\
        --api http://localhost:1234/v1 --judge-model qwen/qwen3-8b
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

import sp.paths as P

RUBRIC = """You are a strict, fair evaluator of AI assistant responses in Urdu and English.

Rate the RESPONSE to the USER PROMPT on a 1-10 scale for each criterion:
- helpfulness: does it correctly and completely do what the user asked? Penalise factual errors,
  hallucinated facts, wrong arithmetic, missing parts, truncation, and repetition loops.
- fluency: is the text natural and grammatical in its language (Urdu or English)?
- language: does it answer in the language the prompt calls for? A prompt written in Urdu must be
  answered in Urdu, a prompt in English in English, unless the prompt explicitly asks for a
  translation or another language. Wrong language or heavy unnecessary code-switching scores <= 3.
- overall: holistic quality, considering all of the above.
{ref_note}
Score 1-2 for empty, irrelevant or nonsensical output; 9-10 only for excellent, fully correct output.
Reply with ONLY a JSON object, no other text:
{{"helpfulness": int, "fluency": int, "language": int, "overall": int, "reason": "<one short sentence>"}}

USER PROMPT:
<<<
{prompt}
>>>
{ref_block}
RESPONSE:
<<<
{response}
>>>"""


def judge_one(api: str, model: str, key: str, row: dict, retries: int = 4) -> dict:
    ref = row.get("reference")
    content = RUBRIC.format(
        prompt=row["prompt"], response=row["response"] or "(empty)",
        ref_note="A human REFERENCE answer is given; use it to judge correctness, but do not require wording to match." if ref else "",
        ref_block=f"REFERENCE:\n<<<\n{ref}\n>>>\n" if ref else "")
    body = {"model": model, "temperature": 0.0, "max_tokens": 400,
            "messages": [{"role": "user", "content": content + "\n/no_think"}]}
    for attempt in range(retries):
        try:
            r = requests.post(f"{api}/chat/completions", json=body, timeout=600,
                              headers={"Authorization": f"Bearer {key}"} if key else {})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
            m = re.search(r"\{.*\}", text, re.S)
            s = json.loads(m.group(0))
            return {k: s.get(k) for k in ("helpfulness", "fluency", "language", "overall", "reason")}
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(2 * (attempt + 1))
    return {"error": err}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="names under results/gen/")
    ap.add_argument("--api", default="http://localhost:1234/v1")
    ap.add_argument("--judge-model", default="qwen/qwen3-8b")
    ap.add_argument("--key-env", default="JUDGE_API_KEY", help="env var holding the API key, if any")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    key = os.environ.get(a.key_env, "")
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", a.judge_model)
    out_dir = P.RESULTS / "judge" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in a.models:
        rows = [json.loads(l) for l in open(P.RESULTS / "gen" / name / "judge.jsonl", encoding="utf-8")]
        with ThreadPoolExecutor(a.workers) as ex:
            scores = list(ex.map(lambda r: judge_one(a.api, a.judge_model, key, r), rows))
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r, s in zip(rows, scores):
                fh.write(json.dumps({"id": r["id"], "task": r["task"], "lang": r["lang"], **s}, ensure_ascii=False) + "\n")
        ok = [(r, s) for r, s in zip(rows, scores) if isinstance(s.get("overall"), (int, float))]
        agg = {"n_scored": len(ok), "n_failed": len(rows) - len(ok)}
        for crit in ("overall", "helpfulness", "fluency", "language"):
            agg[crit] = sum(s[crit] for _, s in ok) / max(1, len(ok))
        for key_ in ("task", "lang"):
            for v in sorted({r[key_] for r, _ in ok}):
                sel = [s["overall"] for r, s in ok if r[key_] == v]
                agg[f"overall_{key_}={v}"] = sum(sel) / len(sel)
        summary[name] = agg
        print(name, json.dumps(agg), flush=True)
    path = out_dir / "summary.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**old, **summary}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
