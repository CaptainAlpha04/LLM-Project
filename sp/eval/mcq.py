"""Multiple-choice knowledge / comprehension benchmarks (log-likelihood scoring).

Benchmarks (English and Urdu versions measure transfer *and* forgetting):

* Belebele (``eng_Latn`` / ``urd_Arab``): 900 reading-comprehension questions on the
  same FLORES passages in both languages.
* MMLU-en (Global-MMLU ``en`` test, stratified 1,500-question sample).
* UrduMMLU (MBZUAI; native Urdu questions from Pakistani board / entrance exams,
  stratified 1,500-question sample).

Protocol (lm-eval-harness style): k=3 fixed few-shot examples, letter options,
prediction = argmax over the log-probabilities of " A".." D" after ``Answer:``.
The same raw-text prompt is used for base and chat models, so differences come
from the weights, not the prompt format.

Usage::

    python -m sp.eval.mcq --model checkpoints/sft_cpt/final --out results/mcq/sft_cpt.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch

import sp.paths as P
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = ["A", "B", "C", "D"]
K_SHOT = 3
N_SAMPLE = 1500


def _fmt(q: dict, with_answer: bool) -> str:
    s = (f"Passage: {q['passage']}\n" if q.get("passage") else "") + f"Question: {q['question']}\n"
    s += "".join(f"{L}. {o}\n" for L, o in zip(LETTERS, q["options"]))
    return s + "Answer:" + (f" {LETTERS[q['answer']]}\n\n" if with_answer else "")


def belebele(lang: str) -> list[dict]:
    rows = [json.loads(l) for l in open(P.RAW / f"facebook__belebele/data/{lang}.jsonl", encoding="utf-8")]
    rows.sort(key=lambda r: (r["link"], int(r["question_number"])))  # same order in both languages
    return [{"passage": r["flores_passage"], "question": r["question"],
             "options": [r[f"mc_answer{i}"] for i in range(1, 5)], "answer": int(r["correct_answer_num"]) - 1,
             "group": "all"} for r in rows]


def mmlu_en() -> list[dict]:
    t = pq.read_table(P.RAW / "CohereLabs__Global-MMLU/en/test-00000-of-00001.parquet").to_pylist()
    return [{"question": r["question"], "options": [r[f"option_{c}"] for c in "abcd"],
             "answer": "ABCD".index(r["answer"]), "group": r["subject_category"]} for r in t]


def urdu_mmlu() -> list[dict]:
    t = json.load(open(P.RAW / "MBZUAI__UrduMMLU/urdummlu.json", encoding="utf-8"))
    out = []
    for r in t:
        if sorted(r["options"]) != LETTERS:
            continue
        out.append({"question": r["question"], "options": [r["options"][L] for L in LETTERS],
                    "answer": LETTERS.index(r["correct_key"]), "group": r["domain"]})
    return out


BENCHES = {"belebele_en": lambda: belebele("eng_Latn"), "belebele_ur": lambda: belebele("urd_Arab"),
           "mmlu_en": mmlu_en, "mmlu_ur": urdu_mmlu}


def split_shots(items: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(P.SEED)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    shots = [items[i] for i in idx[:K_SHOT]]
    rest = [items[i] for i in idx[K_SHOT:]]
    if len(rest) > N_SAMPLE:  # stratified by group
        by: dict[str, list] = {}
        for it in rest:
            by.setdefault(it["group"], []).append(it)
        rest = []
        for g, lst in sorted(by.items()):
            rest += lst[:max(1, round(N_SAMPLE * len(lst) / (len(idx) - K_SHOT)))]
    return shots, rest


@torch.no_grad()
def score(model, tok, prompts: list[str], max_tokens: int = 8192) -> list[int]:
    """Batches are capped by padded token count (Urdu few-shot prompts reach ~4k tokens)."""
    letter_ids = [tok(f" {L}", add_special_tokens=False)["input_ids"][-1] for L in LETTERS]
    tok.padding_side = "left"
    lens = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    order = sorted(range(len(prompts)), key=lambda i: lens[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lens[i] > max_tokens:
            batches.append(cur); cur = []
        cur.append(i)
    batches.append(cur)
    out = [0] * len(prompts)
    for idx in batches:
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        for i, v in zip(idx, logits[:, letter_ids].argmax(-1).tolist()):
            out[i] = v
    return out


def evaluate(model, tok, benches: list[str]) -> dict:
    res = {}
    for name in benches:
        items = BENCHES[name]()
        shots, test = split_shots(items)
        prefix = "".join(_fmt(s, True) for s in shots)
        preds = score(model, tok, [prefix + _fmt(q, False) for q in test])
        correct = [p == q["answer"] for p, q in zip(preds, test)]
        groups: dict[str, list] = {}
        for c, q in zip(correct, test):
            groups.setdefault(q["group"], []).append(c)
        res[name] = {"acc": sum(correct) / len(correct), "n": len(correct),
                     "by_group": {g: sum(v) / len(v) for g, v in groups.items()}}
        print(f"  {name}: {res[name]['acc']:.4f} (n={len(correct)})", flush=True)
    return res


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--benches", nargs="+", default=list(BENCHES))
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    res = evaluate(model, tok, a.benches)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"model": a.model, **res}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
