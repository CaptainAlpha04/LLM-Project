"""Generate chat responses for the eval prompt sets and score the automatic metrics.

For every model (base, official Instruct, our checkpoints) and every prompt set
(judge, translation, summarisation) the same ChatML prompt is used (Qwen's own
template, default system prompt), decoded greedily with a mild repetition penalty.

Automatic metrics written to ``results/gen/<model_name>/metrics.json``:
  * chrF++ (sacrebleu) for translation en->ur, ur->en and XL-Sum Urdu summaries;
  * language consistency: share of responses whose script matches the expected
    answer language (Urdu: >= 70% of letters Arabic-script; English: <= 10%).

Usage::

    python -m sp.eval.generate --model checkpoints/sft_cpt/final --name sft_cpt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import sacrebleu
import torch

import sp.paths as P
from transformers import AutoModelForCausalLM, AutoTokenizer

ARABIC = re.compile(r"[\u0600-\u06FF]")
LATIN = re.compile(r"[A-Za-z]")
SETS = {"judge": ("judge_prompts.jsonl", 640), "translation": ("translation.jsonl", 512),
        "summarization": ("summarization.jsonl", 256), "gsm8k": ("gsm8k.jsonl", 512)}
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def gsm_correct(resp: str, ref: str) -> bool:
    tail = resp.split("Answer:")[-1] if "Answer:" in resp else resp
    nums = NUM.findall(tail.replace(",", ""))
    if not nums:
        return False
    try:
        return abs(float(nums[-1 if "Answer:" not in resp else 0].rstrip(".")) - float(ref)) < 1e-6
    except ValueError:
        return False


def urdu_ratio(t: str) -> float:
    a, l = len(ARABIC.findall(t)), len(LATIN.findall(t))
    return a / max(1, a + l)


def lang_ok(text: str, lang: str) -> bool:
    r = urdu_ratio(text)
    return r >= 0.7 if lang == "ur" else r <= 0.1


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new: int, bs: int = 16) -> list[str]:
    tok.padding_side = "left"
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    out = [""] * len(texts)
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05,
                           eos_token_id=stop, pad_token_id=tok.pad_token_id)
        for i, seq in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            out[i] = tok.decode(seq, skip_special_tokens=True).strip()
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()

    # Base checkpoints ship no chat template: always use the Instruct tokenizer (same vocab).
    tok = AutoTokenizer.from_pretrained(P.INSTRUCT_MODEL)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    out_dir = P.RESULTS / "gen" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "metrics.json"
    metrics = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    for s in a.sets:
        fname, max_new = SETS[s]
        rows = [json.loads(l) for l in open(P.EVAL / fname, encoding="utf-8")]
        t0 = time.time()
        hyps = generate(model, tok, [r["prompt"] for r in rows], max_new, a.bs)
        with open(out_dir / f"{s}.jsonl", "w", encoding="utf-8") as fh:
            for r, h in zip(rows, hyps):
                fh.write(json.dumps({**r, "response": h}, ensure_ascii=False) + "\n")
        m = {"lang_consistency": sum(lang_ok(h, r["lang"]) for r, h in zip(rows, hyps)) / len(rows),
             "minutes": (time.time() - t0) / 60}
        if s == "translation":
            for d in ("en->ur", "ur->en"):
                sel = [(h, r["reference"]) for r, h in zip(rows, hyps) if r["direction"] == d]
                m[f"chrf++_{d}"] = sacrebleu.corpus_chrf([h for h, _ in sel], [[r for _, r in sel]], word_order=2).score
        if s == "gsm8k":
            m["accuracy"] = sum(gsm_correct(h, r["reference"]) for r, h in zip(rows, hyps)) / len(rows)
        if s == "summarization":
            m["chrf++"] = sacrebleu.corpus_chrf(hyps, [[r["reference"] for r in rows]], word_order=2).score
        metrics[s] = m
        print(f"{a.name} {s}: {m}", flush=True)
    mpath.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
