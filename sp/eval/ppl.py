"""Held-out perplexity on Urdu (A1 val split) and English (FineWeb-Edu, separate file).

Documents are concatenated (EOS after each) and cut into 2048-token windows;
perplexity = exp(mean token NLL). Every model here shares the Qwen2.5 tokenizer,
so token-level perplexities are directly comparable. Urdu is also broken down
by source group (curated text, Wikipedia, web crawl).

Usage::

    python -m sp.eval.ppl --model checkpoints/cpt_main/final --name cpt_main
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import torch

import sp.paths as P
from sp.train_cpt import eval_loss
from transformers import AutoModelForCausalLM, AutoTokenizer

GROUPS = {"curated": {"scraped_news", "makhzan", "wikisource", "wikibooks", "wikiquote"},
          "wikipedia": {"wikipedia"}, "web": {"fineweb2", "hplt3", "madlad"}}


def chunks(tok, docs: list[str], seq: int = 2048, max_seqs: int = 300) -> torch.Tensor:
    ids: list[int] = []
    for d in docs:
        ids += tok(d, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(ids) >= seq * max_seqs:
            break
    n = min(len(ids) // seq, max_seqs)
    return torch.tensor(ids[:n * seq]).view(n, seq)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(P.BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    ur = [json.loads(l) for l in open(P.EVAL / "ppl_urdu.jsonl", encoding="utf-8")]
    en = [json.loads(l)["text"] for l in open(P.EVAL / "ppl_english.jsonl", encoding="utf-8")]
    sets = {"urdu": [r["text"] for r in ur], "english": en}
    for g, srcs in GROUPS.items():
        sets[f"urdu_{g}"] = [r["text"] for r in ur if r["source"] in srcs]
    res = {}
    for k, docs in sets.items():
        c = chunks(tok, docs, max_seqs=300 if k in ("urdu", "english") else 100)
        loss = eval_loss(model, c)
        res[k] = {"loss": loss, "ppl": math.exp(loss), "tokens": c.numel()}
        print(f"{a.name} {k}: ppl {math.exp(loss):.3f} ({c.numel():,} tok)", flush=True)
    out = P.RESULTS / "ppl" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.model, **res}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
