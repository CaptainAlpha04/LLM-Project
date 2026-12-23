"""Stage 3: supervised fine-tuning (SFT) with the ChatML template.

* Template: Qwen2.5's ChatML (``<|im_start|>role ... <|im_end|>``), identical to
  Qwen2.5-0.5B-Instruct, so the official baseline and our models are prompted the same way.
* Loss on assistant tokens only (each assistant turn's content and its closing
  ``<|im_end|>``, so the model learns when to stop); system and user tokens are masked.
* Full-parameter training (``sp/loop.py``) from any starting checkpoint (``--init``):
  the CPT model (our pipeline) or the original base model (ablation Q2: direct SFT).
* Length-grouped micro-batches under a padded-token budget (little padding waste),
  shuffled every epoch; the loss is normalised over all target tokens of a step.

Example::

    python -m sp.train_sft --name sft_cpt  --init checkpoints/cpt_main/final
    python -m sp.train_sft --name sft_base --init Qwen/Qwen2.5-0.5B
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch

import sp.paths as P
from sp.loop import LoopConfig, save_final, train
from sp.modeling import causal_lm_loss
from transformers import AutoModelForCausalLM, AutoTokenizer

ASSISTANT = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.S)


def encode_chat(tok, messages: list[dict], max_len: int) -> tuple[list[int], list[int]] | None:
    text = tok.apply_chat_template(messages, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None  # dropping beats truncating away the answer
    spans = [m.span(1) for m in ASSISTANT.finditer(text)]
    labels = [t if any(a <= s and e <= b for a, b in spans) else -100
              for t, (s, e) in zip(ids, enc["offset_mapping"])]
    if all(x == -100 for x in labels):
        return None
    return ids, labels


def load(path: Path, tok, max_len: int, limit: int | None = None) -> list[tuple[list[int], list[int]]]:
    cache = path.with_suffix(f".tok{max_len}.pt")
    if limit is None and cache.exists() and cache.stat().st_mtime > path.stat().st_mtime:
        rows = torch.load(cache, weights_only=True)  # our own cache of token-id lists
        print(f"{path.name}: {len(rows):,} examples (cached)", flush=True)
        return rows
    rows, dropped = [], 0
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit and i >= limit:
                break
            r = encode_chat(tok, json.loads(line)["messages"], max_len)
            if r is None:
                dropped += 1
            else:
                rows.append(r)
    n_tok = sum(len(r[0]) for r in rows)
    n_lab = sum(sum(x != -100 for x in r[1]) for r in rows)
    print(f"{path.name}: {len(rows):,} examples ({dropped} dropped), {n_tok / 1e6:.1f}M tokens, "
          f"{n_lab / 1e6:.1f}M trained", flush=True)
    if limit is None:
        torch.save(rows, cache)
    return rows


def make_microbatches(rows, budget: int, seed: int) -> list[list[int]]:
    """Group example indices of similar length so that len(batch) * max_len <= budget."""
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    # sort within large random buckets: length-grouping without a fully deterministic length order
    out = []
    for k in range(0, len(idx), 4096):
        bucket = sorted(idx[k:k + 4096], key=lambda i: len(rows[i][0]))
        cur, cur_max = [], 0
        for i in bucket:
            L = len(rows[i][0])
            if cur and (len(cur) + 1) * max(cur_max, L) > budget:
                out.append(cur); cur, cur_max = [], 0
            cur.append(i); cur_max = max(cur_max, L)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


def collate(rows, idx: list[int], pad_id: int, multiple: int = 64) -> dict:
    n = max(len(rows[i][0]) for i in idx)
    n = (n + multiple - 1) // multiple * multiple
    ids = torch.full((len(idx), n), pad_id)
    lab = torch.full((len(idx), n), -100)
    att = torch.zeros((len(idx), n), dtype=torch.long)
    for j, i in enumerate(idx):
        x, y = rows[i]
        ids[j, :len(x)] = torch.tensor(x)
        lab[j, :len(y)] = torch.tensor(y)
        att[j, :len(x)] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


@torch.no_grad()
def val_loss(model, rows, pad_id: int, budget: int = 8192) -> float:
    model.eval()
    tot = cnt = 0.0
    for mb in make_microbatches(rows, budget, 0):
        b = {k: v.cuda() for k, v in collate(rows, mb, pad_id).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, n = causal_lm_loss(model, b["input_ids"], b["labels"], attention_mask=b["attention_mask"],
                                  return_count=True)
        tot += s.item(); cnt += n.item()
    model.train()
    torch.cuda.empty_cache()
    return tot / cnt


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", required=True, help="checkpoint dir or HF id to fine-tune")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--micro-tokens", type=int, default=16384, help="padded tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--eval-steps", type=int, default=200)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N examples")
    ap.add_argument("--seed", type=int, default=P.SEED)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    out = P.CKPT / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_args.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")
    torch.manual_seed(a.seed)
    # Always the Instruct tokenizer: same vocabulary as base, and it carries the ChatML template.
    tok = AutoTokenizer.from_pretrained(P.INSTRUCT_MODEL)
    rows = load(P.SFT / "train.jsonl", tok, a.max_len, a.limit)
    val = load(P.SFT / "val.jsonl", tok, a.max_len, 300 if a.limit else None)
    epochs = [make_microbatches(rows, a.micro_tokens, a.seed + e) for e in range(a.epochs)]
    micro = [mb for ep in epochs for mb in ep]
    steps = len(micro) // a.accum
    print(f"{a.name}: {a.epochs} epochs, {len(micro):,} micro-batches -> {steps:,} steps", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.generation_config.eos_token_id = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    cfg = LoopConfig(steps=steps, accum=a.accum, lr=a.lr, warmup=max(10, int(steps * a.warmup_frac)),
                     schedule="cosine", min_lr_ratio=a.min_lr_ratio, weight_decay=0.0,
                     eval_every=a.eval_steps, save_every=a.save_steps)
    pad = tok.pad_token_id
    train(model, lambda step, k: collate(rows, micro[step * a.accum + k], pad), cfg, out,
          lambda: {"eval_sft_loss": val_loss(model, val, pad)}, a.resume)
    final = save_final(model, tok, out)
    model.generation_config.save_pretrained(final)
    print(f"saved {final}", flush=True)


if __name__ == "__main__":
    main()
