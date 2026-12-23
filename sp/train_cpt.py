"""Stage 2: continual pre-training (CPT) of Qwen2.5-0.5B on an Urdu/English mix.

Full-parameter training (0.5B fits an 8 GB GPU with fp32 master weights,
8-bit AdamW, activation checkpointing and Liger's fused linear+CE loss; see
``sp/loop.py``). Sequences are 2048-token windows cut from the packed Urdu and
English token streams; each window comes from the Urdu pool with probability
``--urdu-frac``, so the mix ratio is exact and every run sees the same Urdu
documents in the same order (the ablation changes only the ratio).

Every ``--eval-steps`` it reports held-out loss / perplexity on Urdu (A1 val
split) and English (FineWeb-Edu, a separate file), so forgetting is visible live.

Example::

    python -m sp.train_cpt --name cpt_main --urdu-frac 0.75 --tokens 150e6
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import torch

import sp.paths as P
from sp.loop import LoopConfig, save_final, train
from sp.modeling import causal_lm_loss
from transformers import AutoModelForCausalLM, AutoTokenizer


class MixedPackedData:
    def __init__(self, urdu: np.ndarray, english: np.ndarray, urdu_frac: float, seq_len: int,
                 n_seqs: int, seed: int):
        self.pools, self.seq = [urdu, english], seq_len
        n_ur = round(n_seqs * urdu_frac)
        n_en = n_seqs - n_ur
        assert n_ur * seq_len <= len(urdu), f"Urdu pool too small: need {n_ur * seq_len:,} tokens"
        assert n_en * seq_len <= len(english), f"English pool too small: need {n_en * seq_len:,} tokens"
        # Chunks are taken in pool order (pools are document-shuffled); pools interleave randomly.
        items = np.array([(0, i) for i in range(n_ur)] + [(1, i) for i in range(n_en)], dtype=np.int64)
        self.items = items[np.random.default_rng(seed).permutation(len(items))]

    def batch(self, start: int, bs: int) -> dict:
        rows = [self.pools[p][c * self.seq:(c + 1) * self.seq].astype(np.int64) for p, c in self.items[start:start + bs]]
        x = torch.from_numpy(np.stack(rows))
        return {"input_ids": x, "labels": x}


def load_eval_chunks(path, tok, seq_len: int, max_seqs: int) -> torch.Tensor:
    """Pack held-out documents (each followed by EOS) into fixed windows."""
    ids: list[int] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            ids.extend(tok(json.loads(line)["text"], add_special_tokens=False)["input_ids"])
            ids.append(tok.eos_token_id)
            if len(ids) >= seq_len * max_seqs:
                break
    n = min(len(ids) // seq_len, max_seqs)
    return torch.tensor(ids[:n * seq_len]).view(n, seq_len)


@torch.no_grad()
def eval_loss(model, chunks: torch.Tensor, bs: int = 4) -> float:
    was_training = model.training
    model.eval()
    tot, cnt = 0.0, 0
    for i in range(0, len(chunks), bs):
        x = chunks[i:i + bs].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, n = causal_lm_loss(model, x, x, return_count=True)
        tot += s.item(); cnt += n.item()
    model.train(was_training)
    torch.cuda.empty_cache()  # on WDDM, reserved memory past VRAM spills into slow shared memory
    return tot / cnt


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", default=P.BASE_MODEL)
    ap.add_argument("--urdu-frac", type=float, default=0.75)
    ap.add_argument("--tokens", type=float, default=150e6)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.0)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--min-warmup", type=int, default=20)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--eval-seqs", type=int, default=96)
    ap.add_argument("--save-steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=P.SEED)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-save", action="store_true", help="keep logs/metrics only (sweeps, ablations)")
    a = ap.parse_args()

    out = P.CKPT / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_args.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(P.BASE_MODEL)
    urdu = np.memmap(P.CPT / "urdu.bin", dtype=np.uint32, mode="r")
    english = np.memmap(P.CPT / "english.bin", dtype=np.uint32, mode="r")
    tokens_per_step = a.seq_len * a.micro_bs * a.accum
    steps = int(a.tokens // tokens_per_step)
    data = MixedPackedData(urdu, english, a.urdu_frac, a.seq_len, steps * a.micro_bs * a.accum, a.seed)
    print(f"{a.name}: {steps} steps x {tokens_per_step:,} tok = {steps * tokens_per_step / 1e6:.1f}M tokens, "
          f"urdu_frac={a.urdu_frac}", flush=True)

    eval_sets = {
        "urdu": load_eval_chunks(P.EVAL / "ppl_urdu.jsonl", tok, a.seq_len, a.eval_seqs),
        "english": load_eval_chunks(P.EVAL / "ppl_english.jsonl", tok, a.seq_len, a.eval_seqs),
    }
    model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16, attn_implementation="sdpa")

    def evaluate() -> dict:
        r = {}
        for k, ch in eval_sets.items():
            loss = eval_loss(model, ch)
            r[f"eval_{k}_loss"], r[f"eval_{k}_ppl"] = loss, math.exp(loss)
        return r

    cfg = LoopConfig(steps=steps, accum=a.accum, lr=a.lr, warmup=max(a.min_warmup, int(steps * a.warmup_frac)),
                     schedule="wsd", decay_frac=a.decay_frac, min_lr_ratio=a.min_lr_ratio, weight_decay=0.1,
                     eval_every=a.eval_steps, save_every=a.save_steps)
    mb = a.micro_bs
    train(model, lambda step, k: data.batch((step * a.accum + k) * mb, mb), cfg, out, evaluate, a.resume)
    if not a.no_save:
        print(f"saved {save_final(model, tok, out)}", flush=True)


if __name__ == "__main__":
    main()
