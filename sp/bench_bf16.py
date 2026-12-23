"""Throughput/memory of pure-bf16 full fine-tuning with torchao's 8-bit AdamW +
bf16 stochastic rounding, *with* gradient accumulation (the realistic setting)."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch

import sp.paths as P
from sp.modeling import causal_lm_loss
from transformers import AutoModelForCausalLM


def run(bs: int, accum: int, opt_name: str, steps: int = 4) -> None:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(P.BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    if opt_name == "torchao8":
        from torchao.optim import AdamW8bit
        opt = AdamW8bit(model.parameters(), lr=1e-5, bf16_stochastic_round=True)
    else:
        from torchao.optim import _AdamW
        opt = _AdamW(model.parameters(), lr=1e-5, bf16_stochastic_round=True)
    x = torch.randint(0, 150000, (bs, 2048), device="cuda")
    try:
        for i in range(steps):
            if i == 1:
                torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(accum):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s, n = causal_lm_loss(model, x, x, return_count=True)
                (s / (n * accum)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tps = bs * 2048 * accum * (steps - 1) / (time.perf_counter() - t0)
        print(f"{opt_name} bs={bs} accum={accum}: {tps:,.0f} tok/s, peak alloc "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, reserved {torch.cuda.max_memory_reserved() / 2**30:.2f}",
              flush=True)
    except torch.OutOfMemoryError:
        print(f"{opt_name} bs={bs} accum={accum}: OOM", flush=True)
    del model, opt
    torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    torch.cuda.set_per_process_memory_fraction(0.93)
    for cfg in [(4, 4, "torchao8"), (8, 2, "torchao8"), (6, 2, "torchao8")]:
        run(*cfg)
