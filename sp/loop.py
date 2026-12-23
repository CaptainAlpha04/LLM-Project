"""A lean, resumable training loop shared by CPT and SFT.

Why not ``transformers.Trainer``: on this 8 GB Windows (WDDM) GPU, Trainer's
extra allocations push reserved memory past VRAM and the driver silently
spills into shared system memory (12x slower). This loop stays at ~5.6 GB
(micro-batch 8 x 2048 tokens) and does only what we need:

* pure-bf16 weights and gradients, torchao 8-bit AdamW with bf16 stochastic
  rounding (unbiased updates without fp32 master weights), activation checkpointing;
* weight decay on matrices only (not on norms, biases or embeddings);
* gradient accumulation normalised by the number of target tokens in the
  *whole* accumulated batch (correct for variable-length SFT batches);
* warmup + WSD (warmup-stable-decay) or cosine schedule; gradient clipping;
* periodic eval / jsonl logging / checkpoint (model + optimizer + step) and resume.
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no silent kernel swaps from the Hub
# Fewer fragmentation OOMs on the 8 GB card (read at first CUDA allocation, so setting it here works).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from sp.modeling import causal_lm_loss


@dataclass
class LoopConfig:
    steps: int
    accum: int
    lr: float
    warmup: int
    schedule: str = "wsd"          # "wsd" | "cosine"
    decay_frac: float = 0.25       # WSD: share of steps in the final linear decay
    min_lr_ratio: float = 0.0
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    clip: float = 1.0
    eval_every: int = 100
    save_every: int = 500
    save_minutes: float = 15.0     # also checkpoint on wall-clock, so a shutdown loses at most this much
    log_every: int = 10


def lr_at(c: LoopConfig, step: int) -> float:
    if step < c.warmup:
        return c.lr * (step + 1) / c.warmup
    if c.schedule == "cosine":
        p = (step - c.warmup) / max(1, c.steps - c.warmup)
        return c.lr * (c.min_lr_ratio + (1 - c.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))
    decay_start = c.steps - int(c.steps * c.decay_frac)
    if step < decay_start:
        return c.lr
    p = (step - decay_start) / max(1, c.steps - decay_start)
    return c.lr * (c.min_lr_ratio + (1 - c.min_lr_ratio) * (1 - p))


def make_optimizer(model, c: LoopConfig):
    """torchao 8-bit AdamW on *bf16* weights with stochastic rounding.

    Pure-bf16 weights + grads + 8-bit states need ~3 GB instead of ~5 GB for fp32
    master weights, which lets micro-batch 8 fit (2.1x the throughput of the fp32
    setup on this GPU, see sp/bench_bf16.py). Stochastic rounding makes the bf16
    weight update unbiased, so small late-schedule updates are not rounded away.
    """
    from torchao.optim import AdamW8bit

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim == 2 and "embed" not in n else no_decay).append(p)
    return AdamW8bit([{"params": decay, "weight_decay": c.weight_decay},
                      {"params": no_decay, "weight_decay": 0.0}],
                     lr=c.lr, betas=(c.beta1, c.beta2), eps=1e-8, bf16_stochastic_round=True)


def _save(model, opt, step: int, out: Path, train_seconds: float) -> None:
    """Crash-safe: write ckpt_tmp, move the old ckpt aside, swap, then delete the old one.

    At any instant at least one complete checkpoint exists (ckpt, or ckpt_old during the swap).
    """
    tmp, dst, old = out / "ckpt_tmp", out / "ckpt", out / "ckpt_old"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "rng": torch.cuda.get_rng_state(), "train_seconds": train_seconds}, tmp / "state.pt")
    (tmp / "complete").touch()
    if dst.exists():
        shutil.rmtree(old, ignore_errors=True)
        dst.rename(old)
    tmp.rename(dst)
    shutil.rmtree(old, ignore_errors=True)


def _latest_ckpt(out: Path) -> Path | None:
    for d in (out / "ckpt", out / "ckpt_old"):
        if (d / "state.pt").exists() and ((d / "complete").exists() or d.name == "ckpt"):
            return d / "state.pt"
    return None


def _truncate_log(path: Path, step: int) -> None:
    """Drop records logged after the checkpoint we resume from (they will be re-run)."""
    if not path.exists():
        return
    keep = [l for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("step", 0) <= step]
    path.write_text("".join(l + "\n" for l in keep), encoding="utf-8")


def train(model, get_batch: Callable[[int, int], dict], c: LoopConfig, out: Path,
          evaluate: Callable[[], dict] | None = None, resume: bool = False) -> None:
    """``get_batch(step, micro)`` returns the micro-batch dict for that position (deterministic)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "loop_config.json").write_text(json.dumps(asdict(c), indent=2), encoding="utf-8")
    # Fail fast with an OOM instead of letting WDDM silently spill into shared memory.
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("VRAM_FRACTION", 0.93)))
    model.cuda().train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = make_optimizer(model, c)
    start, base_seconds = 0, 0.0
    ck = _latest_ckpt(out) if resume else None
    if ck is not None:
        # Our own checkpoint (optimizer state is not tensor-only), never third-party files.
        st = torch.load(ck, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        torch.cuda.set_rng_state(st["rng"].cpu())
        start, base_seconds = st["step"], st.get("train_seconds", 0.0)
        del st
        print(f"resumed at step {start} ({base_seconds / 3600:.2f} h trained so far)", flush=True)
    if start == 0:  # fresh run (or killed before the first checkpoint): start the log over
        (out / "log.jsonl").unlink(missing_ok=True)
    _truncate_log(out / "log.jsonl", start)
    log = open(out / "log.jsonl", "a", encoding="utf-8")

    def emit(rec: dict) -> None:
        rec["mem_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)

    emit({"event": "session_start", "step": start, "wall": time.strftime("%Y-%m-%d %H:%M:%S"),
          "train_seconds": base_seconds, "gpu": torch.cuda.get_device_name()})
    if evaluate and start == 0:
        emit({"step": 0, "tokens": 0, **evaluate()})
    t0, seen, win_loss, win_tok, tokens_total = time.time(), 0, 0.0, 0, 0
    last_save = time.time()
    for step in range(start, c.steps):
        lr = lr_at(c, step)
        for g in opt.param_groups:
            if torch.is_tensor(g["lr"]):  # torchao keeps lr as a tensor (no recompiles)
                g["lr"].fill_(lr)
            else:
                g["lr"] = lr
        batches = [get_batch(step, k) for k in range(c.accum)]
        n_target = sum(int((b["labels"][:, 1:] != -100).sum()) for b in batches)
        # On CUDA OOM (8 GB WDDM card: a rare long/fragmenting batch), drop the partial gradients and redo
        # the whole step with every micro-batch split into smaller row chunks. The loss is a token sum
        # divided by n_target, so the resulting gradient is identical; only speed changes for that step.
        for split in (1, 2, 4, 8):
            try:
                step_loss = 0.0
                for b in batches:
                    rows_n = b["input_ids"].shape[0]
                    chunk = max(1, -(-rows_n // split))
                    for r in range(0, rows_n, chunk):
                        sb = {k: v[r:r + chunk].cuda(non_blocking=True) for k, v in b.items()}
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            s, _ = causal_lm_loss(model, sb["input_ids"], sb["labels"],
                                                  attention_mask=sb.get("attention_mask"), return_count=True)
                        (s / n_target).backward()
                        step_loss += s.item()
                        del sb, s
                break
            except torch.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                gc.collect(); torch.cuda.empty_cache()
                if split == 8:
                    raise
                print(f"OOM at step {step}: retrying with micro-batches split {split * 2}x", flush=True)
        seen += sum(b["input_ids"].numel() for b in batches)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), c.clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        win_loss += step_loss; win_tok += n_target; tokens_total += sum(b["input_ids"].numel() for b in batches)
        if (step + 1) % c.log_every == 0 or step + 1 == c.steps:
            dt = time.time() - t0
            emit({"step": step + 1, "loss": win_loss / win_tok, "grad_norm": gn, "lr": lr,
                  "tok_per_s": seen / dt, "elapsed_h": (base_seconds + dt) / 3600})
            win_loss, win_tok = 0.0, 0
        if evaluate and ((step + 1) % c.eval_every == 0 or step + 1 == c.steps):
            emit({"step": step + 1, **evaluate()})
        due = (step + 1) % c.save_every == 0 or time.time() - last_save > c.save_minutes * 60
        if due and step + 1 < c.steps:
            _save(model, opt, step + 1, out, base_seconds + time.time() - t0)
            last_save = time.time()
    total = base_seconds + time.time() - t0
    emit({"event": "train_done", "step": c.steps, "train_seconds": total, "train_hours": total / 3600,
          "wall": time.strftime("%Y-%m-%d %H:%M:%S")})
    log.close()
    (out / "train_time.json").write_text(json.dumps({"train_hours": total / 3600, "steps": c.steps}), encoding="utf-8")
    for d in ("ckpt", "ckpt_old", "ckpt_tmp"):
        shutil.rmtree(out / d, ignore_errors=True)


def save_final(model, tok, out: Path) -> Path:
    final = out / "final"
    model.to(torch.bfloat16)
    model.config.use_cache = True
    model.save_pretrained(final, safe_serialization=True)
    tok.save_pretrained(final)
    return final
