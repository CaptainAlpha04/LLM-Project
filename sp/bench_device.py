"""On-device footprint and single-stream decode speed of the chat model.

Measures, for batch size 1 (one user, as on a phone or laptop):
  * weight size on disk and parameter count;
  * prefill + decode throughput on CPU (fp32 and bf16, several thread counts) and on the GPU;
  * peak process memory (RSS) on CPU.

Writes ``results/device/bench.json``.

    python -m sp.bench_device --model checkpoints/sft_cpt/final
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sp.paths as P

PROMPT = "پاکستان کے شمالی علاقوں کی سیر کے بارے میں ایک مختصر مضمون لکھیں۔"


def run(model, tok, device: str, new_tokens: int) -> dict:
    msgs = [{"role": "user", "content": PROMPT}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    kw = dict(max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
              pad_token_id=tok.pad_token_id)
    model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)  # warm-up
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(**enc, max_new_tokens=1, do_sample=False, pad_token_id=tok.pad_token_id)
    if device == "cuda":
        torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = model.generate(**enc, **kw)
    if device == "cuda":
        torch.cuda.synchronize()
    t_all = time.perf_counter() - t0
    n = out.shape[1] - enc["input_ids"].shape[1]
    return {"prompt_tokens": int(enc["input_ids"].shape[1]), "new_tokens": int(n),
            "first_token_s": round(t_prefill, 3),
            "decode_tok_s": round((n - 1) / max(t_all - t_prefill, 1e-6), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(P.CKPT / "sft_cpt" / "final"))
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--threads", type=int, nargs="+", default=[4, 8, 16])
    a = ap.parse_args()
    out_dir = P.RESULTS / "device"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    files = list(Path(a.model).glob("*.safetensors"))
    res: dict = {"model": a.model, "weights_mb_bf16": round(sum(f.stat().st_size for f in files) / 2**20, 1),
                 "cpu": [], "gpu": None}
    proc = psutil.Process()
    for dtype in (torch.float32, torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).eval()
        res["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
        for th in a.threads:
            torch.set_num_threads(th)
            with torch.inference_mode():
                r = run(model, tok, "cpu", a.new_tokens)
            r.update(dtype=str(dtype).split(".")[-1], threads=th, rss_mb=round(proc.memory_info().rss / 2**20))
            print(r, flush=True)
            res["cpu"].append(r)
        del model
    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            r = run(model, tok, "cuda", a.new_tokens)
        r.update(dtype="bfloat16", device=torch.cuda.get_device_name(),
                 peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20))
        print(r, flush=True)
        res["gpu"] = r
    res["cpu_name"] = os.environ.get("PROCESSOR_IDENTIFIER", "")
    (out_dir / "bench.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
