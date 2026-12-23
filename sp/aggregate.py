"""Collect every metric into results/summary.md (+ JSON) and draw the report figures.

Figures (results/figures/):
  cpt_curves.png      train loss + held-out Urdu/English PPL vs tokens for the main CPT run
  ablation_mix.png    Q1: Urdu share vs Urdu/English PPL and Belebele accuracy
  lr_sweep.png        held-out loss vs tokens per learning rate
  sft_curves.png      SFT train / val loss for both SFT arms (Q2)

    python -m sp.aggregate
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sp.paths as P

FIG = P.RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAMES = {"base": "Qwen2.5-0.5B (base)", "instruct": "Qwen2.5-0.5B-Instruct", "cpt_main": "Ours: CPT only",
         "sft_cpt": "Ours: CPT → SFT", "sft_base": "Ablation: SFT only (no CPT)",
         "instruct_1.5b": "Qwen2.5-1.5B-Instruct", "instruct_3b": "Qwen2.5-3B-Instruct"}


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def fmt(x, p=1, pct=False):
    if x is None:
        return "–"
    return f"{100 * x:.{p}f}" if pct else f"{x:.{p}f}"


def tables() -> str:
    out = []
    models = [m for m in NAMES if (P.RESULTS / "ppl" / f"{m}.json").exists() or (P.RESULTS / "mcq" / f"{m}.json").exists()
              or (P.RESULTS / "gen" / m / "metrics.json").exists()]
    out.append("### Perplexity and multiple-choice accuracy\n")
    out.append("| Model | PPL ur ↓ | PPL en ↓ | Belebele ur | Belebele en | UrduMMLU | MMLU en |")
    out.append("|---|---|---|---|---|---|---|")
    for m in models:
        pp, mc = load_json(P.RESULTS / "ppl" / f"{m}.json"), load_json(P.RESULTS / "mcq" / f"{m}.json")
        g = lambda k: mc.get(k, {}).get("acc")
        out.append(f"| {NAMES[m]} | {fmt(pp.get('urdu', {}).get('ppl'), 2)} | {fmt(pp.get('english', {}).get('ppl'), 2)} | "
                   f"{fmt(g('belebele_ur'), pct=True)} | {fmt(g('belebele_en'), pct=True)} | {fmt(g('mmlu_ur'), pct=True)} | "
                   f"{fmt(g('mmlu_en'), pct=True)} |")
    out.append("\n### Generation tasks (chat template, greedy)\n")
    out.append("| Model | chrF++ en→ur | chrF++ ur→en | chrF++ XL-Sum ur | GSM8K | Lang. consistency (judge set) |")
    out.append("|---|---|---|---|---|---|")
    for m in models:
        g = load_json(P.RESULTS / "gen" / m / "metrics.json")
        if not g:
            continue
        t, s, k, j = g.get("translation", {}), g.get("summarization", {}), g.get("gsm8k", {}), g.get("judge", {})
        out.append(f"| {NAMES[m]} | {fmt(t.get('chrf++_en->ur'))} | {fmt(t.get('chrf++_ur->en'))} | {fmt(s.get('chrf++'))} | "
                   f"{fmt(k.get('accuracy'), pct=True)} | {fmt(j.get('lang_consistency'), pct=True)} |")
    for jdir in sorted((P.RESULTS / "judge").glob("*")):
        js = load_json(jdir / "summary.json")
        if not js:
            continue
        out.append(f"\n### LLM-as-a-judge ({jdir.name}, 1–10, 64 prompts)\n")
        out.append("| Model | Overall | Helpful | Fluency | Language | QA | Summ. | Transl. | Urdu prompts | English prompts |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for m in models:
            a = js.get(m)
            if not a:
                continue
            out.append(f"| {NAMES[m]} | {fmt(a['overall'], 2)} | {fmt(a['helpfulness'], 2)} | {fmt(a['fluency'], 2)} | "
                       f"{fmt(a['language'], 2)} | {fmt(a.get('overall_task=qa'), 2)} | "
                       f"{fmt(a.get('overall_task=summarization'), 2)} | {fmt(a.get('overall_task=translation'), 2)} | "
                       f"{fmt(a.get('overall_lang=ur'), 2)} | {fmt(a.get('overall_lang=en'), 2)} |")
    # Q1 ablation table
    rows = []
    for d in sorted(P.CKPT.glob("abl_ur*")):
        f = float(d.name.removeprefix("abl_ur"))
        pp, mc = load_json(P.RESULTS / "ppl" / f"{d.name}.json"), load_json(P.RESULTS / "mcq" / f"{d.name}.json")
        if pp:
            rows.append((f, pp, mc))
    if rows:
        base_pp, base_mc = load_json(P.RESULTS / "ppl" / "base.json"), load_json(P.RESULTS / "mcq" / "base.json")
        out.append("\n### Q1 ablation: Urdu share of CPT tokens (20M tokens each)\n")
        out.append("| Urdu share | PPL ur ↓ | PPL en ↓ | Belebele ur | Belebele en | UrduMMLU | MMLU en |")
        out.append("|---|---|---|---|---|---|---|")
        allrows = ([(0.0, base_pp, base_mc)] if base_pp else []) + rows
        for f, pp, mc in allrows:
            g = lambda k: mc.get(k, {}).get("acc")
            out.append(f"| {'0% (base, no CPT)' if f == 0 else f'{int(f * 100)}%'} | {fmt(pp['urdu']['ppl'], 2)} | "
                       f"{fmt(pp['english']['ppl'], 2)} | {fmt(g('belebele_ur'), pct=True)} | {fmt(g('belebele_en'), pct=True)} | "
                       f"{fmt(g('mmlu_ur'), pct=True)} | {fmt(g('mmlu_en'), pct=True)} |")
    out.append(compute_table())
    return "\n".join(out)


def compute_table() -> str:
    """Per-run training time (from each run's log) plus GPU energy (from sp.gpumon samples)."""
    rows = ["\n### Compute (single RTX 5070 Laptop GPU, 8 GB)\n",
            "| Run | Steps | Tokens (M) | Train time (h) | Throughput (tok/s) | Peak VRAM (GiB) |",
            "|---|---|---|---|---|---|"]
    for d in sorted(P.CKPT.iterdir()):
        log = jl(d / "log.jsonl")
        tr = [r for r in log if "loss" in r]
        if not tr:
            continue
        args = load_json(d / "run_args.json")
        last = tr[-1]
        tps = 2048 * args.get("micro_bs", 8) * args.get("accum", 4) if "urdu_frac" in args else None
        tokens = f"{last['step'] * tps / 1e6:.0f}" if tps else "–"
        # pre-resume time of the first ablation arms was not checkpointed: estimate from throughput
        hours = last["step"] * tps / last["tok_per_s"] / 3600 if tps else last["elapsed_h"]
        rows.append(f"| {d.name} | {last['step']} | {tokens} | {hours:.2f} | {last['tok_per_s']:,.0f} | "
                    f"{max(r.get('mem_gib', 0) for r in log):.1f} |")
    comp = load_json(P.RESULTS / "compute" / "summary.json")
    if comp:
        rows += ["\nGPU telemetry, sampled every 15 s (gaps while the laptop was asleep or off are excluded):\n",
                 "| Stage | Wall time (h) | GPU-busy (h) | Avg power (W) | Energy (kWh) |", "|---|---|---|---|---|"]
        for k, v in sorted(comp["stages"].items()):
            rows.append(f"| {k} | {v['wall_h']:.2f} | {v['gpu_busy_h']:.2f} | {v['avg_power_w']:.0f} | {v['energy_kwh']:.2f} |")
        t = comp["total"]
        rows.append(f"| **Total** | {t['wall_h']:.2f} | | | {t['energy_kwh']:.2f} |")
    return "\n".join(rows)


def figures() -> None:
    # Main CPT curves
    log = jl(P.CKPT / "cpt_main" / "log.jsonl")
    if log:
        args = load_json(P.CKPT / "cpt_main" / "run_args.json")
        tps = 2048 * args.get("micro_bs", 8) * args.get("accum", 4)
        tr = [(r["step"] * tps / 1e6, r["loss"]) for r in log if "loss" in r]
        ev = [(r["step"] * tps / 1e6, r["eval_urdu_ppl"], r["eval_english_ppl"]) for r in log if "eval_urdu_ppl" in r]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].plot(*zip(*tr), lw=1); ax[0].set(xlabel="tokens (M)", ylabel="train loss", title="CPT training loss")
        x, u, e = zip(*ev)
        ax[1].plot(x, u, "o-", ms=3, label="Urdu (held-out)"); ax[1].plot(x, e, "s-", ms=3, label="English (held-out)")
        ax[1].set(xlabel="tokens (M)", ylabel="perplexity", title="Validation perplexity"); ax[1].legend()
        fig.tight_layout(); fig.savefig(FIG / "cpt_curves.png", dpi=160); plt.close(fig)
    # LR sweep
    sw = sorted(P.CKPT.glob("sweep_lr*"))
    if sw:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for d in sw:
            ev = [(r["step"] * 65536 / 1e6, r["eval_urdu_loss"], r["eval_english_loss"]) for r in jl(d / "log.jsonl")
                  if "eval_urdu_loss" in r]
            x, u, e = zip(*ev)
            lab = d.name.removeprefix("sweep_lr")
            ax[0].plot(x, u, "o-", ms=3, label=f"lr {lab}"); ax[1].plot(x, e, "o-", ms=3, label=f"lr {lab}")
        ax[0].set(xlabel="tokens (M)", ylabel="Urdu val loss", title="LR sweep: Urdu"); ax[0].legend()
        ax[1].set(xlabel="tokens (M)", ylabel="English val loss", title="LR sweep: English"); ax[1].legend()
        fig.tight_layout(); fig.savefig(FIG / "lr_sweep.png", dpi=160); plt.close(fig)
    # Q1 ablation
    rows = []
    for d in sorted(P.CKPT.glob("abl_ur*")):
        pp, mc = load_json(P.RESULTS / "ppl" / f"{d.name}.json"), load_json(P.RESULTS / "mcq" / f"{d.name}.json")
        if pp and mc:
            rows.append((float(d.name.removeprefix("abl_ur")) * 100, pp["urdu"]["ppl"], pp["english"]["ppl"],
                         mc["belebele_ur"]["acc"] * 100, mc["belebele_en"]["acc"] * 100))
    base_pp, base_mc = load_json(P.RESULTS / "ppl" / "base.json"), load_json(P.RESULTS / "mcq" / "base.json")
    if rows:
        if base_pp and base_mc:
            rows = [(0, base_pp["urdu"]["ppl"], base_pp["english"]["ppl"], base_mc["belebele_ur"]["acc"] * 100,
                     base_mc["belebele_en"]["acc"] * 100)] + rows
        f, u, e, bu, be = zip(*rows)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].plot(f, u, "o-", label="Urdu PPL"); ax[0].plot(f, e, "s-", label="English PPL")
        ax[0].set(xlabel="Urdu share of CPT tokens (%)", ylabel="held-out perplexity", title="Fluency vs mix"); ax[0].legend()
        ax[1].plot(f, bu, "o-", label="Belebele ur"); ax[1].plot(f, be, "s-", label="Belebele en")
        ax[1].set(xlabel="Urdu share of CPT tokens (%)", ylabel="accuracy (%)", title="Comprehension vs mix"); ax[1].legend()
        fig.tight_layout(); fig.savefig(FIG / "ablation_mix.png", dpi=160); plt.close(fig)
    # SFT curves
    arms = [n for n in ("sft_cpt", "sft_base") if (P.CKPT / n / "log.jsonl").exists()]
    if arms:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for n in arms:
            log = jl(P.CKPT / n / "log.jsonl")
            ax[0].plot([r["step"] for r in log if "loss" in r], [r["loss"] for r in log if "loss" in r], lw=1, label=NAMES[n])
            ev = [(r["step"], r["eval_sft_loss"]) for r in log if "eval_sft_loss" in r]
            ax[1].plot(*zip(*ev), "o-", ms=3, label=NAMES[n])
        ax[0].set(xlabel="step", ylabel="train loss (assistant tokens)", title="SFT training loss"); ax[0].legend()
        ax[1].set(xlabel="step", ylabel="val loss", title="SFT validation loss"); ax[1].legend()
        fig.tight_layout(); fig.savefig(FIG / "sft_curves.png", dpi=160); plt.close(fig)


def main() -> None:
    md = tables()
    (P.RESULTS / "summary.md").write_text(md + "\n", encoding="utf-8")
    figures()
    print(md)


if __name__ == "__main__":
    main()
