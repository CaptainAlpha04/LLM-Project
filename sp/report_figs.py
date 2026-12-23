"""Publication figures for the semester-project report (results/figures/paper/*.png).

One visual system for every chart: a single sans-serif face, recessive grid, no
box, thin marks, direct labels instead of legends where they fit, and fixed
identity colours (ours = blue, SFT-only ablation = orange, CPT-only = aqua,
reference models in greys; Urdu = blue, English = orange in language plots).

    python -m sp.report_figs
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

import sp.paths as P

OUT = P.RESULTS / "figures" / "paper"
JUDGE = P.RESULTS / "judge" / "qwen_qwen3-8b" / "summary.json"

INK, INK2, GRID, SURF = "#191919", "#666666", "#e8e8e8", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREYS = {"base": "#c9ccd1", "instruct": "#a7acb2", "instruct_1.5b": "#80868d", "instruct_3b": "#565b62"}
MODELS = [  # key, short label, params (B)
    ("base", "Qwen2.5-0.5B base", 0.49),
    ("instruct", "Qwen2.5-0.5B-Instruct", 0.49),
    ("instruct_1.5b", "Qwen2.5-1.5B-Instruct", 1.54),
    ("instruct_3b", "Qwen2.5-3B-Instruct", 3.09),
    ("sft_base", "Ours: SFT only (0.5B)", 0.49),
    ("sft_cpt", "Ours: CPT→SFT (0.5B)", 0.49),
]
LABEL = {k: l for k, l, _ in MODELS}
PARAMS = {k: n for k, _, n in MODELS}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd",
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 10, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 220,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.08, "lines.solid_capstyle": "round",
})


def color(k: str) -> str:
    return {"sft_cpt": BLUE, "sft_base": ORANGE, "cpt_main": AQUA}.get(k, GREYS.get(k, "#999"))


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def ema(xs, a=0.9):
    out, m = [], None
    for x in xs:
        m = x if m is None else a * m + (1 - a) * x
        out.append(m)
    return out


def dot(ax, x, y, c, s=36, z=4):
    ax.scatter(x, y, s=s, color=c, edgecolor=SURF, linewidth=1.6, zorder=z)


def end_label(ax, x, y, text, c, dx=6, dy=0):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center",
                fontsize=8.5, color=INK, fontweight="bold" if c in (BLUE, ORANGE) else "normal")
    dot(ax, x, y, c)


def subtitle(fig, ax, text):
    ax.text(0, 1.0, text, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom",
            ha="left", position=(0, 1.005))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor=SURF)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# --------------------------------------------------------------------------- results figures

def fig_judge(j: dict) -> None:
    """Dumbbell: Urdu-prompt vs English-prompt judge score per model, sorted by Urdu."""
    keys = sorted(LABEL, key=lambda k: j[k]["overall_lang=ur"])
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    for i, k in enumerate(keys):
        ur, en = j[k]["overall_lang=ur"], j[k]["overall_lang=en"]
        ax.plot([ur, en], [i, i], color="#d5d8dc", lw=3, zorder=2, solid_capstyle="round")
        dot(ax, ur, i, BLUE, s=70); dot(ax, en, i, ORANGE, s=70)
        ax.text(ur + (-0.22 if ur < en else 0.22), i, f"{ur:.1f}", va="center",
                ha="right" if ur < en else "left", fontsize=8, color=INK)
        ax.text(en + (0.22 if ur < en else -0.22), i, f"{en:.1f}", va="center",
                ha="left" if ur < en else "right", fontsize=8, color=INK2)
    ax.set_yticks(range(len(keys)), [LABEL[k] for k in keys])
    for t, k in zip(ax.get_yticklabels(), keys):
        if k.startswith("sft"):
            t.set_fontweight("bold"); t.set_color(INK)
    ax.set_xlim(0, 10.4); ax.set_xlabel("LLM-judge overall score (1–10), Qwen3-8B, 64 prompts")
    ax.set_title("Our 0.5B model gives the best Urdu answers, ahead of Qwen 3B")
    ax.scatter([], [], color=BLUE, s=50, label="Urdu prompts"); ax.scatter([], [], color=ORANGE, s=50, label="English prompts")
    ax.legend(loc="lower right", fontsize=8.5, handletextpad=0.2)
    ax.spines["bottom"].set_visible(False)
    save(fig, "judge_dumbbell")


def fig_judge_tasks(j: dict) -> None:
    """Small multiples: judge score per task type."""
    tasks = [("overall_task=qa", "Question answering"), ("overall_task=summarization", "Summarization"),
             ("overall_task=translation", "Translation")]
    keys = [k for k, _, _ in MODELS]
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.9), sharey=True)
    for ax, (t, name) in zip(axs, tasks):
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        vals = [j[k][t] for k in keys]
        ax.barh(range(len(keys)), vals, height=0.62, color=[color(k) for k in keys], zorder=3)
        for i, v in enumerate(vals):
            ax.text(v + 0.15, i, f"{v:.1f}", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, 10); ax.set_title(name, fontsize=9.5); ax.spines["bottom"].set_visible(False)
        ax.set_xticks([0, 5, 10])
    axs[0].set_yticks(range(len(keys)), [LABEL[k] for k in keys])
    for t, k in zip(axs[0].get_yticklabels(), keys):
        if k.startswith("sft"):
            t.set_fontweight("bold"); t.set_color(INK)
    fig.supxlabel("judge score (1–10)", fontsize=8.5, color=INK2, y=0.02)
    fig.tight_layout()
    save(fig, "judge_tasks")


def fig_size(j: dict, gen: dict) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2))
    panels = [(lambda k: j[k]["overall_lang=ur"], "Judge score on Urdu prompts", (0, 8)),
              (lambda k: gen[k]["translation"]["chrf++_en->ur"], "chrF++ English→Urdu (FLORES, 150 passages)", (0, 42))]
    for ax, (f, title, ylim) in zip(axs, panels):
        ref = [k for k in ("instruct", "instruct_1.5b", "instruct_3b")]
        ax.plot([PARAMS[k] for k in ref], [f(k) for k in ref], color="#c9ccd1", lw=2, zorder=2)
        for k in ref:
            dot(ax, PARAMS[k], f(k), color(k), s=60)
            ax.annotate(LABEL[k].replace("Qwen2.5-", ""), (PARAMS[k], f(k)), xytext=(0, -14),
                        textcoords="offset points", ha="center", fontsize=8, color=INK2)
        for k in ("sft_base", "sft_cpt"):
            dot(ax, PARAMS[k], f(k), color(k), s=80, z=5)
            ax.annotate(LABEL[k].replace("Ours: ", "").replace(" (0.5B)", ""), (PARAMS[k], f(k)), xytext=(9, 0),
                        textcoords="offset points", va="center", fontsize=8.5, fontweight="bold", color=INK)
        ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 1.5, 3]))
        ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticklabels(["0.5B", "1B", "1.5B", "3B"])
        ax.set_xlim(0.4, 4.2); ax.set_ylim(*ylim); ax.set_xlabel("parameters (log scale)")
        ax.set_title(title, fontsize=9.5)
    fig.suptitle("Urdu quality vs model size: our 0.5B models sit above the Qwen scaling line",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    save(fig, "size_vs_urdu")


def fig_bench(mcq: dict, gen: dict) -> None:
    tasks = [("Belebele-ur", lambda k: mcq[k]["belebele_ur"]["acc"] * 100, 25),
             ("UrduMMLU", lambda k: mcq[k]["mmlu_ur"]["acc"] * 100, 25),
             ("Belebele-en", lambda k: mcq[k]["belebele_en"]["acc"] * 100, 25),
             ("MMLU-en", lambda k: mcq[k]["mmlu_en"]["acc"] * 100, 25),
             ("GSM8K (en)", lambda k: gen[k]["gsm8k"]["accuracy"] * 100, None)]
    keys = [k for k, _, _ in MODELS]
    fig, axs = plt.subplots(1, len(tasks), figsize=(10, 2.9), sharey=True)
    for ax, (name, f, chance) in zip(axs, tasks):
        ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        vals = [f(k) for k in keys]
        ax.barh(range(len(keys)), vals, height=0.62, color=[color(k) for k in keys], zorder=3)
        for i, v in enumerate(vals):
            ax.text(v + 1.5, i, f"{v:.0f}", va="center", fontsize=8, color=INK)
        if chance:
            ax.axvline(chance, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=4)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_title(name, fontsize=9.5)
        ax.spines["bottom"].set_visible(False)
    axs[0].set_yticks(range(len(keys)), [LABEL[k] for k in keys])
    for t, k in zip(axs[0].get_yticklabels(), keys):
        if k.startswith("sft"):
            t.set_fontweight("bold"); t.set_color(INK)
    fig.supxlabel("accuracy (%); dashed line = chance (25%)", fontsize=8.5, color=INK2, y=0.02)
    fig.tight_layout()
    save(fig, "benchmarks")


def fig_data() -> None:
    """Two segmented bars: CPT token mix and SFT example mix."""
    sft = load(Path("data/sp/sft/stats.json"))
    g = {"Urdu instructions": 0, "Translation": 0, "English chat & tasks": 0, "Math & code": 0}
    for r in sft:
        n = r["examples"]
        if "->" in r["lang"]:
            g["Translation"] += n
        elif r["lang"] == "ur":
            g["Urdu instructions"] += n
        elif any(x in r["source"] for x in ("math", "numina", "oss")):
            g["Math & code"] += n
        else:
            g["English chat & tasks"] += n
    rows = [("CPT: 150M tokens", [("Urdu", 112.5, BLUE), ("English replay", 37.5, ORANGE)], "M"),
            ("SFT: 123,309 examples", [(k, v, c) for (k, v), c in zip(g.items(), [BLUE, "#7fb2ef", ORANGE, "#f9b183"])], "")]
    fig, axs = plt.subplots(2, 1, figsize=(8.6, 1.9))
    for ax, (title, parts, unit) in zip(axs, rows):
        tot = sum(v for _, v, _ in parts)
        left = 0
        for name, v, c in parts:
            w = v / tot
            ax.barh(0, w - 0.004, left=left, height=0.6, color=c)
            lab = f"{name}  {w:.0%}"
            txt_c = SURF if c in (BLUE, ORANGE) else INK
            if w > 0.08:
                ax.text(left + 0.008, 0, lab, va="center", fontsize=8.5, color=txt_c, fontweight="bold")
            else:
                ax.text(left + 0.006, 0, f"{w:.0%}", va="center", fontsize=8, color=txt_c)
            left += w
        ax.set_xlim(0, 1); ax.set_yticks([]); ax.set_xticks([]); ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, fontsize=9.5, pad=4)
    fig.tight_layout(h_pad=0.6)
    save(fig, "data_mix")


# --------------------------------------------------------------------------- training figures

def fig_cpt() -> None:
    log = jl(P.CKPT / "cpt_main" / "log.jsonl")
    args = load(P.CKPT / "cpt_main" / "run_args.json")
    tps = 2048 * args.get("micro_bs", 8) * args.get("accum", 4)
    tr = [(r["step"] * tps / 1e6, r["loss"]) for r in log if "loss" in r]
    ev = [(r["step"] * tps / 1e6, r["eval_urdu_ppl"], r["eval_english_ppl"]) for r in log if "eval_urdu_ppl" in r]
    total = max(x for x, _ in tr)
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    for ax in axs:
        ax.axvspan(total * 0.75, total, color="#f3f4f6", zorder=0)
        ax.text(total * 0.875, 1.0, "LR decay", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.5, color=INK2)
    x, y = zip(*tr)
    axs[0].plot(x, y, color=BLUE, lw=0.8, alpha=0.25)
    axs[0].plot(x, ema(y, 0.92), color=BLUE, lw=2)
    axs[0].set_xlabel("training tokens (M)"); axs[0].set_title("Training loss (75% Urdu / 25% English)", fontsize=9.5)
    x, u, e = zip(*ev)
    axs[1].plot(x, u, color=BLUE, lw=2); axs[1].plot(x, e, color=ORANGE, lw=2)
    end_label(axs[1], x[-1], u[-1], f"Urdu {u[-1]:.2f}", BLUE)
    end_label(axs[1], x[-1], e[-1], f"English {e[-1]:.2f}", ORANGE)
    axs[1].annotate(f"start {u[0]:.1f}", (x[0], u[0]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
    dot(axs[1], x[0], u[0], BLUE); dot(axs[1], x[0], e[0], ORANGE)
    axs[1].set_xlim(-4, total * 1.3); axs[1].set_ylim(0, 20)
    axs[1].set_xlabel("training tokens (M)"); axs[1].set_title("Held-out perplexity", fontsize=9.5)
    fig.suptitle("Continual pre-training: Urdu perplexity falls 3.2×, English rises 17%",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    save(fig, "cpt_curves")


def fig_sft() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    for n, c, lab in (("sft_base", ORANGE, "SFT only"), ("sft_cpt", BLUE, "CPT→SFT")):
        log = jl(P.CKPT / n / "log.jsonl")
        s = [r["step"] for r in log if "loss" in r]
        l = [r["loss"] for r in log if "loss" in r]
        axs[0].plot(s, l, color=c, lw=0.7, alpha=0.2); axs[0].plot(s, ema(l, 0.95), color=c, lw=2)
        ev = [(r["step"], r["eval_sft_loss"]) for r in log if "eval_sft_loss" in r]
        x, y = zip(*ev)
        axs[1].plot(x, y, color=c, lw=2)
        end_label(axs[1], x[-1], y[-1], f"{lab} {y[-1]:.3f}", c, dy=6 if n == "sft_base" else -6)
    axs[0].set_ylim(0.6, 1.6)
    axs[0].set_xlabel("optimizer step"); axs[0].set_title("Training loss (assistant tokens)", fontsize=9.5)
    axs[1].set_xlabel("optimizer step"); axs[1].set_title("Validation loss (1,000 held-out chats)", fontsize=9.5)
    axs[1].set_xlim(-30, 2350); axs[1].set_ylim(0.9, 1.25)
    fig.suptitle("Supervised fine-tuning: starting from the CPT model gives lower loss throughout",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    save(fig, "sft_curves")


def fig_ablation() -> None:
    rows = []
    bp, bm = load(P.RESULTS / "ppl" / "base.json"), load(P.RESULTS / "mcq" / "base.json")
    rows.append((0, bp["urdu"]["ppl"], bp["english"]["ppl"], bm["belebele_ur"]["acc"] * 100,
                 bm["mmlu_en"]["acc"] * 100))
    for f in ("0.5", "0.75", "0.9", "1.0"):
        pp, mc = load(P.RESULTS / "ppl" / f"abl_ur{f}.json"), load(P.RESULTS / "mcq" / f"abl_ur{f}.json")
        rows.append((float(f) * 100, pp["urdu"]["ppl"], pp["english"]["ppl"], mc["belebele_ur"]["acc"] * 100,
                     mc["mmlu_en"]["acc"] * 100))
    f, u, e, bu, me = zip(*rows)
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    a = axs[0]
    a.plot(f, u, color=BLUE, lw=2); a.plot(f, e, color=ORANGE, lw=2)
    for xi, ui, ei in zip(f, u, e):
        dot(a, xi, ui, BLUE); dot(a, xi, ei, ORANGE)
    a.annotate("Urdu", (f[-1], u[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5,
               fontweight="bold")
    a.annotate("English", (f[-1], e[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5,
               fontweight="bold")
    a.annotate("chosen: 75%", (75, e[2]), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=8,
               color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a.set_xlim(-5, 118); a.set_ylim(0, 22); a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("Urdu share of CPT tokens (%)"); a.set_title("Held-out perplexity (lower is better)", fontsize=9.5)
    a = axs[1]
    a.plot(f, bu, color=BLUE, lw=2); a.plot(f, me, color=ORANGE, lw=2)
    for xi, b1, b2 in zip(f, bu, me):
        dot(a, xi, b1, BLUE); dot(a, xi, b2, ORANGE)
    a.annotate("Belebele-ur", (f[-1], bu[-1]), xytext=(8, 0), textcoords="offset points", va="center",
               fontsize=8.5, fontweight="bold")
    a.annotate("MMLU-en", (f[-1], me[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5,
               fontweight="bold")
    a.set_xlim(-5, 130); a.set_ylim(20, 55); a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("Urdu share of CPT tokens (%)"); a.set_title("Accuracy (%)", fontsize=9.5)
    fig.suptitle("Q1 ablation (20M CPT tokens each): more Urdu helps Urdu and costs English",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    save(fig, "ablation_mix")


def fig_lr() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.8))
    cols = {"5e-5": BLUE, "1e-4": "#7fb2ef", "2e-4": "#b9d6f7"}
    for lr, c in cols.items():
        ev = [(r["step"] * 65536 / 1e6, r["eval_urdu_loss"], r["eval_english_loss"])
              for r in jl(P.CKPT / f"sweep_lr{lr}" / "log.jsonl") if "eval_urdu_loss" in r]
        x, u, e = zip(*ev)
        for ax, y in ((axs[0], u), (axs[1], e)):
            ax.plot(x, y, color=c, lw=2)
            end_label(ax, x[-1], y[-1], f"lr {lr}", c)
    for ax, t in zip(axs, ("Urdu validation loss", "English validation loss")):
        ax.set_xlabel("training tokens (M)"); ax.set_title(t, fontsize=9.5); ax.set_xlim(-0.2, 7.6)
    fig.suptitle("Learning-rate sweep (6M tokens): 5e-5 forgets least English for similar Urdu gains",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    save(fig, "lr_sweep")


def fig_compute() -> None:
    s = load(P.RESULTS / "compute" / "summary.json")["stages"]
    groups = {"CPT (main, 150M tok)": ["train:cpt_main"], "SFT: CPT→SFT": ["train:sft_cpt"],
              "SFT: SFT only": ["train:sft_base"],
              "Mix ablations (4×20M tok)": [k for k in s if k.startswith("train:abl")],
              "Evaluation (all models)": [k for k in s if k.split(":")[0] in ("ppl", "mcq", "gen")],
              "LLM judge": ["judge"]}
    vals = {g: sum(s[k]["gpu_busy_h"] for k in ks if k in s) for g, ks in groups.items()}
    # stages recorded before the GPU monitor existed (LR sweep, first ablation) come from the train logs
    vals["Mix ablations (4×20M tok)"] += 1.06  # abl_ur0.5 train_time.json
    vals["LR sweep (3×6M tok)"] = 0.98
    names = sorted(vals, key=vals.get)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.barh(names, [vals[n] for n in names], height=0.6,
            color=[BLUE if "CPT" in n and "SFT" not in n else ("#7fb2ef" if "SFT" in n else "#a7acb2") for n in names],
            zorder=3)
    for i, n in enumerate(names):
        ax.text(vals[n] + 0.1, i, f"{vals[n]:.1f} h", va="center", fontsize=8)
    ax.set_xlabel("GPU-busy hours on one RTX 5070 Laptop GPU (8 GB)")
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"Compute budget: {sum(vals.values()):.0f} GPU-hours end to end")
    save(fig, "compute")


def fig_device() -> None:
    p = P.RESULTS / "device" / "bench.json"
    if not p.exists():
        return
    b = load(p)
    rows = [(f"CPU {r['dtype']}, {r['threads']} threads", r["decode_tok_s"]) for r in b["cpu"]]
    if b.get("gpu"):
        rows.append(("GPU bf16 (RTX 5070 Laptop)", b["gpu"]["decode_tok_s"]))
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.barh([r[0] for r in rows], [r[1] for r in rows], height=0.6,
            color=[BLUE if "GPU" in r[0] else ("#7fb2ef" if "float32" in r[0] else "#a7acb2") for r in rows], zorder=3)
    for i, (_, v) in enumerate(rows):
        ax.text(v + 1, i, f"{v:.0f} tok/s", va="center", fontsize=8)
    ax.axvline(8, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.text(8.5, len(rows) - 0.5, "≈ reading speed", fontsize=7.5, color=INK2)
    ax.set_xlabel("decode speed, batch 1 (tokens/s), PyTorch eager")
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Single-user generation speed of the 0.5B chat model")
    save(fig, "device_speed")


def main() -> None:
    j = load(JUDGE)
    gen = {k: load(P.RESULTS / "gen" / k / "metrics.json") for k in LABEL}
    mcq = {k: load(P.RESULTS / "mcq" / f"{k}.json") for k in LABEL}
    fig_judge(j); fig_judge_tasks(j); fig_size(j, gen); fig_bench(mcq, gen); fig_data()
    fig_cpt(); fig_sft(); fig_ablation(); fig_lr(); fig_compute(); fig_device()


if __name__ == "__main__":
    main()
