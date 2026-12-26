"""Upload a trained checkpoint to the Hugging Face Hub with a model card.

Requires a prior ``hf auth login`` by the account owner. Creates the repo
(private by default) and uploads weights, tokenizer, generation config and README.

    python -m sp.publish --ckpt checkpoints/sft_cpt/final --repo <user>/qwen2.5-0.5b-urdu-chat
    python -m sp.publish --ckpt checkpoints/cpt_main/final --repo <user>/qwen2.5-0.5b-urdu-cpt --public
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

import sp.paths as P

CARD = """---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B
language: [ur, en]
pipeline_tag: text-generation
tags: [urdu, bilingual, continual-pretraining, sft, qwen2.5]
---

# {title}

{note}Qwen2.5-0.5B adapted to Urdu and English in two stages:

1. **Continual pre-training** (full-parameter, {cpt_tokens}) on cleaned, deduplicated Urdu
   (news crawl, Makhzan, Wikisource, Wikipedia, quality-ranked FineWeb-2) mixed with an English
   replay buffer (FineWeb-Edu) to limit forgetting.
2. **Supervised fine-tuning** with the ChatML template on a bilingual instruction mix
   (Urdu-Instruct, Aya, translated Alpaca, XL-Sum Urdu, FineTranslations, SmolTalk).

Use exactly like Qwen2.5-0.5B-Instruct (same ChatML template). It replies in the language of the request.
{ondevice}
## Evaluation

{metrics}

## Intended use and limitations

A 0.5B model: fluent but prone to factual errors (hallucination), weak at multi-step reasoning,
and limited world knowledge, especially about recent events. Not for high-stakes use.

**Training-data licences.** The weights inherit Qwen2.5's Apache 2.0 licence, but some instruction data
(translated Alpaca, CC BY-NC 4.0; XL-Sum, CC BY-NC-SA 4.0) is non-commercial, so use these weights for research
and education. No training text is redistributed here.

Built for CS 417 (Large Language Models), NUST SEECS.

- Code, data pipeline, evaluation and report: [github.com/CaptainAlpha04/LLM-Project](https://github.com/CaptainAlpha04/LLM-Project) (`sp/`)
- Chat model: [CaptainAlpha04/qwen2.5-0.5b-urdu-chat](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-chat)
- CPT-only base model: [CaptainAlpha04/qwen2.5-0.5b-urdu-cpt](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-cpt)
- Reports (PDF): [technical report](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-chat/blob/main/reports/CS417_SP_Group2_Technical_Report.pdf) · [research report](https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-chat/blob/main/reports/CS417_SP_Group2_Research_Report.pdf)
"""


ONDEVICE = """
## On-device (GGUF)

`{gguf}` is an 8-bit (Q8_0) GGUF build, {size}, for llama.cpp and the phone apps built on it. The chat template
is embedded. Q8_0 is recommended over 4-bit: at 0.5B parameters, 4-bit quantization noticeably degrades Urdu.

- **Android:** in PocketPal AI (or ChatterUI), add a model from Hugging Face, search for this repo, and pick the
  GGUF file. About 0.8 GB of RAM is used, so any phone with 4 GB or more works.
- **Desktop / Termux:** `llama-cli -m {gguf} -cnv`

Measured with `llama-bench` on a laptop CPU (no GPU), 128-token prompt and 128 generated tokens:

| CPU threads | Prompt (tok/s) | Generation (tok/s) |
|---|---|---|
{bench}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--title", default="Qwen2.5-0.5B Urdu-English (CPT + SFT)")
    ap.add_argument("--cpt-tokens", default="150M tokens")
    ap.add_argument("--note", default="", help="extra paragraph under the title")
    ap.add_argument("--gguf", type=Path, help="also upload this GGUF file and describe it in the card")
    ap.add_argument("--bench", default="", help="table rows for the GGUF speed table, e.g. '| 4 | 499 | 84 |' separated by ';'")
    ap.add_argument("--card-only", action="store_true", help="re-upload only README.md (model card)")
    a = ap.parse_args()
    summary = P.RESULTS / "summary.md"
    metrics = summary.read_text(encoding="utf-8") if summary.exists() else "See the project report."
    ondevice = ""
    if a.gguf:
        ondevice = ONDEVICE.format(gguf=a.gguf.name, size=f"{a.gguf.stat().st_size / 1e6:.0f} MB",
                                   bench="\n".join(r.strip() for r in a.bench.split(";") if r.strip()))
    (a.ckpt / "README.md").write_text(CARD.format(title=a.title, note=(a.note + "\n\n") if a.note else "", cpt_tokens=a.cpt_tokens,
                                                  metrics=metrics, ondevice=ondevice), encoding="utf-8")
    api = HfApi()
    api.create_repo(a.repo, private=not a.public, exist_ok=True)
    # create_repo(exist_ok=True) leaves an existing repo's visibility alone, so check the real setting.
    private = api.repo_info(a.repo).private
    if not a.public and not private:
        raise SystemExit(f"{a.repo} is public but --public was not given; refusing to upload. "
                         "Make it private on the Hub (or pass --public) and retry.")
    if a.gguf:
        api.upload_file(path_or_fileobj=str(a.gguf), path_in_repo=a.gguf.name, repo_id=a.repo,
                        commit_message=f"Add {a.gguf.name}")
    if a.card_only:
        api.upload_file(path_or_fileobj=str(a.ckpt / "README.md"), path_in_repo="README.md", repo_id=a.repo,
                        commit_message="Update model card")
    else:
        api.upload_folder(folder_path=str(a.ckpt), repo_id=a.repo, commit_message="Upload model")
    print(json.dumps({"repo": f"https://huggingface.co/{a.repo}", "private": api.repo_info(a.repo).private}))


if __name__ == "__main__":
    main()
