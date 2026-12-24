"""Build the semester-project LMS upload: ``submission/CS417_SP_Group2_LMS.zip``.

Contents:
  * ``CS417_SP_Group2_Technical_Report.pdf``: the 4-6 page report (main deliverable)
  * ``CS417_SP_Group2_Research_Report.pdf``: the full research report
  * ``SUBMISSION.md``: links (GitHub, Hugging Face), how to run the demo, what is where
  * ``code/``: every git-tracked file at HEAD (``git archive``), i.e. the repository snapshot

Model weights (about 1 GB each) are not included: they are on the Hugging Face Hub.

    python scripts/package_sp_submission.py
"""

from __future__ import annotations

import io
import subprocess
import zipfile
from pathlib import Path

OUT = Path("submission/CS417_SP_Group2_LMS.zip")
REPORTS = [Path("docs/reports/CS417_SP_Group2_Technical_Report.pdf"),
           Path("docs/reports/CS417_SP_Group2_Research_Report.pdf")]
GH = "https://github.com/CaptainAlpha04/LLM-Project"
HF_CHAT = "https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-chat"
HF_CPT = "https://huggingface.co/CaptainAlpha04/qwen2.5-0.5b-urdu-cpt"

README = f"""# CS 417 Semester Project, Group 2

Bilingual (Urdu–English) compact language model: Qwen2.5-0.5B adapted with continual pre-training
(150M tokens, 25% English replay) and bilingual instruction tuning.

Muhammad Ali Imran (455280), Muhammad Waleed (455706). Submitted to Dr. Naima Iltaf.

| Deliverable | Where |
|---|---|
| Technical report (4–6 pages) | `CS417_SP_Group2_Technical_Report.pdf` |
| Full research report | `CS417_SP_Group2_Research_Report.pdf` |
| Code repository | {GH} (snapshot in `code/`) |
| Model weights (chat assistant) | {HF_CHAT} |
| Model weights (CPT checkpoint) | {HF_CPT} |
| Live demo | `code/sp/demo/app.py` (Gradio), see below |

## Run the demo

```bash
cd code
python -m venv .venv && .venv/Scripts/activate          # Linux/macOS: source .venv/bin/activate
pip install torch transformers gradio huggingface_hub   # demo only; full pipeline: pip install -r requirements-sp.txt
python -m sp.demo.app --model CaptainAlpha04/qwen2.5-0.5b-urdu-chat               # GPU
python -m sp.demo.app --model CaptainAlpha04/qwen2.5-0.5b-urdu-chat --device cpu  # CPU only
```

Then open http://localhost:7860. Add `--compare Qwen/Qwen2.5-0.5B-Instruct` to see the official model side by side.

## Where things are in `code/`

* `sp/data/`: CPT corpus and SFT dataset builders
* `sp/train_cpt.py`, `sp/train_sft.py`, `sp/loop.py`: training (stage 2 and 3)
* `sp/eval/`: perplexity, multiple-choice benchmarks, generation metrics, LLM judge
* `results/summary.md`: every result table; `results/figures/paper/`: figures
* `scripts/sp_queue.sh`: the whole pipeline end to end (resumable)
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    snapshot = subprocess.run(["git", "archive", "--format=zip", "HEAD"], check=True, capture_output=True).stdout
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for r in REPORTS:
            z.write(r, r.name)
        z.writestr("SUBMISSION.md", README)
        with zipfile.ZipFile(io.BytesIO(snapshot)) as src:
            for info in src.infolist():
                if not info.is_dir():
                    z.writestr("code/" + info.filename, src.read(info))
    with zipfile.ZipFile(OUT) as z:
        n = len(z.namelist())
    print(f"wrote {OUT} ({OUT.stat().st_size / 2**20:.1f} MB, {n} files)")


if __name__ == "__main__":
    main()
