"""Live demo: bilingual (Urdu / English) chat with the fine-tuned model.

    python -m sp.demo.app --model checkpoints/sft_cpt/final           # local weights
    python -m sp.demo.app --model <hf-user>/qwen2.5-0.5b-urdu-chat    # from the Hub
    python -m sp.demo.app --model ... --compare Qwen/Qwen2.5-0.5B-Instruct
    python -m sp.demo.app --device cpu                                # no GPU, like a laptop or phone

Streams tokens, keeps multi-turn history in Qwen's ChatML template, renders Urdu
right-to-left, and (optionally) shows a second model side by side for comparison.
"""

from __future__ import annotations

import argparse
import os
import queue
import re
from threading import Thread

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

import sp.paths as P

MAX_INPUT_TOKENS = 3072   # prompt budget (history is trimmed from the oldest turn)
MAX_CHARS = 8000          # per message
GEN_TIMEOUT_S = 120       # longest wait for the next token before giving up
ARABIC = re.compile(r"[\u0600-\u06FF]")
EXAMPLES = [
    "پاکستان کے شمالی علاقوں کی سیر کے لیے کون سا موسم بہترین ہے؟",
    "Explain photosynthesis in simple words.",
    "Translate into Urdu: Education is the key to a better future.",
    "درج ذیل جملے کا انگریزی میں ترجمہ کریں: آج موسم بہت خوشگوار ہے۔",
    "علامہ اقبال کے بارے میں تین جملے لکھیں۔",
    "Write a short poem about the monsoon.",
]
CSS = """
.rtl, .rtl * { direction: rtl; text-align: right; font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', serif; line-height: 2.1; }
"""


class Chat:
    def __init__(self, path: str, device: str = "cuda"):
        self.tok = AutoTokenizer.from_pretrained(P.INSTRUCT_MODEL if not os.path.isdir(path) else path)
        if self.tok.chat_template is None:
            self.tok = AutoTokenizer.from_pretrained(P.INSTRUCT_MODEL)
        self.device = device if device == "cpu" or torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(self.device).eval()
        self.stop = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id]
        self.name = path

    def stream(self, history: list[dict], system: str, temperature: float, max_new: int):
        sys_msgs = [{"role": "system", "content": system[:MAX_CHARS]}] if system.strip() else []
        history = [{**m, "content": m["content"][:MAX_CHARS]} for m in history]
        # Drop the oldest turns until the prompt fits, so a long chat cannot exhaust memory.
        while True:
            text = self.tok.apply_chat_template(sys_msgs + history, tokenize=False, add_generation_prompt=True)
            enc = self.tok(text, return_tensors="pt", add_special_tokens=False)
            if enc["input_ids"].shape[1] <= MAX_INPUT_TOKENS or len(history) <= 1:
                break
            history = history[2:] if len(history) > 2 else history[1:]
        enc = {k: v[:, -MAX_INPUT_TOKENS:].to(self.device) for k, v in enc.items()}
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=GEN_TIMEOUT_S)
        kw = dict(**enc, streamer=streamer, max_new_tokens=min(int(max_new), 1024), eos_token_id=self.stop,
                  pad_token_id=self.tok.pad_token_id, repetition_penalty=1.05)
        kw.update(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else kw.update(do_sample=False)

        def run() -> None:
            try:
                self.model.generate(**kw)
            except Exception as e:  # never leave the UI waiting on a dead worker
                print(f"generation failed: {e!r}", flush=True)
            finally:
                streamer.end()

        Thread(target=run, daemon=True).start()
        out = ""
        try:
            for piece in streamer:
                out += piece
                yield out
        except queue.Empty:
            yield out + "\n\n[generation timed out]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(P.CKPT / "sft_cpt" / "final"))
    ap.add_argument("--compare", default=None, help="optional second model shown side by side")
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu = on-device style test")
    a = ap.parse_args()
    models = [Chat(a.model, a.device)] + ([Chat(a.compare, a.device)] if a.compare else [])

    def wrap(text: str) -> str:
        return f'<div class="rtl">{text}</div>' if len(ARABIC.findall(text)) > len(text) * 0.3 else text

    with gr.Blocks(title="Urdu-English Chat (Qwen2.5-0.5B, CPT+SFT)") as demo:
        gr.Markdown("## اردو / English chat — Qwen2.5-0.5B after Urdu continual pre-training + bilingual SFT\n"
                    "Ask in Urdu or English; the model answers in the language you use (or the one you ask for).")
        with gr.Row():
            bots = [gr.Chatbot(label=m.name, height=520) for m in models]
        msg = gr.Textbox(placeholder="اپنا سوال لکھیں… / Type your message…", label="Message", rtl=False, max_length=MAX_CHARS)
        with gr.Accordion("Settings", open=False):
            system = gr.Textbox(value="", label="System prompt (optional)")
            temp = gr.Slider(0.0, 1.2, value=0.3, step=0.05, label="Temperature (0 = greedy)")
            max_new = gr.Slider(64, 1024, value=512, step=32, label="Max new tokens")
        gr.Examples(EXAMPLES, inputs=msg)
        clear = gr.Button("Clear")
        states = [gr.State([]) for _ in models]

        def respond(user, sys_p, t, mx, *hist):
            hists = [h + [{"role": "user", "content": user}] for h in hist]
            gens = [m.stream(h, sys_p, t, int(mx)) for m, h in zip(models, hists)]
            outs = ["" for _ in models]
            done = [False] * len(models)
            while not all(done):
                for i, g in enumerate(gens):
                    if done[i]:
                        continue
                    try:
                        outs[i] = next(g)
                    except StopIteration:
                        done[i] = True
                views = [[{"role": m["role"], "content": wrap(m["content"])} for m in h]
                         + [{"role": "assistant", "content": wrap(o)}] for h, o in zip(hists, outs)]
                yield ("", *views, *[h + [{"role": "assistant", "content": o}] for h, o in zip(hists, outs)])

        msg.submit(respond, [msg, system, temp, max_new, *states], [msg, *bots, *states])
        clear.click(lambda: (*[[] for _ in models], *[[] for _ in models]), None, [*bots, *states])
    demo.queue().launch(server_port=a.port, share=a.share, css=CSS)


if __name__ == "__main__":
    main()
