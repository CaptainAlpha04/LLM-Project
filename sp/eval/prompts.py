"""Build the fixed evaluation prompt sets (written once to data/sp/eval/).

``judge_prompts.jsonl``: 64 bilingual prompts for LLM-as-a-judge
    16 QA-ur + 16 QA-en (hand-written: facts, explanation, reasoning, advice),
    8 summarisation-ur (XL-Sum test) + 8 summarisation-en (FineWeb-Edu held-out file),
    8 translation en->ur + 8 ur->en (FLORES passages via Belebele).
``translation.jsonl``: 150 FLORES passages per direction for chrF++ (disjoint from the judge set).
``summarization.jsonl``: 150 XL-Sum Urdu test articles for chrF++ (disjoint from the judge set).

None of these sources is used in SFT (XL-Sum *train* is; *test* is not; FLORES/Belebele
and the FineWeb-Edu val file never are).
"""

from __future__ import annotations

import json
import random
import sys

import sp.paths as P
from sp.data.build_sft import ur

QA_UR = [
    "پاکستان کا قومی ترانہ کس نے لکھا تھا اور اسے پہلی بار کب نشر کیا گیا؟",
    "فوٹو سنتھیسس کیا ہے؟ آسان الفاظ میں سمجھائیں۔",
    "علامہ اقبال کی شاعری کے تین اہم موضوعات بیان کریں۔",
    "اگر ایک ٹرین 60 کلومیٹر فی گھنٹہ کی رفتار سے چلے تو 150 کلومیٹر کا فاصلہ کتنے وقت میں طے کرے گی؟ حل کے مراحل بھی بتائیں۔",
    "امتحان کی تیاری کے لیے پانچ مفید مشورے دیں۔",
    "زمین پر موسم کیوں بدلتے ہیں؟",
    "دریائے سندھ کہاں سے نکلتا ہے اور کن علاقوں سے گزرتا ہے؟",
    "صحت مند ناشتے میں کیا کیا شامل ہونا چاہیے؟ ایک مثال دیں۔",
    "مصنوعی ذہانت کے دو فائدے اور دو نقصانات لکھیں۔",
    "ایک دوست کو سالگرہ کی مبارکباد کا مختصر پیغام لکھیں۔",
    "پانی کو صاف کرنے کے تین گھریلو طریقے بتائیں۔",
    "قائداعظم محمد علی جناح کی زندگی پر ایک مختصر پیراگراف لکھیں۔",
    "اگر احمد کے پاس 12 سیب ہوں اور وہ ان میں سے ایک تہائی اپنی بہن کو دے دے تو اس کے پاس کتنے سیب بچیں گے؟",
    "غزل اور نظم میں کیا فرق ہے؟",
    "بارش کے پانی کو محفوظ کرنا کیوں ضروری ہے؟",
    "کمپیوٹر وائرس سے بچنے کے لیے کیا احتیاطی تدابیر اختیار کرنی چاہئیں؟",
]
QA_EN = [
    "What causes the phases of the Moon? Explain briefly.",
    "Give three practical tips for improving sleep quality.",
    "Who wrote 'Pride and Prejudice', and what is the novel mainly about?",
    "A shop sells pens at 3 for $2. How much do 12 pens cost? Show your reasoning.",
    "Explain the difference between weather and climate.",
    "Write a short, polite email asking a professor for a meeting next week.",
    "What is the capital of Pakistan, and when did it become the capital?",
    "Explain what a neural network is to a high-school student.",
    "List four renewable energy sources and one advantage of each.",
    "Why is the sky blue?",
    "What are the main differences between a virus and a bacterium?",
    "Suggest a simple weekly exercise plan for a beginner.",
    "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly? Explain.",
    "Summarize the causes of World War I in a few sentences.",
    "What is the Pythagorean theorem? Give an example.",
    "How can a student manage their time better during exams?",
]
SUM_UR = "درج ذیل خبر کا مختصر خلاصہ لکھیں:\n\n{x}"
SUM_EN = "Summarize the following text in two or three sentences:\n\n{x}"
TR_EN2UR = "Translate the following text into Urdu:\n\n{x}"
TR_UR2EN = "Translate the following Urdu text into English:\n\n{x}"


def flores_pairs() -> list[tuple[str, str]]:
    def load(lang):
        d = {}
        for l in open(P.RAW / f"facebook__belebele/data/{lang}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            d.setdefault(r["link"], r["flores_passage"])
        return d
    en, urd = load("eng_Latn"), load("urd_Arab")
    return [(en[k], urd[k]) for k in sorted(en) if k in urd]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(P.SEED)
    pairs = flores_pairs()
    rng.shuffle(pairs)
    xls = [json.loads(l) for l in open(P.EVAL / "xlsum_ur_test.jsonl", encoding="utf-8")]
    en_docs = [json.loads(l)["text"] for l in open(P.EVAL / "ppl_english.jsonl", encoding="utf-8")]
    en_docs = [d for d in en_docs[-200:] if 800 <= len(d) <= 2500]  # tail: not in the PPL chunks used live

    judge = []
    judge += [{"id": f"qa_ur_{i}", "task": "qa", "lang": "ur", "prompt": q, "reference": None} for i, q in enumerate(QA_UR)]
    judge += [{"id": f"qa_en_{i}", "task": "qa", "lang": "en", "prompt": q, "reference": None} for i, q in enumerate(QA_EN)]
    judge += [{"id": f"sum_ur_{i}", "task": "summarization", "lang": "ur", "prompt": SUM_UR.format(x=r["text"]),
               "reference": r["summary"]} for i, r in enumerate(xls[:8])]
    judge += [{"id": f"sum_en_{i}", "task": "summarization", "lang": "en", "prompt": SUM_EN.format(x=d),
               "reference": None} for i, d in enumerate(en_docs[:8])]
    judge += [{"id": f"tr_en2ur_{i}", "task": "translation", "lang": "ur", "prompt": TR_EN2UR.format(x=e),
               "reference": u} for i, (e, u) in enumerate(pairs[:8])]
    judge += [{"id": f"tr_ur2en_{i}", "task": "translation", "lang": "en", "prompt": TR_UR2EN.format(x=u),
               "reference": e} for i, (e, u) in enumerate(pairs[8:16])]
    with open(P.EVAL / "judge_prompts.jsonl", "w", encoding="utf-8") as fh:
        for r in judge:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(P.EVAL / "translation.jsonl", "w", encoding="utf-8") as fh:
        for i, (e, u) in enumerate(pairs[16:166]):
            fh.write(json.dumps({"id": f"en2ur_{i}", "direction": "en->ur", "prompt": TR_EN2UR.format(x=e),
                                 "reference": u, "lang": "ur"}, ensure_ascii=False) + "\n")
            fh.write(json.dumps({"id": f"ur2en_{i}", "direction": "ur->en", "prompt": TR_UR2EN.format(x=u),
                                 "reference": e, "lang": "en"}, ensure_ascii=False) + "\n")
    with open(P.EVAL / "summarization.jsonl", "w", encoding="utf-8") as fh:
        for i, r in enumerate(xls[8:158]):
            fh.write(json.dumps({"id": f"xlsum_{i}", "prompt": SUM_UR.format(x=r["text"]), "reference": r["summary"],
                                 "lang": "ur"}, ensure_ascii=False) + "\n")
    # General-ability check (forgetting): 250 GSM8K test problems, exact match on the final number.
    import pyarrow.parquet as pq
    gsm = pq.read_table(P.RAW / "openai__gsm8k/main/test-00000-of-00001.parquet").to_pylist()
    random.Random(P.SEED).shuffle(gsm)
    with open(P.EVAL / "gsm8k.jsonl", "w", encoding="utf-8") as fh:
        for i, r in enumerate(gsm[:250]):
            ans = r["answer"].split("####")[-1].strip().replace(",", "")
            fh.write(json.dumps({"id": f"gsm_{i}", "prompt": r["question"] + "\n\nSolve step by step, then give the "
                                 "final answer on the last line as: Answer: <number>", "reference": ans, "lang": "en"},
                                ensure_ascii=False) + "\n")
    print(f"judge {len(judge)}, translation {2 * len(pairs[16:166])}, summarization {len(xls[8:158])}; "
          f"flores passages available {len(pairs)}")


if __name__ == "__main__":
    main()
