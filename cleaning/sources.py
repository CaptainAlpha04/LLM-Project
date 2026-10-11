"""Registry of corpus sources: genre, licence, and dedup priority.

The order of :data:`SOURCES` is the **dedup priority**: when two documents
are exact or near duplicates, the one from the source listed first is kept.
Hand-collected and edited sources come first, the web crawl last, so that
a news article copied onto a spam site survives in its original form.

Licence notes are what we record in the data card. Every source is used
only for non-commercial coursework and **no corpus text is redistributed**
(the repository ignores ``data/``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str
    genre: str
    url: str
    licence: str
    #: Prepend the document title as the first line (encyclopedic sources).
    prepend_title: bool = False
    #: Filter profile from :data:`cleaning.filters.PROFILES`.
    profile: str = "curated"
    #: Non-empty = evaluated but excluded from the corpus, with the reason.
    excluded: str = ""


SOURCES: list[Source] = [
    # --- curated / edited text (highest dedup priority) -------------------
    Source(
        "scraped_news", "news",
        "VOA Urdu, Express, ARY, Daily Pakistan (see collection/scrape_news.py; crawl logs kept)",
        "Collected by us. VOA text is public domain; other sites are copyright of the "
        "publishers, crawled per robots.txt for non-commercial coursework, not redistributed.",
    ),
    Source(
        "makhzan", "literature/essays",
        "https://github.com/zeerakahmed/makhzan",
        "Free for research and development; the raw text must not be redistributed or "
        "republished (copyright holders listed per file).",
        prepend_title=False,
    ),
    Source(
        "wikisource", "literature",
        "https://dumps.wikimedia.org/urwikisource/",
        "CC BY-SA 4.0 / public-domain texts (Wikimedia dump, 2026-10).",
        prepend_title=True,
    ),
    Source(
        "wikipedia", "encyclopedia",
        "https://dumps.wikimedia.org/urwiki/",
        "CC BY-SA 4.0 and GFDL (Wikimedia dump, 2026-10).",
        prepend_title=True,
    ),
    Source(
        "wikibooks", "educational",
        "https://dumps.wikimedia.org/urwikibooks/",
        "CC BY-SA 4.0 (Wikimedia dump, 2026-10).",
        prepend_title=True,
    ),
    Source(
        "wikiquote", "quotations",
        "https://dumps.wikimedia.org/urwikiquote/",
        "CC BY-SA 4.0 (Wikimedia dump, 2026-10).",
        prepend_title=True,
    ),
    # --- published, model-filtered corpora ---------------------------------
    Source(
        "finepdfs_edu", "books/education (PDF)",
        "https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu (urd_Arab)",
        "ODC-By 1.0; Common Crawl terms of use.",
        profile="web",
        excluded="Evaluated and excluded: Urdu PDFs are 79-89% VLM-OCR (rolmOCR) output with fluent-looking "
                 "hallucinated text, and the docling share has broken RTL text layers (reversed word "
                 "order, split letters). Noisy text hurts small LMs (SmolLM2).",
    ),
    Source(
        "finepdfs", "books/government/legal (PDF)",
        "https://huggingface.co/datasets/HuggingFaceFW/finepdfs (urd_Arab)",
        "ODC-By 1.0; Common Crawl terms of use.",
        profile="web",
        excluded="Evaluated and excluded: Urdu PDFs are 79-89% VLM-OCR (rolmOCR) output with fluent-looking "
                 "hallucinated text, and the docling share has broken RTL text layers (reversed word "
                 "order, split letters). Noisy text hurts small LMs (SmolLM2).",
    ),
    # --- web crawls (lowest priority) ---------------------------------------
    Source(
        "fineweb2", "web",
        "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 (urd_Arab)",
        "ODC-By 1.0; also subject to the Common Crawl terms of use.",
        profile="web",
    ),
    Source(
        "hplt3", "web",
        "https://data.hplt-project.org/three/sorted/urd_Arab (WDS bins 10, 9)",
        "CC0 for the packaging; text as crawled (Common Crawl / Internet Archive terms).",
        profile="web",
    ),
    Source(
        "madlad", "web",
        "https://huggingface.co/datasets/allenai/MADLAD-400 (ur, clean)",
        "ODC-By 1.0; Common Crawl terms of use.",
        profile="web",
    ),
]

BY_NAME: dict[str, Source] = {s.name: s for s in SOURCES}
ACTIVE: list[Source] = [s for s in SOURCES if not s.excluded]


def priority(name: str) -> int:
    """Dedup priority of a source (lower wins). Unknown sources go last."""
    for i, s in enumerate(SOURCES):
        if s.name == name:
            return i
    return len(SOURCES)
