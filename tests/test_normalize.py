"""Unit tests for :mod:`normalize`."""

import pytest

from normalize import normalize


@pytest.mark.parametrize(
    "raw, expected, rule",
    [
        ("ي", "ی", "Arabic yeh -> Urdu yeh"),
        ("ى", "ی", "alef maksura -> Urdu yeh"),
        ("كتاب", "کتاب", "Arabic kaf -> Urdu kaf"),
        ("الله", "اللہ", "Arabic heh -> gol heh"),
        ("بھی", "بھی", "do-chashmi heh is kept"),
        ("کــتاب", "کتاب", "tatweel removed"),
        ("۲۰۲۶", "2026", "Urdu digits -> ASCII"),
        ("٢٠٢٦", "2026", "Arabic-Indic digits -> ASCII"),
        ("\ufeff\u200eا\u200f", "ا", "BOM and direction marks removed"),
        ("ا\u00a0ب", "ا ب", "NBSP -> space"),
        ("ا   ب", "ا ب", "runs of spaces collapse"),
        ("a\r\n\r\n\nb", "a\nb", "line endings and blank lines"),
        ("a\u2028b\u2029c", "a\nb\nc", "Unicode line/paragraph separators"),
        ("  ا  \n  ب  ", "ا\nب", "lines stripped"),
        ("\ufef1", "ی", "presentation-form yeh -> Urdu yeh"),
        ("\ufb8f", "ک", "presentation-form keheh -> Urdu kaf"),
        ("ہ\u0654", "ۂ", "heh goal + hamza composes"),
        ("ه\u0654", "ۂ", "Arabic heh + hamza -> heh goal with hamza"),
        ("ي\u0654", "ئ", "decomposed yeh + hamza -> precomposed"),
        ("ة", "ۃ", "teh marbuta -> Urdu teh marbuta goal"),
    ],
)
def test_rules(raw, expected, rule):
    assert normalize(raw) == expected, rule


def test_diacritics_are_kept():
    urdu = "ا\u064fرد\u064fو"  # ا\u064fرد\u064fو
    assert normalize(urdu) == urdu


def test_zwnj_kept_between_joining_letters():
    # ZWNJ after گ (dual-joining) before a letter changes rendering: keep it.
    word = "گ\u200cہ"
    assert normalize(word) == word


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("ا\u200cب", "اب"),         # after alef: no-op
        ("ب\u200c ب", "ب ب"),       # before a space
        ("\u200cب", "ب"),                     # at start
        ("ب\u200c", "ب"),                     # at end
        ("ب\u200c\u200cب", "ب\u200cب"),  # runs collapse
    ],
)
def test_redundant_zwnj_removed(raw, expected):
    assert normalize(raw) == expected


def test_isolated_harakat_lose_their_space():
    assert normalize("ب\ufe76") == "ب\u064e"  # isolated fatha form


def test_zwj_removed_in_urdu_but_kept_in_emoji():
    assert normalize("ب\u200dب") == "بب"
    family = "👩\u200d👩\u200d👧"
    assert normalize(family) == family


def test_english_and_emoji_untouched():
    text = "Pakistan Zindabad 🇵🇰 — it's 100% fine."
    assert normalize(text) == text


def test_empty():
    assert normalize("") == ""
    assert normalize("   \n\n ") == ""


@pytest.mark.parametrize(
    "text",
    [
        "كها ـ۱۲ \u200cا\u200cگ\u200cہ",
        "\ufef1\ufb8fه\u0654  \r\n\u00a0x",
        "\ufdfa \ufefb \ufdf2",
    ],
)
def test_idempotent(text):
    once = normalize(text)
    assert normalize(once) == once
