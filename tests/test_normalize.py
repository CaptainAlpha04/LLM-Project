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
        ("﻿‎ا‏", "ا", "BOM and direction marks removed"),
        ("ا ب", "ا ب", "NBSP -> space"),
        ("ا   ب", "ا ب", "runs of spaces collapse"),
        ("a\r\n\r\n\nb", "a\nb", "line endings and blank lines"),
        ("  ا  \n  ب  ", "ا\nب", "lines stripped"),
        ("ﻱ", "ی", "presentation-form yeh -> Urdu yeh"),
        ("ﮏ", "ک", "presentation-form keheh -> Urdu kaf"),
        ("ۂ", "ۂ", "heh goal + hamza composes"),
        ("هٔ", "ۂ", "Arabic heh + hamza -> heh goal with hamza"),
        ("ئ", "ئ", "decomposed yeh + hamza -> precomposed"),
        ("ة", "ۃ", "teh marbuta -> Urdu teh marbuta goal"),
    ],
)
def test_rules(raw, expected, rule):
    assert normalize(raw) == expected, rule


def test_diacritics_are_kept():
    urdu = "اُردُو"  # اُردُو
    assert normalize(urdu) == urdu


def test_zwnj_kept_between_joining_letters():
    # ZWNJ after گ (dual-joining) before a letter changes rendering: keep it.
    word = "گ‌ہ"
    assert normalize(word) == word


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("ا‌ب", "اب"),         # after alef: no-op
        ("ب‌ ب", "ب ب"),       # before a space
        ("‌ب", "ب"),                     # at start
        ("ب‌", "ب"),                     # at end
        ("ب‌‌ب", "ب‌ب"),  # runs collapse
    ],
)
def test_redundant_zwnj_removed(raw, expected):
    assert normalize(raw) == expected


def test_english_and_emoji_untouched():
    text = "Pakistan Zindabad 🇵🇰 — it's 100% fine."
    assert normalize(text) == text


def test_empty():
    assert normalize("") == ""
    assert normalize("   \n\n ") == ""


@pytest.mark.parametrize(
    "text",
    [
        "كها ـ۱۲ ‌ا‌گ‌ہ",
        "ﻱﮏهٔ  \r\n x",
        "ﷺ ﻻ ﷲ",
    ],
)
def test_idempotent(text):
    once = normalize(text)
    assert normalize(once) == once
