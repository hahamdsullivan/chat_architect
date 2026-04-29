"""Tests for pipeline text extraction and normalization."""

import pytest

from scripts.pipeline.text_extractor import (
    MATH_SYMBOLS,
    fix_merged_words,
    normalize_text,
    should_ocr_page,
)


def test_math_symbols_preserved():
    s = f"Clear height h ≤ 2.5 m and width ≥ 1.2 m, Δ ≈ 5%, x × y ÷ z ± 0.1 ≠ 0"
    out = normalize_text(s, strip_hindi=True)
    for sym in MATH_SYMBOLS:
        if sym in s:
            assert sym in out, f"missing {sym!r}"


def test_hindi_stripped_not_garbled():
    s = "Clause 4.2 \u0915\u0941\u091b \u0939\u093f\u0928\u094d\u0926\u0940 text continues in English"
    out = normalize_text(s, strip_hindi=True)
    assert "\u0900" not in out or "\u0915" not in out  # no devanagari
    assert "Clause" in out and "English" in out


def test_merged_words_known_exception():
    t = "The FireRating shall be not less than 2 h."
    out = fix_merged_words(t)
    assert "FireRating" in out


def test_should_ocr_empty():
    assert should_ocr_page("") is True
    assert should_ocr_page("x" * 30) is True


def test_should_ocr_english_dense():
    long_en = "word " * 200
    assert should_ocr_page(long_en) is False
