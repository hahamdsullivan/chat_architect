"""
Text normalization, English-only policy, math symbol preservation, merged-word fixes.
"""

from __future__ import annotations

import re
from typing import Set

# Strip CJK and other non-Latin scripts; keep Latin + common punctuation + math.
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]+")
# Legacy: do NOT treat math symbols as garbled (Gap #1).
CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
# Math symbols to always preserve (explicit whitelist mindset)
MATH_SYMBOLS = "≤≥×÷±≠≈"

MERGED_WORD_PATTERN = re.compile(r"([a-z])([A-Z])")

# NBC / building-code tokens: do not split camelCase inside these
KNOWN_CAMEL_EXCEPTIONS: Set[str] = {
    "FireRating",
    "LoadBearing",
    "NonCombustible",
    "FireResistance",
    "DeadLoad",
    "LiveLoad",
    "WindLoad",
    "SeismicLoad",
    "GroundFloor",
    "MezzanineFloor",
    "ExitWidth",
    "TravelDistance",
    "SmokeBarrier",
    "FireExit",
    "StandPipe",
    "HVAC",
    "AHU",
    "VAV",
    "BMS",
    "HRR",
    "NFPA",
    "ISCode",
    "NBC",
}


def should_ocr_page(text_layer: str) -> bool:
    """
    Heuristic: OCR if text layer is tiny or suspiciously non-ASCII for English docs.
    """
    if not text_layer or len(text_layer.strip()) < 50:
        return True
    non_ascii = sum(1 for c in text_layer if ord(c) > 127)
    ratio = non_ascii / max(len(text_layer), 1)
    return ratio > 0.15


def _strip_devanagari_and_cjk(text: str) -> str:
    text = DEVANAGARI_PATTERN.sub(" ", text)
    text = CJK_PATTERN.sub(" ", text)
    return text


def fix_merged_words(text: str) -> str:
    """Insert space at a-z followed by A-Z unless part of a known exception token."""
    if not text:
        return ""

    def repl(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        window_start = max(0, m.start() - 20)
        window_end = min(len(text), m.end() + 40)
        window = text[window_start:window_end]
        candidate = left + right
        # Expand to full CamelCase word for exception check
        j = m.end()
        while j < len(text) and text[j].isalpha() and text[j].islower():
            j += 1
        while j < len(text) and text[j].isalpha() and text[j].isupper():
            j += 1
        extended = text[m.start() : j]
        for exc in KNOWN_CAMEL_EXCEPTIONS:
            if exc in window or exc in extended or extended.startswith(exc[: min(len(extended), len(exc))]):
                return m.group(0)
        return f"{left} {right}"

    text = MERGED_WORD_PATTERN.sub(repl, text)
    common_merges = {
        "firstpublished": "first published",
        "firstrevision": "first revision",
        "secondrevision": "second revision",
        "thirdrevision": "third revision",
        "buildingsfor": "buildings for",
        "foundin": "found in",
        "preparationofthe": "preparation of the",
    }
    lower = text.lower()
    for merged, fixed in common_merges.items():
        if merged in lower:
            text = re.sub(re.escape(merged), fixed, text, flags=re.IGNORECASE)
    return text


def tag_footnote(text: str) -> str:
    """Wrap footnote body for downstream chunker."""
    if not text.strip():
        return text
    return f"[FOOTNOTE: {text.strip()}]"


def normalize_text(
    text: str,
    *,
    strip_hindi: bool = True,
    label: str = "",
) -> str:
    """
    Clean text: preserve math symbols, strip Devanagari cleanly, fix merges, whitespace.
    """
    if not text:
        return ""
    # Do not replace math unicode with '?'
    t = text
    if strip_hindi:
        t = _strip_devanagari_and_cjk(t)
    t = fix_merged_words(t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    if label == "footnote":
        t = tag_footnote(t)
    return t.strip()


def normalize_docling_text_item(item: dict, *, strip_hindi: bool = True) -> dict:
    """Return a shallow copy of text item with normalized fields."""
    out = dict(item)
    label = str(item.get("label", "") or "")
    if "text" in out and isinstance(out["text"], str):
        out["text"] = normalize_text(out["text"], strip_hindi=strip_hindi, label=label)
    if "caption" in out and isinstance(out["caption"], str):
        out["caption"] = normalize_text(out["caption"], strip_hindi=strip_hindi, label="")
    return out
