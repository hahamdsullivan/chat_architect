"""
Lightweight cross-reference regex helpers (no llama_index dependency).
Kept in sync with ``NBCReferenceExtractor`` in ``retrieval_pipeline.py``.
"""

from __future__ import annotations

import re
from typing import Dict, List


class ReferencePatternExtractor:
    """Extract cross-references from NBC text using regex patterns."""

    CLAUSE_PATTERN = re.compile(
        r"(?:Clause|sec\.?|s\.)?\s*(\d+(?:\.\d+)*[a-z]?)", re.IGNORECASE
    )
    PART_PATTERN = re.compile(r"(?:Part|pt\.?)\s*(\d+)", re.IGNORECASE)
    TABLE_PATTERN = re.compile(r"(?:Table|tbl\.?)\s*(\d+(?:\.\d+)*)", re.IGNORECASE)
    FIGURE_PATTERN = re.compile(r"(?:Figure|Fig\.?)\s*(\d+(?:\.\d+)*)", re.IGNORECASE)
    FORMULA_PATTERN = re.compile(r"(?:Equation|eq\.?)\s*(\d+(?:\.\d+)*)", re.IGNORECASE)
    IS_PATTERN = re.compile(r"IS\s*:\s*(\d+)", re.IGNORECASE)
    NBC_PATTERN = re.compile(r"NBC\s*:\s*(\d+)", re.IGNORECASE)

    @classmethod
    def extract_all(cls, text: str) -> Dict[str, List[str]]:
        references = {
            "clauses": cls._normalize_clauses(cls.CLAUSE_PATTERN.findall(text)),
            "parts": cls.PART_PATTERN.findall(text),
            "tables": cls.TABLE_PATTERN.findall(text),
            "figures": cls.FIGURE_PATTERN.findall(text),
            "formulas": cls.FORMULA_PATTERN.findall(text),
            "is_codes": cls.IS_PATTERN.findall(text),
        }
        return references

    @classmethod
    def _normalize_clauses(cls, clauses: List[str]) -> List[str]:
        normalized = []
        for c in clauses:
            c = c.strip()
            if c and c[-1].isalpha() and not c[-2:].replace(".", "").isdigit():
                pass
            else:
                normalized.append(c.rstrip("abcdefghijklmnopqrstuvwxyz"))
        return [c for c in normalized if c] if normalized else clauses

    @classmethod
    def extract_clause_numbers(cls, text: str) -> List[str]:
        return cls.CLAUSE_PATTERN.findall(text)
