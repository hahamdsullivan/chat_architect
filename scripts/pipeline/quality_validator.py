"""
Quality validation for parsed_v2 outputs (per-chunk + aggregate report).
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from scripts.pipeline.schema import ChunkDocument, ChunkType


def _non_printable_ratio(s: str) -> float:
    if not s:
        return 0.0
    bad = sum(1 for c in s if ord(c) < 32 and c not in "\n\t\r")
    return bad / len(s)


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    freq: Dict[str, int] = defaultdict(int)
    for c in s:
        freq[c] += 1
    ent = 0.0
    ln = len(s)
    for c in freq.values():
        p = c / ln
        ent -= p * math.log2(p)
    return ent


def validate_chunk(chunk: ChunkDocument) -> Dict[str, Any]:
    flags: Dict[str, bool] = {}
    text = chunk.text or ""
    flags["text_min_length"] = len(text.strip()) >= 20 or chunk.chunk_type != ChunkType.TEXT
    flags["text_entropy_ok"] = _entropy(text) > 2.0 or len(text) < 80
    flags["text_printable_ok"] = _non_printable_ratio(text) <= 0.10

    if chunk.table:
        rows = chunk.table.rows or []
        nonempty = sum(1 for r in rows for c in r if (c or "").strip())
        total = sum(len(r) for r in rows) or 1
        flags["table_nonempty_ok"] = nonempty / total >= 0.1
        flags["table_has_header"] = bool(chunk.table.headers)

    if chunk.figure:
        flags["figure_has_caption_or_vlm"] = bool(
            (chunk.figure.caption or "").strip() or (chunk.figure.vlm_description or "").strip()
        )

    if chunk.formula:
        try:
            from latex2mathml.converter import convert

            convert(chunk.formula.latex or "x")
            flags["formula_latex_ok"] = True
        except Exception:
            flags["formula_latex_ok"] = chunk.formula.extraction_method.startswith("raw")

    chunk.quality.validation_flags.update(flags)
    return flags


def validate_run(
    chunks: List[ChunkDocument],
    *,
    total_pages: int = 1,
) -> Dict[str, Any]:
    """Build quality_report.json structure."""
    for c in chunks:
        validate_chunk(c)

    text_pages = defaultdict(set)
    for c in chunks:
        if c.text.strip() and c.chunk_type == ChunkType.TEXT:
            text_pages[c.location.page_number].add(c.chunk_id)

    nonempty_pages = len([p for p, ids in text_pages.items() if ids])
    coverage = nonempty_pages / max(total_pages, 1)

    token_estimates = [c.estimate_tokens() or c.token_estimate for c in chunks if c.chunk_type == ChunkType.TEXT]
    in_range = sum(1 for t in token_estimates if 25 <= t <= 512)
    token_ratio = in_range / max(len(token_estimates), 1)

    garbled = sum(1 for c in chunks if _non_printable_ratio(c.text) > 0.10)

    figs = [c for c in chunks if c.figure]
    cap_linked = sum(1 for c in figs if (c.figure.caption or c.figure.vlm_description or "").strip())
    fig_ratio = cap_linked / max(len(figs), 1) if figs else 1.0

    refs = [r for c in chunks for r in c.cross_references]
    resolved = sum(1 for r in refs if r.resolved)
    ref_ratio = resolved / max(len(refs), 1) if refs else 1.0

    report = {
        "summary": {
            "chunk_count": len(chunks),
            "text_page_coverage": coverage,
            "figure_caption_ratio": fig_ratio,
            "cross_ref_resolution_ratio": ref_ratio,
            "token_window_ratio_25_512": token_ratio,
            "chunks_garbled_gt_10pct": garbled,
        },
        "gates": {
            "text_coverage_ok": coverage >= 0.95,
            "figure_caption_ok": fig_ratio >= 0.85 or not figs,
            "cross_ref_ok": ref_ratio >= 0.80 or not refs,
            "token_dist_ok": token_ratio >= 0.80 or not token_estimates,
            "no_garbled_ok": garbled == 0,
        },
        "per_chunk_failures": [
            {"chunk_id": c.chunk_id, "flags": c.quality.validation_flags}
            for c in chunks
            if not all(c.quality.validation_flags.values())
        ],
    }
    return report


def load_chunks_dir(chunks_dir: Path) -> List[ChunkDocument]:
    out: List[ChunkDocument] = []
    for p in sorted(chunks_dir.glob("*.json")):
        try:
            out.append(ChunkDocument.model_validate_json(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def main_cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Validate parsed_v2 quality")
    parser.add_argument("--input", type=Path, required=True, help="Volume dir (contains chunks/)")
    parser.add_argument("--pages", type=int, default=1, help="Total pages for coverage denominator")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    chunks_path = args.input / "chunks"
    chunks = load_chunks_dir(chunks_path)
    report = validate_run(chunks, total_pages=args.pages)
    out_path = args.report or (args.input / "quality_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main_cli()
