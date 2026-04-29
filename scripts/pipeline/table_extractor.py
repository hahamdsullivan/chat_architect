"""
Table extraction: merged cells from Docling, pdfplumber fallback, spatial caption linking.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from scripts.pipeline.config import PipelineConfig
from scripts.pipeline.schema import BoundingBox, TableData


def _bbox_from_prov(table_data: Dict[str, Any]) -> Optional[Dict[str, float]]:
    prov = table_data.get("prov") or []
    if not prov:
        return None
    p0 = prov[0]
    bbox = p0.get("bbox")
    if not bbox:
        return None
    if isinstance(bbox, dict):
        return {
            "l": float(bbox.get("l", bbox.get("x0", 0))),
            "t": float(bbox.get("t", bbox.get("y0", 0))),
            "r": float(bbox.get("r", bbox.get("x1", 0))),
            "b": float(bbox.get("b", bbox.get("y1", 0))),
        }
    return None


def _center_y(b: Dict[str, float]) -> float:
    return (b["t"] + b["b"]) / 2.0


def _distance_table_caption(table_bbox: Dict[str, float], block: Dict[str, Any], px_limit: float) -> Optional[float]:
    """Return distance if block is a plausible caption above/near table."""
    text = (block.get("text") or "").strip()
    if not text or len(text) < 3:
        return None
    if not re.search(r"(?i)table\s*\d", text):
        return None
    prov = block.get("prov") or []
    if not prov:
        return None
    bb = prov[0].get("bbox")
    if not bb or not isinstance(bb, dict):
        return None
    bb_d = {
        "l": float(bb.get("l", bb.get("x0", 0))),
        "t": float(bb.get("t", bb.get("y0", 0))),
        "r": float(bb.get("r", bb.get("x1", 0))),
        "b": float(bb.get("b", bb.get("y1", 0))),
    }
    # caption usually above table: block bottom near table top
    dy = abs(bb_d["b"] - table_bbox["t"])
    cx_t = (table_bbox["l"] + table_bbox["r"]) / 2
    cx_b = (bb_d["l"] + bb_d["r"]) / 2
    dx = abs(cx_t - cx_b)
    dist = (dx * dx + dy * dy) ** 0.5
    if dist <= px_limit:
        return dist
    return None


def _find_table_caption(
    table_bbox: Optional[Dict[str, float]],
    text_blocks: List[Dict[str, Any]],
    px_limit: float,
) -> str:
    if not table_bbox:
        return ""
    best: Tuple[float, str] = (1e9, "")
    for block in text_blocks:
        d = _distance_table_caption(table_bbox, block, px_limit)
        if d is not None and d < best[0]:
            best = (d, (block.get("text") or "").strip())
    return best[1]


def _reconstruct_merged_cells(cells: List[Dict[str, Any]]) -> Tuple[List[List[str]], Dict[str, Any]]:
    """
    Build a row-major grid honoring spans via start/end row/col offsets (Docling).
    """
    if not cells:
        return [], {}

    max_row = 0
    max_col = 0
    for c in cells:
        max_row = max(max_row, int(c.get("end_row_offset_idx", c.get("start_row_offset_idx", 0))))
        max_col = max(max_col, int(c.get("end_col_offset_idx", c.get("start_col_offset_idx", 0))))
    n_rows = max_row + 1
    n_cols = max_col + 1

    grid: List[List[str]] = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    merge_map: Dict[str, Any] = {"spans": []}

    for c in cells:
        r0 = int(c.get("start_row_offset_idx", 0))
        r1 = int(c.get("end_row_offset_idx", r0))
        c0 = int(c.get("start_col_offset_idx", 0))
        c1 = int(c.get("end_col_offset_idx", c0))
        text = (c.get("text") or "").strip()
        grid[r0][c0] = text
        if r1 != r0 or c1 != c0:
            merge_map["spans"].append({"r0": r0, "r1": r1, "c0": c0, "c1": c1, "text": text})

    return grid, merge_map


def _grid_to_markdown(grid: List[List[str]]) -> str:
    if not grid:
        return ""
    n_cols = max(len(r) for r in grid)
    lines = []
    header = [grid[0][j] if j < len(grid[0]) else "" for j in range(n_cols)]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * n_cols) + "|")
    for i in range(1, len(grid)):
        row = [grid[i][j] if j < len(grid[i]) else "" for j in range(n_cols)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _table_confidence_from_cells(cells: List[Dict[str, Any]]) -> float:
    if not cells:
        return 0.0
    nonempty = sum(1 for c in cells if (c.get("text") or "").strip())
    return nonempty / len(cells)


def _empty_cell_ratio(grid: List[List[str]]) -> float:
    total = sum(len(r) for r in grid)
    if not total:
        return 1.0
    empty = sum(1 for r in grid for c in r if not (c or "").strip())
    return empty / total


def _fallback_pdfplumber(
    pdf_path: Path,
    page_1based: int,
    bbox: Optional[Dict[str, float]],
) -> Tuple[List[List[str]], float]:
    try:
        import pdfplumber
    except ImportError:
        return [], 0.0

    out_grid: List[List[str]] = []
    conf = 0.5
    with pdfplumber.open(pdf_path) as pdf:
        if page_1based < 1 or page_1based > len(pdf.pages):
            return [], 0.0
        page = pdf.pages[page_1based - 1]
        crop = page
        if bbox:
            try:
                crop = page.within_bbox(
                    (
                        bbox["l"],
                        bbox["t"],
                        bbox["r"],
                        bbox["b"],
                    )
                )
            except Exception:
                crop = page
        tables = crop.find_tables() or []
        if not tables:
            return [], 0.4
        t0 = tables[0]
        extracted = t0.extract()
        if extracted:
            out_grid = [[str(c or "") for c in row] for row in extracted]
            conf = 0.75
    return out_grid, conf


class TableExtractor:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()

    def extract_table(
        self,
        table_data: Dict[str, Any],
        page_blocks: List[Dict[str, Any]],
        pdf_path: Optional[Path] = None,
    ) -> TableData:
        cfg = self.config
        cells = (table_data.get("data") or {}).get("table_cells") or []
        grid, merge_map = _reconstruct_merged_cells(cells)
        conf = _table_confidence_from_cells(cells)
        method = "docling"
        empty_ratio = _empty_cell_ratio(grid)

        if pdf_path and (
            not grid
            or conf < cfg.min_table_confidence
            or empty_ratio > cfg.table_fallback_empty_cell_ratio
        ):
            prov = table_data.get("prov") or []
            page_no = int(prov[0].get("page_no", 1)) if prov else 1
            bbox = _bbox_from_prov(table_data)
            fb_grid, fb_conf = _fallback_pdfplumber(pdf_path, page_no, bbox)
            if fb_grid and len([x for row in fb_grid for x in row if x]) >= len([x for row in grid for x in row if x]) * 0.5:
                grid = fb_grid
                merge_map = {"spans": [], "fallback": "pdfplumber"}
                conf = fb_conf
                method = "pdfplumber"

        md = _grid_to_markdown(grid)
        caption = _find_table_caption(_bbox_from_prov(table_data), page_blocks, cfg.caption_table_px)
        if not caption:
            caps = table_data.get("captions") or []
            for cap in caps:
                if isinstance(cap, dict) and cap.get("text"):
                    caption = str(cap["text"])
                    break
                if isinstance(cap, str):
                    caption = cap
                    break

        tbl_num = None
        m = re.search(r"(?i)(?:Table|tbl\.?)\s*(\d+(?:\.\d+)*)", caption)
        if m:
            tbl_num = m.group(1)

        json_rows = []
        if grid:
            headers = [c.strip() for c in grid[0]]
            for row in grid[1:]:
                json_rows.append({headers[i]: row[i] if i < len(row) else "" for i in range(len(headers))})

        return TableData(
            headers=[c for c in grid[0]] if grid else [],
            rows=grid[1:] if len(grid) > 1 else [],
            merge_map=merge_map,
            markdown=md,
            json_rows=json_rows,
            caption=caption or "",
            table_number=tbl_num,
            confidence=float(min(1.0, max(conf, 0.01))),
            extraction_method=method,
        )
