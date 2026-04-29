"""Tests for pipeline table extraction."""

from scripts.pipeline.table_extractor import (
    _reconstruct_merged_cells,
    TableExtractor,
)


def test_reconstruct_merged_cells_span():
    cells = [
        {
            "start_row_offset_idx": 0,
            "end_row_offset_idx": 1,
            "start_col_offset_idx": 0,
            "end_col_offset_idx": 0,
            "text": "Merged",
        },
        {
            "start_row_offset_idx": 1,
            "end_row_offset_idx": 1,
            "start_col_offset_idx": 0,
            "end_col_offset_idx": 0,
            "text": "A",
        },
    ]
    grid, merge = _reconstruct_merged_cells(cells)
    assert len(grid) == 2
    assert merge["spans"]


def test_extract_table_empty_cells_fallback_skips_without_pdf():
    tex = TableExtractor()
    table_data = {"data": {"table_cells": []}, "prov": [{"page_no": 1}]}
    td = tex.extract_table(table_data, [], pdf_path=None)
    assert td.markdown == "" or td.markdown is not None
