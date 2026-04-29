"""
Central configuration for the v2 hybrid PDF parsing pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _env_bool(key: str, default: bool) -> bool:
    v = os.environ.get(key)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _env_float(key: str, default: float) -> float:
    v = os.environ.get(key)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    v = os.environ.get(key)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default


@dataclass
class PipelineConfig:
    """Docling, chunking, Marker/LLM, and path settings."""

    # Docling / layout
    table_former_mode: str = "ACCURATE"
    do_cell_matching: bool = True
    force_full_page_ocr: bool = False
    target_dpi: int = 150
    default_page_dpi: float = 72.0
    images_scale: float = 1.5
    ocr_languages: List[str] = field(default_factory=lambda: ["en"])

    # Chunking (token estimates use ~4 chars per token heuristic where tiktoken absent)
    child_max_tokens: int = 512
    parent_max_tokens: int = 2048
    overlap_tokens: int = 64

    # Quality gates
    min_text_confidence: float = 0.9
    min_table_confidence: float = 0.7
    table_fallback_empty_cell_ratio: float = 0.4

    # Marker / formulas
    use_marker_formulas: bool = True
    marker_run_full_convert: bool = field(
        default_factory=lambda: _env_bool("MARKER_RUN_CONVERT", False)
    )
    marker_use_llm: bool = field(default_factory=lambda: _env_bool("MARKER_USE_LLM", True))
    marker_llm_model: str = field(
        default_factory=lambda: os.environ.get("MARKER_LLM_MODEL", "gemma4:31b-cloud")
    )
    marker_llm_base_url: Optional[str] = field(
        default_factory=lambda: os.environ.get("MARKER_LLM_BASE_URL")
    )
    marker_llm_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("MARKER_LLM_API_KEY")
    )

    # Paths
    output_dir: Path = field(default_factory=lambda: Path("data/parsed_v2"))
    images_dir: Path = field(default_factory=lambda: Path("data/images"))
    marker_output_dir: Path = field(default_factory=lambda: Path("data/marker_output"))

    # Processing
    batch_size: int = 5
    device: str = "cuda"
    max_workers: int = 1
    pdf_backend: str = "pypdfium2"

    # Spatial linking (pixels, doc space)
    caption_table_px: int = 50
    caption_figure_px: int = 100
    decorative_image_page_fraction: float = 0.05

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        return cls(
            force_full_page_ocr=_env_bool("PIPELINE_FORCE_FULL_PAGE_OCR", False),
            target_dpi=_env_int("PIPELINE_TARGET_DPI", 150),
            images_scale=_env_float("PIPELINE_IMAGES_SCALE", 1.5),
            child_max_tokens=_env_int("PIPELINE_CHILD_MAX_TOKENS", 512),
            parent_max_tokens=_env_int("PIPELINE_PARENT_MAX_TOKENS", 2048),
            overlap_tokens=_env_int("PIPELINE_OVERLAP_TOKENS", 64),
            min_text_confidence=_env_float("PIPELINE_MIN_TEXT_CONFIDENCE", 0.9),
            min_table_confidence=_env_float("PIPELINE_MIN_TABLE_CONFIDENCE", 0.7),
            batch_size=_env_int("PIPELINE_BATCH_SIZE", 5),
            device=os.environ.get("PIPELINE_DEVICE", "cuda"),
            max_workers=_env_int("PIPELINE_MAX_WORKERS", 1),
        )

    def images_scale_for_dpi(self, page_dpi: Optional[float] = None) -> float:
        if self.images_scale > 0:
            return self.images_scale
        dpi = page_dpi or self.default_page_dpi
        if dpi <= 0:
            dpi = self.default_page_dpi
        return max(0.5, min(2.0, self.target_dpi / dpi))
