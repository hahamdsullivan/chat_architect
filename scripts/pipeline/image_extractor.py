"""
Figure extraction: spatial caption linking, optional VLM via Ollama, DPI-aware paths.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from scripts.pipeline.config import PipelineConfig
from scripts.pipeline.schema import FigureData


def _picture_bbox(picture_data: Dict[str, Any]) -> Optional[Dict[str, float]]:
    prov = picture_data.get("prov") or []
    if not prov:
        return None
    bb = prov[0].get("bbox")
    if not bb or not isinstance(bb, dict):
        return None
    return {
        "l": float(bb.get("l", bb.get("x0", 0))),
        "t": float(bb.get("t", bb.get("y0", 0))),
        "r": float(bb.get("r", bb.get("x1", 0))),
        "b": float(bb.get("b", bb.get("y1", 0))),
    }


def _page_area_placeholder(page_no: int) -> float:
    # Without page size, assume Letter ~ 612*792 pt
    return 612.0 * 792.0


def _figure_area_frac(picture_data: Dict[str, Any]) -> float:
    bb = _picture_bbox(picture_data)
    if not bb:
        return 0.0
    w = max(bb["r"] - bb["l"], 1.0)
    h = max(bb["b"] - bb["t"], 1.0)
    prov = picture_data.get("prov") or []
    page = int(prov[0].get("page_no", 1)) if prov else 1
    page_area = _page_area_placeholder(page)
    return (w * h) / page_area


def _find_figure_caption(
    picture_bbox: Optional[Dict[str, float]],
    text_blocks: List[Dict[str, Any]],
    px_limit: float,
) -> str:
    if not picture_bbox:
        return ""
    best_dist = 1e9
    best_text = ""
    pat = re.compile(r"(?i)(?:fig\.?|figure)\s*(\d+(?:\.\d+)*)")
    for block in text_blocks:
        text = (block.get("text") or "").strip()
        if not pat.search(text):
            continue
        prov = block.get("prov") or []
        if not prov:
            continue
        bb = prov[0].get("bbox")
        if not bb or not isinstance(bb, dict):
            continue
        bb_d = {
            "l": float(bb.get("l", bb.get("x0", 0))),
            "t": float(bb.get("t", bb.get("y0", 0))),
            "r": float(bb.get("r", bb.get("x1", 0))),
            "b": float(bb.get("b", bb.get("y1", 0))),
        }
        cy_b = (bb_d["t"] + bb_d["b"]) / 2
        cy_p = (picture_bbox["t"] + picture_bbox["b"]) / 2
        cx_b = (bb_d["l"] + bb_d["r"]) / 2
        cx_p = (picture_bbox["l"] + picture_bbox["r"]) / 2
        dist = ((cx_b - cx_p) ** 2 + (cy_b - cy_p) ** 2) ** 0.5
        if dist < px_limit and dist < best_dist:
            best_dist = dist
            best_text = text
    return best_text


def _ollama_caption(image_bytes: bytes, model: str, host: str) -> Optional[str]:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    url = f"{host.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": "Describe this architectural or code figure briefly for search retrieval.",
        "images": [b64],
        "stream": False,
    }
    try:
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        return (data.get("response") or "").strip() or None
    except Exception:
        return None


class ImageExtractor:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()

    def extract_figure(
        self,
        picture_data: Dict[str, Any],
        text_blocks: List[Dict[str, Any]],
        *,
        image_path: Optional[str] = None,
        use_vlm: bool = False,
        ollama_model: str = "gemma3:4b",
        ollama_host: str = "http://localhost:11434",
        image_bytes: Optional[bytes] = None,
    ) -> Optional[FigureData]:
        cfg = self.config
        bbox = _picture_bbox(picture_data)
        caption = _find_figure_caption(bbox, text_blocks, cfg.caption_figure_px)

        frac = _figure_area_frac(picture_data)
        if frac < cfg.decorative_image_page_fraction and not caption:
            return None

        fig_num = None
        m = re.search(r"(?i)(?:fig\.?|figure)\s*(\d+(?:\.\d+)*)", caption)
        if m:
            fig_num = m.group(1)

        vlm = None
        if use_vlm and image_bytes:
            vlm = _ollama_caption(image_bytes, ollama_model, ollama_host)

        return FigureData(
            image_path=image_path,
            caption=caption or "",
            figure_number=fig_num,
            vlm_description=vlm,
            dpi=float(cfg.target_dpi),
        )
