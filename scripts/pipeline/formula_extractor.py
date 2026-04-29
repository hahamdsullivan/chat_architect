"""
Formula extraction: Marker/texify path optional; cloud LLM via litellm; regex fallback; LaTeX validation.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from scripts.pipeline.config import PipelineConfig
from scripts.pipeline.schema import FormulaData


def _latex_validate(latex: str) -> bool:
    if not latex or not latex.strip():
        return False
    try:
        from latex2mathml.converter import convert

        convert(latex)
        return True
    except Exception:
        return False


def _regex_latex(formula_text: str) -> str:
    """Port of legacy FormulaExtractor-style heuristics."""
    latex = formula_text
    latex = re.sub(r"sqrt\(([^)]+)\)", r"\\sqrt{\1}", latex)
    latex = re.sub(r"(\d+)\^(\d+)", r"\1^{\2}", latex)
    greek = {
        "alpha": r"\alpha",
        "beta": r"\beta",
        "gamma": r"\gamma",
        "delta": r"\delta",
        "sigma": r"\sigma",
        "theta": r"\theta",
        "phi": r"\phi",
        "omega": r"\omega",
    }
    for g, tex in greek.items():
        latex = re.sub(rf"\b{g}\b", lambda m, t=tex: t, latex, flags=re.IGNORECASE)
    latex = latex.replace("≤", r"\leq ").replace("≥", r"\geq ")
    latex = re.sub(r"(\w+)\s*\*\s*(\w+)", r"\1 \\times \2", latex)
    return latex.strip()


def _extract_equation_numbers(text: str) -> List[str]:
    patterns = [
        r"\(?Equation\s*(\d+(?:\.\d+)*)\)?",
        r"\(?Eq(?:uation)?\.?\s*(\d+(?:\.\d+)*)\)?",
    ]
    nums: List[str] = []
    for p in patterns:
        nums.extend(re.findall(p, text, flags=re.IGNORECASE))
    return list(dict.fromkeys(nums))


def _llm_to_latex(plain: str, cfg: PipelineConfig) -> Optional[str]:
    if not cfg.marker_use_llm:
        return None
    if not cfg.marker_llm_api_key and not os.environ.get("LITELLM_API_KEY"):
        return None
    try:
        import litellm
    except ImportError:
        return None

    model = cfg.marker_llm_model
    messages = [
        {
            "role": "user",
            "content": (
                "Convert the following technical equation or expression to valid LaTeX "
                "suitable for inline or display math. Reply with ONLY the LaTeX, no markdown fences.\n\n"
                f"{plain[:2000]}"
            ),
        }
    ]
    kwargs: Dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.1}
    if cfg.marker_llm_api_key:
        kwargs["api_key"] = cfg.marker_llm_api_key
    if cfg.marker_llm_base_url:
        kwargs["api_base"] = cfg.marker_llm_base_url
    try:
        resp = litellm.completion(**kwargs)
        choice = resp.choices[0].message.content  # type: ignore[attr-defined]
        out = (choice or "").strip()
        out = out.removeprefix("```latex").removeprefix("```").removesuffix("```").strip()
        return out or None
    except Exception:
        return None


def _marker_convert_formulas(
    pdf_path: Path,
    page_range: Optional[Tuple[int, int]],
    device: str,
) -> List[Tuple[int, str]]:
    """
    Run marker.convert_single_pdf for the given range and pull $$...$$ / \\(...\\) segments.
    Returns list of (page_hint, latex_or_text) — page_hint may be 0 if unknown.
    """
    try:
        from marker.convert import convert_single_pdf
        from marker.models import load_all_models
    except Exception:
        return []

    import torch

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    dev = device if device in ("cuda", "cpu") else ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        models = load_all_models(device=dev, dtype=dtype)
    except Exception:
        return []

    start_page = None
    max_pages = None
    if page_range:
        start_page = page_range[0] - 1  # marker uses 0-based start_page as number of pages to skip? check convert
        # convert_single_pdf: start_page is pages to skip from start
        # From code: if start_page: for page_idx in range(start_page): doc.del_page(0)
        # So start_page is 0-based index of first page to keep? Actually it deletes first `start_page` pages.
        start_page = page_range[0] - 1
        max_pages = page_range[1] - page_range[0] + 1

    try:
        full_text, _images, _meta = convert_single_pdf(
            str(pdf_path),
            models,
            max_pages=max_pages,
            start_page=start_page,
            langs=["English"],
            batch_multiplier=1,
            ocr_all_pages=False,
        )
    except Exception:
        return []

    chunks: List[Tuple[int, str]] = []
    for block in re.findall(r"\$\$(.+?)\$\$", full_text, flags=re.DOTALL):
        chunks.append((0, block.strip()))
    for block in re.findall(r"\\\((.+?)\\\)", full_text, flags=re.DOTALL):
        chunks.append((0, block.strip()))
    return chunks


class FormulaExtractor:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()

    def extract_from_text_item(self, text: str, page: int, label: str) -> Optional[FormulaData]:
        if label not in ("formula", "equation"):
            return None
        cfg = self.config
        raw = text.strip()
        if not raw:
            return None

        latex = _regex_latex(raw)
        method = "regex"
        llm_out = _llm_to_latex(raw, cfg)
        if llm_out:
            candidate = llm_out
            if _latex_validate(candidate):
                latex = candidate
                method = "litellm"

        if not _latex_validate(latex):
            latex = raw
            method = "raw_tagged"

        nums = _extract_equation_numbers(raw)
        return FormulaData(
            latex=latex,
            raw_text=raw,
            equation_number=nums[0] if nums else None,
            extraction_method=method,
        )

    def extract_formulas(
        self,
        pdf_path: Path,
        page_range: Optional[Tuple[int, int]] = None,
    ) -> List[FormulaData]:
        """Optional full-document Marker pass; expensive."""
        cfg = self.config
        if not cfg.use_marker_formulas or not cfg.marker_run_full_convert:
            return []
        pairs = _marker_convert_formulas(pdf_path, page_range, cfg.device)
        out: List[FormulaData] = []
        for _p, tex in pairs:
            latex = tex
            method = "marker_texify"
            if cfg.marker_use_llm:
                llm = _llm_to_latex(tex, cfg)
                if llm and _latex_validate(llm):
                    latex = llm
                    method = "marker+litellm"
            if not _latex_validate(latex):
                latex = f"[FORMULA] {tex}"
                method += "_invalid"
            out.append(FormulaData(latex=latex, raw_text=tex, extraction_method=method))
        return out
