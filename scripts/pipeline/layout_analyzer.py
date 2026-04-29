"""
Docling layout analysis with v2 pipeline defaults (ACCURATE tables, adaptive OCR, DPI scale).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from docling_core.types.doc import ImageRefMode
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorOptions,
    OcrAutoOptions,
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

from scripts.pipeline.config import PipelineConfig


@dataclass
class LayoutResult:
    """Structured result from a Docling conversion."""

    document: Any
    pdf_path: Path
    page_range: Tuple[int, int]
    meta: Dict[str, Any] = field(default_factory=dict)

    def export_dict(self) -> Dict[str, Any]:
        doc = self.document
        data = None
        for param in ("image_mode", "image_export", "image_refs"):
            try:
                data = doc.export_to_dict(**{param: ImageRefMode.EMBEDDED})
                break
            except TypeError:
                continue
        if data is None:
            data = doc.export_to_dict()
        return data


class LayoutAnalyzer:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()

    def build_converter(self, no_ocr: bool = False) -> DocumentConverter:
        cfg = self.config
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = not no_ocr
        pipeline_options.do_table_structure = True
        pipeline_options.generate_picture_images = True
        pipeline_options.accelerator_options = AcceleratorOptions(
            num_threads=cfg.max_workers,
            device=cfg.device,
        )
        pipeline_options.ocr_options = OcrAutoOptions(
            lang=cfg.ocr_languages,
            force_full_page_ocr=cfg.force_full_page_ocr,
        )
        if cfg.images_scale > 0:
            pipeline_options.images_scale = cfg.images_scale
        else:
            pipeline_options.images_scale = cfg.images_scale_for_dpi()
        pipeline_options.table_structure_options = TableStructureOptions(
            do_cell_matching=cfg.do_cell_matching,
            mode=TableFormerMode.ACCURATE,
        )

        if cfg.pdf_backend == "pypdfium2":
            format_options = {
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    backend=PyPdfiumDocumentBackend,
                )
            }
        else:
            format_options = {
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                )
            }
        return DocumentConverter(format_options=format_options)

    def analyze(
        self,
        pdf_path: Path,
        page_range: Tuple[int, int],
        *,
        no_ocr: bool = False,
    ) -> LayoutResult:
        """Run Docling on inclusive page range (start, end)."""
        converter = self.build_converter(no_ocr=no_ocr)
        result = converter.convert(str(pdf_path), page_range=page_range)
        return LayoutResult(
            document=result.document,
            pdf_path=pdf_path,
            page_range=page_range,
            meta={"source": pdf_path.name},
        )
