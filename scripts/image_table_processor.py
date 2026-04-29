"""
Image and Table Processing Module for NBC RAG System

Handles:
- VLM-based image captioning
- Table-to-markdown conversion
- Formula extraction

.. deprecated::
    Legacy v1 pipeline. Prefer ``scripts.pipeline`` (table_extractor, image_extractor,
    formula_extractor) when using ``--pipeline v2`` / parsed_v2 ingestion.
"""

import base64
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Any

from PIL import Image
import io


@dataclass
class ImageDescription:
    image_path: str
    caption: str
    alt_text: str
    page_number: int
    figure_number: Optional[str] = None


@dataclass
class TableMarkdown:
    original_data: Dict
    markdown: str
    caption: str
    page_number: int
    table_number: Optional[str] = None


@dataclass
class FormulaExtraction:
    latex: str
    description: str
    equation_number: Optional[str]
    page_number: int


class TableToMarkdown:
    """Convert Docling table JSON to Markdown format."""

    @staticmethod
    def convert_table_to_markdown(table_data: Dict) -> str:
        """Convert Docling table structure to Markdown."""
        cells = table_data.get("data", {}).get("table_cells", [])
        if not cells:
            return ""

        max_col = max(cell.get("end_col_offset_idx", 0) for cell in cells) + 1

        rows_data = {}
        for cell in cells:
            row_idx = cell.get("start_row_offset_idx", 0)
            col_idx = cell.get("start_col_offset_idx", 0)
            text = cell.get("text", "").strip()

            if row_idx not in rows_data:
                rows_data[row_idx] = {}
            rows_data[row_idx][col_idx] = text

        if not rows_data:
            return ""

        markdown_lines = []
        sorted_rows = sorted(rows_data.keys())

        header_row = []
        for col_idx in range(max_col):
            cell_text = rows_data.get(0, {}).get(col_idx, "")
            header_row.append(cell_text)

        if any(header_row):
            markdown_lines.append("| " + " | ".join(header_row) + " |")
            markdown_lines.append("|" + "|".join(["---"] * max_col) + "|")

        for row_idx in sorted_rows[1:]:
            row_cells = []
            for col_idx in range(max_col):
                cell_text = rows_data[row_idx].get(col_idx, "")
                row_cells.append(cell_text)
            markdown_lines.append("| " + " | ".join(row_cells) + " |")

        return "\n".join(markdown_lines)

    @staticmethod
    def extract_table_caption(table_data: Dict, default: str = "Table") -> str:
        """Extract caption from table metadata."""
        captions = table_data.get("captions", [])
        if captions and isinstance(captions, list):
            for cap in captions:
                if isinstance(cap, dict):
                    text = cap.get("text", "")
                    if text:
                        return text
                elif isinstance(cap, str):
                    return cap
        return default

    @staticmethod
    def extract_table_number(caption: str, fallback: Optional[str] = None) -> Optional[str]:
        match = re.search(r"(?:Table|tbl\.?)\s*(\d+(?:\.\d+)*)", caption, re.IGNORECASE)
        if match:
            return match.group(1)
        return fallback


class FormulaExtractor:
    """Extract and convert formulas to LaTeX."""

    COMMON_PATTERNS = {
        r"m\s*=\s*P": r"m = P",
        r"A\s*=\s*lw": r"A = l \times w",
        r"V\s*=\s*lwh": r"V = l \times w \times h",
    }

    GREEK_LETTERS = {
        "alpha": r"\alpha",
        "beta": r"\beta",
        "gamma": r"\gamma",
        "delta": r"\delta",
        "sigma": r"\sigma",
        "theta": r"\theta",
        "phi": r"\phi",
        "omega": r"\omega",
    }

    @staticmethod
    def convert_to_latex(formula_text: str) -> str:
        """Convert plain formula to LaTeX."""
        latex = formula_text

        latex = re.sub(r"(\w+)\s*=\s*", r"\1 = ", latex)
        latex = re.sub(r"sqrt\(([^)]+)\)", r"\\sqrt{\1}", latex)
        latex = re.sub(r"(\d+)\^(\d+)", r"\1^{\2}", latex)
        latex = re.sub(r"(\w+)\^(\d+)", r"^{\2}", latex)

        for greek, tex in FormulaExtractor.GREEK_LETTERS.items():
            latex = re.sub(rf"\b{greek}\b", tex, latex)

        latex = re.sub(r"(\w+)\s*≤\s*", r"\1 \\leq ", latex)
        latex = re.sub(r"(\w+)\s*≥\s*", r"\1 \\geq ", latex)
        latex = re.sub(r"(\w+)\s*\*\s*(\w+)", r"\1 \times \2", latex)

        return latex

    @staticmethod
    def extract_equation_numbers(text: str) -> List[str]:
        """Extract equation numbers from text."""
        patterns = [
            r"\(?Equation\s*(\d+(?:\.\d+)*)\)?",
            r"\(?Eq(?:uation)?\.?\s*(\d+(?:\.\d+)*)\)?",
            r"\((\d+(?:\.\d+)*)\)",
        ]

        numbers = []
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            numbers.extend(matches)

        return list(set(numbers))


class ImageCaptioner:
    """Generate captions for images using VLM."""

    def __init__(self, vlm_model: str = "llava-v1.5-13b"):
        self.vlm_model = vlm_model
        self._model = None
        self._processor = None

    def _load_model(self):
        """Lazy load VLM model."""
        if self._model is not None:
            return

        try:
            from transformers import AutoProcessor, AutoModelForVision2Seq
            from PIL import Image as PILImage

            self._processor = AutoProcessor.from_pretrained(self.vlm_model)
            self._model = AutoModelForVision2Seq.from_pretrained(
                self.vlm_model,
                torch_dtype="auto",
                device_map="auto",
            )
        except ImportError:
            raise ImportError(
                "transformers and PIL required. Install: pip install transformers pillow"
            )

    def generate_caption(
        self,
        image_path: str,
        prompt: str = "Describe this architectural diagram or figure in detail. Include dimensions, labels, and any technical annotations.",
    ) -> ImageDescription:
        """Generate caption for an image."""
        self._load_model()

        image = PILImage.open(image_path).convert("RGB")

        inputs = self._processor(
            text=prompt,
            images=image,
            return_tensors="pt",
        ).to(self._model.device)

        with self._model.no_inference():
            output = self._model.generate(**inputs, max_new_tokens=256)

        caption = self._processor.decode(output[0], skip_special_tokens=True)

        figure_match = re.search(
            r"(?:Fig\.?|Figure)\s*(\d+(?:\.\d+)*)", image_path, re.IGNORECASE
        )
        figure_number = figure_match.group(1) if figure_match else None

        return ImageDescription(
            image_path=image_path,
            caption=caption,
            alt_text=caption[:200],
            page_number=0,
            figure_number=figure_number,
        )

    def generate_caption_from_bytes(
        self,
        image_bytes: bytes,
        image_format: str = "PNG",
        prompt: str = "Describe this architectural diagram or figure in detail.",
    ) -> ImageDescription:
        """Generate caption from image bytes."""
        self._load_model()

        image = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")

        inputs = self._processor(
            text=prompt,
            images=image,
            return_tensors="pt",
        ).to(self._model.device)

        with self._model.no_inference():
            output = self._model.generate(**inputs, max_new_tokens=256)

        caption = self._processor.decode(output[0], skip_special_tokens=True)

        return ImageDescription(
            image_path="embedded",
            caption=caption,
            alt_text=caption[:200],
            page_number=0,
        )


class ImageExtractor:
    """Extract images from Docling JSON."""

    @staticmethod
    def extract_image_data(picture_data: Dict) -> Optional[bytes]:
        """Extract image binary data from Docling picture."""
        image_obj = picture_data.get("image", {})
        if not isinstance(image_obj, dict):
            return None

        uri = image_obj.get("uri", "")
        if uri.startswith("data:image/"):
            match = re.match(r"data:image/[^;]+;base64,(.+)", uri)
            if match:
                base64_data = match.group(1)
                try:
                    return base64.b64decode(base64_data)
                except Exception:
                    pass

        base64_data = image_obj.get("bytes") or image_obj.get("data")
        if base64_data:
            try:
                return base64.b64decode(base64_data)
            except Exception:
                pass

        base64_data = picture_data.get("image_base64")
        if base64_data:
            try:
                return base64.b64decode(base64_data)
            except Exception:
                pass

        return None

    @staticmethod
    def extract_image_caption(
        picture_data: Dict, default: str = "Architectural diagram or figure"
    ) -> str:
        """Extract caption from picture metadata."""
        captions = picture_data.get("captions", [])
        if captions and isinstance(captions, list):
            for cap in captions:
                if isinstance(cap, dict):
                    text = cap.get("text", "")
                    if text:
                        return text
                elif isinstance(cap, str):
                    return cap
        return default

    @staticmethod
    def save_image(
        image_data: bytes,
        output_dir: Path,
        document_name: str,
        picture_index: int,
        page_number: int,
    ) -> str:
        """Save extracted image to file."""
        output_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{document_name}_p{picture_index}_page{page_number}.png"
        filepath = output_dir / filename

        with open(filepath, "wb") as f:
            f.write(image_data)

        return str(filepath)


class NBCImageTableProcessor:
    """
    Main processor for images and tables in NBC documents.

    Integrates extraction, captioning, and conversion.
    """

    def __init__(
        self,
        vlm_model: Optional[str] = "llava-v1.5-13b",
        output_dir: Optional[Path] = None,
    ):
        warnings.warn(
            "NBCImageTableProcessor is deprecated for v2; use scripts.pipeline.*",
            DeprecationWarning,
            stacklevel=2,
        )
        self.output_dir = output_dir or Path("data/images")
        self.image_captioner = ImageCaptioner(vlm_model) if vlm_model else None

    def process_table(
        self,
        table_data: Dict,
        table_index: int,
    ) -> TableMarkdown:
        """Process a single table from Docling JSON."""
        markdown = TableToMarkdown.convert_table_to_markdown(table_data)
        caption = TableToMarkdown.extract_table_caption(
            table_data, f"Table {table_index}"
        )

        prov = table_data.get("prov", [])
        page_number = prov[0].get("page_no", 0) if prov else 0

        return TableMarkdown(
            original_data=table_data,
            markdown=markdown,
            caption=caption,
            page_number=page_number,
            table_number=TableToMarkdown.extract_table_number(
                caption, fallback=str(table_index)
            ),
        )

    def process_image(
        self,
        picture_data: Dict,
        picture_index: int,
        document_name: str,
    ) -> Optional[ImageDescription]:
        """Process a single image - extract and caption."""
        prov = picture_data.get("prov", [])
        page_number = prov[0].get("page_no", 0) if prov else 0

        image_data = ImageExtractor.extract_image_data(picture_data)
        if not image_data:
            return None

        image_path = ImageExtractor.save_image(
            image_data,
            self.output_dir,
            document_name,
            picture_index,
            page_number,
        )

        if self.image_captioner:
            try:
                return self.image_captioner.generate_caption(image_path)
            except Exception as e:
                return ImageDescription(
                    image_path=image_path,
                    caption="Image extracted but captioning failed.",
                    alt_text="",
                    page_number=page_number,
                )
        else:
            docling_caption = ImageExtractor.extract_image_caption(
                picture_data, f"Figure {picture_index} from {document_name}"
            )
            figure_match = re.search(
                r"(?:Fig\.?|Figure)\s*(\d+(?:\.\d+)*)", docling_caption, re.IGNORECASE
            )
            figure_number = figure_match.group(1) if figure_match else None

            return ImageDescription(
                image_path=image_path,
                caption=docling_caption,
                alt_text=docling_caption[:200],
                page_number=page_number,
                figure_number=figure_number,
            )

    def process_docling_document(
        self,
        docling_json_path: Path,
        output_images: bool = True,
        caption_images: bool = True,
    ) -> Dict[str, Any]:
        """
        Process full Docling JSON document.

        Returns:
            Dictionary with:
            - tables: List[TableMarkdown]
            - images: List[ImageDescription]
            - formulas: List[FormulaExtraction]
        """
        with open(docling_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        document_name = data.get("name", "nbc")

        tables = []
        for idx, table in enumerate(data.get("tables", [])):
            tables.append(self.process_table(table, idx))

        images = []
        if output_images:
            for idx, picture in enumerate(data.get("pictures", [])):
                img_desc = self.process_image(picture, idx, document_name)
                if img_desc:
                    images.append(img_desc)

        formulas = []
        for text_item in data.get("texts", []):
            if text_item.get("label") in ["formula", "equation"]:
                formula_text = text_item.get("text", "")
                if formula_text:
                    eq_numbers = FormulaExtractor.extract_equation_numbers(formula_text)
                    latex = FormulaExtractor.convert_to_latex(formula_text)

                    prov = text_item.get("prov", [])
                    page = prov[0].get("page_no", 0) if prov else 0

                    formulas.append(
                        FormulaExtraction(
                            latex=latex,
                            description=formula_text,
                            equation_number=eq_numbers[0] if eq_numbers else None,
                            page_number=page,
                        )
                    )

        return {
            "document_name": document_name,
            "tables": tables,
            "images": images,
            "formulas": formulas,
        }


def main():
    """Example usage."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python image_table_processor.py <docling_json_path>")
        sys.exit(1)

    processor = NBCImageTableProcessor(
        vlm_model="llava-v1.5-13b",
        output_dir=Path("data/images"),
    )

    result = processor.process_docling_document(Path(sys.argv[1]))

    print(f"Document: {result['document_name']}")
    print(f"Tables: {len(result['tables'])}")
    print(f"Images: {len(result['images'])}")
    print(f"Formulas: {len(result['formulas'])}")

    if result["tables"]:
        print("\nFirst table markdown:")
        print(result["tables"][0].markdown[:500])

    if result["images"]:
        print("\nFirst image caption:")
        print(result["images"][0].caption[:200])


if __name__ == "__main__":
    main()
