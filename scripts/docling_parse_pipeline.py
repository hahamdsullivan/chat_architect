import argparse
import gc
import json
import re
import sys
import threading
import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any

# Suppress noisy PDF warnings from pdfminer/pypdfium2
logging.getLogger("pdfminer").setLevel(logging.ERROR)

# Allow `python scripts/docling_parse_pipeline.py` without setting PYTHONPATH
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Enhanced patterns for technical document cleaning
CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u00d7\u00f7]")
GARBLED_PATTERN = re.compile(r"[\u2264\u2265\u00d7\u00f7\u2260\u2248\u00ac\u00b1]")
# Pattern to catch merged words (CamelCase or lowercase-Uppercase transitions)
MERGED_WORD_PATTERN = re.compile(r"([a-z])([A-Z])")

from docling_core.types.doc import ImageRefMode
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    AcceleratorOptions,
    OcrAutoOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend


def fix_merged_words(text: str) -> str:
    """Fixes common OCR errors where words are concatenated without spaces."""
    if not text: return ""
    # Add space between lowercase and uppercase
    text = MERGED_WORD_PATTERN.sub(r"\1 \2", text)
    # Heuristic for common technical merges found in NBC
    common_merges = {
        "firstpublished": "first published",
        "firstrevision": "first revision",
        "secondrevision": "second revision",
        "thirdrevision": "third revision",
        "buildingsfor": "buildings for",
        "foundin": "found in",
        "preparationofthe": "preparation of the"
    }
    for merged, fixed in common_merges.items():
        text = text.replace(merged, fixed)
    return text

def clean_garbled_text(text: str) -> str:
    text = GARBLED_PATTERN.sub("?", text)
    return CJK_PATTERN.sub("?", text)


def _normalize_text(text: str) -> str:
    """Hybrid normalization: cleans garbled chars and fixes OCR spacing errors."""
    if not text:
        return ""
    text = clean_garbled_text(text)
    text = fix_merged_words(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def enhance_for_rag(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Injects RAG-specific metadata to improve retrieval.
    Adds contextual summaries to tables and figures.
    """
    for text_block in data.get("texts", []):
        if "text" in text_block:
            text_block["text"] = _normalize_text(text_block["text"])
        if "caption" in text_block:
            text_block["caption"] = _normalize_text(text_block["caption"])

    for table in data.get("tables", []):
        caption = _normalize_text(table.get("caption", ""))
        table["rag_summary"] = f"Table regarding {caption if caption else 'unnamed technical data'}"
        if "caption" in table:
            table["caption"] = caption
        grid = table.get("data", {}).get("grid", [])
        for row in grid:
            for cell in row:
                if "text" in cell:
                    cell["text"] = _normalize_text(cell.get("text", ""))

    for picture in data.get("pictures", []):
        caption = _normalize_text(picture.get("caption", ""))
        picture["rag_summary"] = f"Figure/Image: {caption if caption else 'referenced visual element'}"
        if "caption" in picture:
            picture["caption"] = caption

    return data

def clean_document_json(doc, indent: int = 2) -> str:
    """Clean docling JSON output with hybrid refinement layer."""
    data = None
    try:
        for param in ["image_mode", "image_export", "image_refs"]:
            try:
                data = doc.export_to_dict(**{param: ImageRefMode.EMBEDDED})
                break
            except TypeError:
                continue
    except (ImportError, NameError):
        pass

    if data is None:
        data = doc.export_to_dict()

    data = enhance_for_rag(data)
    return json.dumps(data, indent=indent, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse NBC 2016 PDFs using Docling with batched JSON export."
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose progress output."
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Process only this PDF filename (e.g. nbc2016vol1.pdf).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Number of pages per batch (default: 5, reduce if GPU OOM).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of parallel threads (default: 1).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last processed batch.",
    )
    parser.add_argument(
        "--num-pages",
        type=int,
        default=None,
        help="Process only this many pages (for quick testing). Overrides batch-size.",
    )
    parser.add_argument(
        "--pdf-backend",
        type=str,
        choices=["auto", "pypdfium2", "docling_parse"],
        default="auto",
        help="PDF rendering backend (default: auto). pypdfium2 can yield better results for layout-heavy docs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        default="cuda",
        help="Device for inference (default: cuda). Use 'cpu' if no GPU available.",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable OCR and rely only on the PDF text layer.",
    )
    parser.add_argument(
        "--skip-cover",
        action="store_true",
        help="Skip first 3 cover pages when batching.",
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        choices=["v1", "v2"],
        default="v1",
        help="v1: legacy Docling JSON to parsed_docs. v2: hybrid pipeline to parsed_v2.",
    )

    return parser.parse_args()


def get_page_count(path: Path) -> Optional[int]:
    try:
        import pypdfium2
        doc = pypdfium2.PdfDocument(path)
        count = len(doc)
        doc.close()
        return count
    except Exception:
        return None


def _progress_poller(
    done: threading.Event,
    t0: float,
    batch_idx: int,
    total_batches: int,
    verbose: bool,
) -> None:
    if not verbose:
        return
    while not done.wait(timeout=60):
        elapsed = (time.perf_counter() - t0) / 60.0
        print(
            f"  ... batch {batch_idx}/{total_batches} ... ({elapsed:.0f} min elapsed)",
            flush=True,
        )


def process_pdf_batched(
    pdf_path: Path,
    batch_size: int,
    max_workers: int,
    verbose: bool,
    output_dir: Path,
    resume: bool,
    num_pages: Optional[int] = None,
    pdf_backend: str = "auto",
    device: str = "cuda",
    skip_cover: bool = False,
    no_ocr: bool = False,
) -> bool:

    page_count = get_page_count(pdf_path)
    if page_count is None:
        print(f"Error: Could not determine page count for {pdf_path.name}", flush=True)
        return False

    start_page = 4 if skip_cover else 1
    if num_pages is not None:
        page_count = min(num_pages, page_count - (3 if skip_cover else 0))
        batch_size = min(batch_size, page_count)
        print(
            f"Processing {pdf_path.name} ({page_count} pages, sample mode{' (skipping 3 cover pages)' if skip_cover else ''}, batch_size={batch_size})...",
            flush=True,
        )
    elif skip_cover:
        page_count -= 3
        print(
            f"Processing {pdf_path.name} ({page_count} pages, skipping 3 cover pages, batch_size={batch_size})...",
            flush=True,
        )

    batch_dir = output_dir / f"{pdf_path.stem}_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    state_file = batch_dir / "state.json"
    start_batch = 0
    if resume and state_file.exists():
        with open(state_file, "r") as f:
            state = json.load(f)
            start_batch = state.get("last_batch", 0) + 1
        print(f"Resuming from batch {start_batch}", flush=True)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = not no_ocr
    pipeline_options.do_table_structure = True
    pipeline_options.generate_picture_images = True
    pipeline_options.accelerator_options = AcceleratorOptions(
        num_threads=max_workers,
        device=device,
    )
    pipeline_options.ocr_options = OcrAutoOptions(
        lang=["en", "hi", "bn"],
        force_full_page_ocr=True,
    )
    pipeline_options.images_scale = 1.5

    if pdf_backend == "pypdfium2":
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

    converter = DocumentConverter(format_options=format_options)
    total_batches = (page_count + batch_size - 1) // batch_size

    for batch_idx in range(start_batch, total_batches):
        batch_start_page = start_page + batch_idx * batch_size
        end_page = min(
            start_page + (batch_idx + 1) * batch_size - 1, start_page + page_count - 1
        )
        sample_suffix = "_sample" if num_pages else ""
        batch_file = batch_dir / f"batch_{batch_idx:04d}{sample_suffix}.json"

        if batch_file.exists():
            if verbose:
                print(
                    f"  Skipping batch {batch_idx + 1}/{total_batches} (exists)",
                    flush=True,
                )
            continue

        if verbose:
            print(
                f"  Batch {batch_idx + 1}/{total_batches}: pages {batch_start_page}-{end_page}",
                flush=True,
            )

        t0 = time.perf_counter()
        done = threading.Event()
        progress = threading.Thread(
            target=_progress_poller,
            args=(done, t0, batch_idx + 1, total_batches, verbose),
            daemon=True,
        )
        progress.start()

        try:
            result = converter.convert(
                str(pdf_path),
                page_range=(batch_start_page, end_page),
            )
            done.set()
            progress.join(timeout=2)

            cleaned_json = clean_document_json(result.document)
            with open(batch_file, "w", encoding="utf-8") as f:
                f.write(cleaned_json)

            if not num_pages:
                with open(state_file, "w") as f:
                    json.dump({"last_batch": batch_idx, "source": pdf_path.name}, f)

            elapsed = time.perf_counter() - t0
            print(
                f"  Batch {batch_idx + 1}/{total_batches} done in {elapsed:.0f}s",
                flush=True,
            )

            del result
            del cleaned_json
            gc.collect()

            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

        except Exception as e:
            print(f"  Error in batch {batch_idx + 1}: {e}", flush=True)
            done.set()
            continue

    print(f"All batches complete. Output in {batch_dir}", flush=True)
    return True


def main() -> None:
    args = parse_args()
    verbose = args.verbose

    if getattr(args, "pipeline", "v1") == "v2":
        from scripts.pipeline.config import PipelineConfig
        from scripts.pipeline.orchestrator import PipelineOrchestrator

        input_dir = Path("data")
        input_files = sorted(input_dir.glob("*.pdf"))
        if args.pdf:
            input_files = [p for p in input_files if p.name == args.pdf]
        if not input_files:
            print(f"No PDF files found in {input_dir.resolve()}", flush=True)
            return
        cfg = PipelineConfig.from_env()
        cfg.batch_size = args.batch_size
        cfg.max_workers = args.max_workers
        cfg.device = args.device
        cfg.pdf_backend = args.pdf_backend if args.pdf_backend != "auto" else "pypdfium2"
        orch = PipelineOrchestrator(cfg)
        for pdf_path in input_files:
            print(f"\n[v2] Processing {pdf_path.name}...", flush=True)
            orch.run_volume(
                pdf_path,
                resume=args.resume,
                num_pages=args.num_pages,
                skip_cover=args.skip_cover,
                no_ocr=args.no_ocr,
                verbose=verbose,
            )
        print("\n[v2] All documents processed into data/parsed_v2/", flush=True)
        return

    input_dir = Path("data")
    output_dir = Path("data/parsed_docs")
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = sorted(input_dir.glob("*.pdf"))

    if args.pdf:
        input_files = [p for p in input_files if p.name == args.pdf]
        if not input_files:
            print(f"No PDF named {args.pdf!r} in {input_dir.resolve()}", flush=True)
            return

    if not input_files:
        print(f"No PDF files found in {input_dir.resolve()}", flush=True)
        return

    if verbose:
        print(f"[verbose] Found {len(input_files)} PDF(s)", flush=True)
        print(f"[verbose] Output dir: {output_dir.resolve()}", flush=True)
        print(
            f"[verbose] Batch size: {args.batch_size}, Workers: {args.max_workers}, Device: {args.device}",
            flush=True,
        )

    for idx, pdf_path in enumerate(input_files, start=1):
        print(f"\n[{idx}/{len(input_files)}] Processing {pdf_path.name}...", flush=True)

        success = process_pdf_batched(
            pdf_path,
            batch_size=args.batch_size,
            max_workers=args.max_workers,
            verbose=verbose,
            output_dir=output_dir,
            resume=args.resume,
            num_pages=args.num_pages,
            pdf_backend=args.pdf_backend,
            device=args.device,
            skip_cover=args.skip_cover,
        )

        if success:
            print(f"Completed {pdf_path.name}", flush=True)

    print("\nAll documents processed.", flush=True)


if __name__ == "__main__":
    main()
