"""
End-to-end v2 pipeline: layout → extract → chunk → cross-refs → quality → parsed_v2 files.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from scripts.pipeline.chunker import build_chunks_from_docling_dict
from scripts.pipeline.config import PipelineConfig
from scripts.pipeline.cross_ref_resolver import resolve_chunk_cross_references
from scripts.pipeline.formula_extractor import FormulaExtractor
from scripts.pipeline.image_extractor import ImageExtractor
from scripts.pipeline.layout_analyzer import LayoutAnalyzer
from scripts.pipeline.quality_validator import validate_run
from scripts.pipeline.schema import (
    ChunkDocument,
    ChunkRole,
    ChunkType,
    HierarchyInfo,
    LocationInfo,
    QualityMetrics,
)
from scripts.pipeline.table_extractor import TableExtractor
from scripts.pipeline.text_extractor import normalize_docling_text_item


def get_page_count(path: Path) -> Optional[int]:
    try:
        import pypdfium2

        doc = pypdfium2.PdfDocument(path)
        count = len(doc)
        doc.close()
        return count
    except Exception:
        return None


def _dedup_key(chunk: ChunkDocument) -> str:
    h = hashlib.sha256()
    h.update((chunk.text or "").encode("utf-8", errors="ignore"))
    h.update(str(chunk.location.page_number).encode())
    h.update(chunk.chunk_type.value.encode())
    return h.hexdigest()[:32]


def _volume_from_stem(stem: str) -> int:
    m = re.search(r"vol\s*(\d+)", stem, re.I) or re.search(r"vol(\d+)", stem, re.I)
    return int(m.group(1)) if m else 1


def _normalize_export_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(data)
    texts = []
    for t in out.get("texts") or []:
        if isinstance(t, dict):
            texts.append(normalize_docling_text_item(t))
        else:
            texts.append(t)
    out["texts"] = texts
    return out


def _parent_for_page(chunks: List[ChunkDocument], page: int) -> Optional[str]:
    """Pick a text chunk on this page to attach table/figure children."""
    best: Optional[Tuple[int, str]] = None
    for c in chunks:
        if c.chunk_type != ChunkType.TEXT:
            continue
        if c.location.page_number != page:
            continue
        key = 2 if c.role == ChunkRole.PARENT else 1
        cid = c.chunk_id
        if best is None or key > best[0]:
            best = (key, cid)
    return best[1] if best else None


class PipelineOrchestrator:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig.from_env()
        self.layout = LayoutAnalyzer(self.config)
        self.tables = TableExtractor(self.config)
        self.images = ImageExtractor(self.config)
        self.formulas = FormulaExtractor(self.config)

    def run_batch(
        self,
        pdf_path: Path,
        page_range: Tuple[int, int],
        *,
        no_ocr: bool = False,
        seen_hashes: Optional[Set[str]] = None,
    ) -> Tuple[List[ChunkDocument], Dict[str, str], List[Dict[str, Any]], Dict[str, Any]]:
        """Process one page range; return chunks, clause index, cross-ref edges, quality report."""
        seen_hashes = seen_hashes or set()
        result = self.layout.analyze(pdf_path, page_range, no_ocr=no_ocr)
        raw = result.export_dict()
        data = _normalize_export_dict(raw)
        doc_slug = re.sub(r"[^\w]+", "_", pdf_path.stem.lower()).strip("_")
        vol = _volume_from_stem(pdf_path.stem)

        text_blocks = list(data.get("texts") or [])
        chunks, clause_index = build_chunks_from_docling_dict(
            data, config=self.config, doc_slug=doc_slug, volume=vol
        )

        # Tables → chunks
        for ti, table_data in enumerate(data.get("tables") or []):
            td = self.tables.extract_table(table_data, text_blocks, pdf_path=pdf_path)
            prov = table_data.get("prov") or []
            page = int(prov[0].get("page_no", 0)) if prov else 0
            parent_id = _parent_for_page(chunks, page)
            cid = f"{doc_slug}_table_{page}_{ti}"
            hier = HierarchyInfo(
                document_id=doc_slug,
                document_name=str(data.get("name") or pdf_path.stem),
                volume=vol,
                clause_number=f"T{ti}",
                clause_title=td.caption or f"Table {ti}",
            )
            chunks.append(
                ChunkDocument(
                    chunk_id=cid,
                    chunk_type=ChunkType.TABLE,
                    role=ChunkRole.TABLE,
                    parent_chunk_id=parent_id,
                    text=td.markdown or td.caption,
                    hierarchy=hier,
                    location=LocationInfo(page_number=page),
                    table=td,
                    quality=QualityMetrics(
                        text_confidence=td.confidence,
                        extraction_method=td.extraction_method,
                    ),
                    token_estimate=max(1, len((td.markdown or "").encode()) // 4),
                )
            )

        # Pictures → chunks (reuse legacy bytes extraction)
        try:
            from scripts.image_table_processor import ImageExtractor as LegacyImg
        except ImportError:
            LegacyImg = None  # type: ignore

        for pi, picture in enumerate(data.get("pictures") or []):
            if LegacyImg:
                raw_bytes = LegacyImg.extract_image_data(picture)
            else:
                raw_bytes = None
            prov = picture.get("prov") or []
            page = int(prov[0].get("page_no", 0)) if prov else 0
            image_path: Optional[str] = None
            if raw_bytes:
                self.config.images_dir.mkdir(parents=True, exist_ok=True)
                fname = f"{doc_slug}_p{pi}_page{page}.png"
                image_path = str(self.config.images_dir / fname)
                Path(image_path).write_bytes(raw_bytes)

            fig = self.images.extract_figure(
                picture,
                text_blocks,
                image_path=image_path,
                use_vlm=False,
            )
            if fig is None:
                continue
            parent_id = _parent_for_page(chunks, page)
            cid = f"{doc_slug}_fig_{page}_{pi}"
            cap = fig.caption or (picture.get("captions") or [{}])[0]
            if isinstance(cap, dict):
                cap = cap.get("text") or ""
            hier = HierarchyInfo(
                document_id=doc_slug,
                document_name=str(data.get("name") or pdf_path.stem),
                volume=vol,
                clause_number=f"F{pi}",
                clause_title=(str(cap)[:80] if cap else "Figure"),
            )
            chunks.append(
                ChunkDocument(
                    chunk_id=cid,
                    chunk_type=ChunkType.IMAGE,
                    role=ChunkRole.IMAGE,
                    parent_chunk_id=parent_id,
                    text=fig.caption or str(cap) or "Figure",
                    hierarchy=hier,
                    location=LocationInfo(page_number=page),
                    figure=fig,
                    quality=QualityMetrics(
                        text_confidence=0.85 if fig.caption else 0.5,
                        extraction_method="spatial_caption",
                    ),
                    token_estimate=64,
                )
            )

        # Formula text items
        for item in data.get("texts") or []:
            label = str(item.get("label") or "")
            if label not in ("formula", "equation"):
                continue
            text = item.get("text") or ""
            fd = self.formulas.extract_from_text_item(text, 0, label)
            if not fd:
                continue
            prov = item.get("prov") or []
            page = int(prov[0].get("page_no", 0)) if prov else 0
            parent_id = _parent_for_page(chunks, page)
            fh = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
            cid = f"{doc_slug}_formula_{page}_{fh}"
            hier = HierarchyInfo(
                document_id=doc_slug,
                document_name=str(data.get("name") or pdf_path.stem),
                volume=vol,
                clause_number="EQ",
                clause_title="Formula",
            )
            chunks.append(
                ChunkDocument(
                    chunk_id=cid,
                    chunk_type=ChunkType.FORMULA,
                    role=ChunkRole.FORMULA,
                    parent_chunk_id=parent_id,
                    text=fd.latex or fd.raw_text,
                    hierarchy=hier,
                    location=LocationInfo(page_number=page),
                    formula=fd,
                    quality=QualityMetrics(
                        text_confidence=0.9,
                        extraction_method=fd.extraction_method,
                    ),
                    token_estimate=32,
                )
            )

        # Batch dedup (Gap #14)
        deduped: List[ChunkDocument] = []
        for c in chunks:
            k = _dedup_key(c)
            if k in seen_hashes:
                continue
            seen_hashes.add(k)
            deduped.append(c)
        chunks = deduped

        chunks, edges = resolve_chunk_cross_references(chunks, clause_index)
        n_pages = page_range[1] - page_range[0] + 1
        report = validate_run(chunks, total_pages=n_pages)

        del result, raw, data
        gc.collect()
        return chunks, clause_index, edges, report

    def run_volume(
        self,
        pdf_path: Path,
        output_root: Optional[Path] = None,
        *,
        resume: bool = False,
        num_pages: Optional[int] = None,
        skip_cover: bool = False,
        no_ocr: bool = False,
        verbose: bool = False,
    ) -> Path:
        cfg = self.config
        out_root = output_root or cfg.output_dir
        vol_dir = out_root / pdf_path.stem
        chunks_dir = vol_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        page_count = get_page_count(pdf_path)
        if page_count is None:
            raise RuntimeError(f"Could not read page count: {pdf_path}")

        start_page = 4 if skip_cover else 1
        effective_pages = page_count - (3 if skip_cover else 0)
        if num_pages is not None:
            effective_pages = min(num_pages, effective_pages)

        batch_size = min(cfg.batch_size, effective_pages)
        total_batches = (effective_pages + batch_size - 1) // batch_size
        state_file = vol_dir / "state.json"
        start_batch = 0
        if resume and state_file.exists():
            start_batch = int(json.loads(state_file.read_text()).get("last_batch", -1)) + 1

        all_edges: List[Dict[str, Any]] = []
        merged_index: Dict[str, str] = {}
        seen_hashes: Set[str] = set()
        agg_reports: List[Dict[str, Any]] = []

        for batch_idx in range(start_batch, total_batches):
            batch_start = start_page + batch_idx * batch_size
            end_page = min(start_page + (batch_idx + 1) * batch_size - 1, start_page + effective_pages - 1)
            if verbose:
                print(f"  v2 batch {batch_idx + 1}/{total_batches}: pages {batch_start}-{end_page}", flush=True)

            chunks, clause_index, edges, report = self.run_batch(
                pdf_path,
                (batch_start, end_page),
                no_ocr=no_ocr,
                seen_hashes=seen_hashes,
            )
            merged_index.update(clause_index)
            all_edges.extend(edges)
            agg_reports.append(report)

            for c in chunks:
                p = chunks_dir / f"{c.chunk_id}.json"
                p.write_text(c.model_dump_json(indent=2), encoding="utf-8")

            state_file.write_text(
                json.dumps({"last_batch": batch_idx, "source": pdf_path.name}, indent=2),
                encoding="utf-8",
            )

        (vol_dir / "index.json").write_text(
            json.dumps(merged_index, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (vol_dir / "cross_refs.json").write_text(
            json.dumps(all_edges, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        merged_report = {
            "batches": agg_reports,
            "summary": {
                "total_edges": len(all_edges),
                "clauses_indexed": len(merged_index),
            },
        }
        (vol_dir / "quality_report.json").write_text(
            json.dumps(merged_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return vol_dir


def _progress_poller(done: threading.Event, t0: float, label: str, verbose: bool) -> None:
    if not verbose:
        return
    while not done.wait(timeout=60):
        elapsed = (time.perf_counter() - t0) / 60.0
        print(f"  ... {label} ... ({elapsed:.0f} min elapsed)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid PDF pipeline v2 orchestrator")
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="Output root (default data/parsed_v2)")
    parser.add_argument("--pages", type=str, default=None, help="Inclusive range e.g. 1-5 or 50-55")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-pages", type=int, default=None)
    parser.add_argument("--skip-cover", action="store_true")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    cfg = PipelineConfig.from_env()
    if args.output:
        cfg.output_dir = args.output

    orch = PipelineOrchestrator(cfg)

    if args.pages:
        a, b = args.pages.split("-", 1)
        pr = (int(a), int(b))
        done = threading.Event()
        t0 = time.perf_counter()
        th = threading.Thread(
            target=_progress_poller,
            args=(done, t0, f"pages {pr[0]}-{pr[1]}", args.verbose),
            daemon=True,
        )
        th.start()
        chunks, idx, edges, report = orch.run_batch(args.pdf, pr, no_ocr=args.no_ocr)
        done.set()
        th.join(timeout=1)
        out = cfg.output_dir / args.pdf.stem
        (out / "chunks").mkdir(parents=True, exist_ok=True)
        for c in chunks:
            (out / "chunks" / f"{c.chunk_id}.json").write_text(
                c.model_dump_json(indent=2), encoding="utf-8"
            )
        (out / "index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")
        (out / "cross_refs.json").write_text(json.dumps(edges, indent=2), encoding="utf-8")
        (out / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote sample output to {out}", flush=True)
        return

    vol = orch.run_volume(
        args.pdf,
        args.output,
        resume=args.resume,
        num_pages=args.num_pages,
        skip_cover=args.skip_cover,
        no_ocr=args.no_ocr,
        verbose=args.verbose,
    )
    print(f"Pipeline v2 complete: {vol}", flush=True)


if __name__ == "__main__":
    main()
