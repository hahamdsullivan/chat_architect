"""
Clause-aware hierarchical chunking with deterministic IDs and parent/child links.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from scripts.pipeline.config import PipelineConfig
from scripts.pipeline.cross_ref_resolver import cross_refs_to_models
from scripts.pipeline.schema import (
    ChunkDocument,
    ChunkRole,
    ChunkType,
    HierarchyInfo,
    LocationInfo,
    QualityMetrics,
)
from scripts.pipeline.text_extractor import normalize_text


class _HierarchyState:
    SECTION_HEADERS = ["section_header", "subsection_header"]
    PART_PATTERN = re.compile(r"PART\s+(\d+)\s*[—–-]?\s*(.+)", re.IGNORECASE)
    SECTION_PATTERN = re.compile(r"Section\s+(\d+)\s*[—–-]?\s*(.+)", re.IGNORECASE)
    SUB_SECTION_PATTERN = re.compile(r"(\d+\.\d+(?:\.\d+)*)\s*[).:]\s*(.+)", re.IGNORECASE)
    CLAUSE_PATTERN = re.compile(r"(\d+(?:\.\d+)*)\s*[).,:\-]\s*(.+)", re.IGNORECASE)
    ALPHA_CLAUSE_PATTERN = re.compile(r"(\d+(?:\.\d+)*)([a-z])\s*[-–—]\s*(.+)", re.IGNORECASE)

    def __init__(self):
        self.part = "Part 1"
        self.part_num = 1
        self.section = "Section 1"
        self.section_num = 1
        self.clause_number = "0.0"
        self.clause_title = ""

    def update_from_text(self, text: str, label: str, level: int) -> None:
        t = text.strip()
        pm = self.PART_PATTERN.search(t)
        if pm:
            self.part_num = int(pm.group(1))
            self.part = t.strip()
            return
        sm = self.SECTION_PATTERN.search(t)
        if sm:
            self.section_num = int(sm.group(1))
            self.section = t.strip()
            return
        am = self.ALPHA_CLAUSE_PATTERN.search(t)
        if am:
            self.clause_number = am.group(1) + am.group(2)
            self.clause_title = am.group(3).strip()
            return
        sub = self.SUB_SECTION_PATTERN.search(t)
        if sub:
            self.clause_number = sub.group(1)
            self.clause_title = sub.group(2).strip()
            return
        cm = self.CLAUSE_PATTERN.search(t)
        if cm and (label in self.SECTION_HEADERS or level >= 2):
            self.clause_number = cm.group(1)
            self.clause_title = cm.group(2).strip()


def _doc_slug(name: str) -> str:
    s = re.sub(r"[^\w]+", "_", (name or "doc").lower()).strip("_")
    return s[:80] or "doc"


def _clause_token_safe(clause: str) -> str:
    return re.sub(r"[^\w.]+", "_", clause).replace(".", "_")


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _split_paragraphs(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) <= 1 and "\n" in text:
        parts = [p.strip() for p in text.split("\n") if p.strip()]
    return parts


def _split_with_overlap(paragraphs: List[str], max_tokens: int, overlap_tokens: int) -> List[str]:
    chunks: List[str] = []
    buf: List[str] = []
    buf_tokens = 0
    overlap_chars = max(0, overlap_tokens * 4)

    for para in paragraphs:
        pt = _estimate_tokens(para)
        if buf_tokens + pt <= max_tokens:
            buf.append(para)
            buf_tokens += pt
            continue
        if buf:
            chunks.append("\n\n".join(buf))
        if overlap_chars > 0 and buf:
            joined = "\n\n".join(buf)
            tail = joined[-overlap_chars:].lstrip()
            buf = [tail, para] if tail else [para]
            buf_tokens = _estimate_tokens("\n\n".join(buf))
        else:
            buf = [para]
            buf_tokens = pt
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _should_skip_item(label: str, text: str) -> bool:
    if len(text.strip()) < 25:
        return True
    noise = (
        "supplied by",
        "booksupplybureau",
        "under the license",
        "printed at",
        "published by",
        "manak bhavan",
    )
    low = text.strip()[:40].lower()
    if any(low.startswith(p) for p in noise):
        return True
    if label in ("page_header", "page_footer"):
        return True
    return False


def build_chunks_from_docling_dict(
    data: Dict[str, Any],
    *,
    config: Optional[PipelineConfig] = None,
    doc_slug: Optional[str] = None,
    volume: int = 1,
) -> Tuple[List[ChunkDocument], Dict[str, str]]:
    cfg = config or PipelineConfig()
    doc_name = data.get("name") or "document"
    slug = doc_slug or _doc_slug(str(doc_name))
    texts = data.get("texts") or []
    state = _HierarchyState()

    records: List[Dict[str, Any]] = []
    for item in texts:
        label = str(item.get("label", "text") or "text")
        raw = item.get("text") or ""
        text = normalize_text(raw, strip_hindi=True, label=label)
        if not text or _should_skip_item(label, text):
            continue
        level = int(item.get("level") or 0)
        state.update_from_text(text, label, level)
        prov = item.get("prov") or []
        page = int(prov[0].get("page_no", 0)) if prov else 0
        records.append(
            {
                "text": text,
                "label": label,
                "page": page,
                "part": state.part,
                "part_num": state.part_num,
                "section": state.section,
                "section_num": state.section_num,
                "clause_number": state.clause_number,
                "clause_title": state.clause_title,
                "cross": cross_refs_to_models(text),
            }
        )

    clause_blocks: Dict[str, List[Dict[str, Any]]] = {}
    order_keys: List[str] = []
    for rec in records:
        c = rec["clause_number"]
        if c not in clause_blocks:
            clause_blocks[c] = []
            order_keys.append(c)
        clause_blocks[c].append(rec)

    index: Dict[str, str] = {}
    chunks: List[ChunkDocument] = []

    for clause in order_keys:
        blocks = clause_blocks.get(clause) or []
        if not blocks:
            continue
        merged = "\n\n".join(b["text"] for b in blocks)
        first, last = blocks[0], blocks[-1]
        hier = HierarchyInfo(
            document_id=slug,
            document_name=str(doc_name),
            volume=volume,
            part=last["part"],
            section=last["section"],
            clause_number=clause,
            clause_title=last.get("clause_title") or "",
            depth=2,
        )
        loc = LocationInfo(page_number=int(first["page"]))
        parent_tokens = _estimate_tokens(merged)
        pn, sn = int(last["part_num"]), int(last["section_num"])
        parent_id = f"{slug}_p{pn}_s{sn}_cl{_clause_token_safe(clause)}_parent_0"
        index[clause] = parent_id

        parent_chunk = ChunkDocument(
            chunk_id=parent_id,
            chunk_type=ChunkType.TEXT,
            role=ChunkRole.PARENT,
            parent_chunk_id=None,
            text=merged[: cfg.parent_max_tokens * 4],
            hierarchy=hier,
            location=loc,
            cross_references=cross_refs_to_models(merged),
            quality=QualityMetrics(
                text_confidence=0.95,
                extraction_method="docling_v2",
            ),
            token_estimate=min(parent_tokens, cfg.parent_max_tokens),
        )
        chunks.append(parent_chunk)

        if parent_tokens <= cfg.child_max_tokens:
            cid = f"{slug}_p{pn}_s{sn}_cl{_clause_token_safe(clause)}_child_0"
            chunks.append(
                ChunkDocument(
                    chunk_id=cid,
                    chunk_type=ChunkType.TEXT,
                    role=ChunkRole.CHILD,
                    parent_chunk_id=parent_id,
                    text=merged,
                    hierarchy=hier,
                    location=loc,
                    cross_references=cross_refs_to_models(merged),
                    quality=QualityMetrics(text_confidence=0.95, extraction_method="docling_v2"),
                    token_estimate=parent_tokens,
                )
            )
            continue

        paras = _split_paragraphs(merged)
        subchunks = _split_with_overlap(paras, cfg.child_max_tokens, cfg.overlap_tokens)
        for i, sc in enumerate(subchunks):
            cid = f"{slug}_p{pn}_s{sn}_cl{_clause_token_safe(clause)}_child_{i}"
            chunks.append(
                ChunkDocument(
                    chunk_id=cid,
                    chunk_type=ChunkType.TEXT,
                    role=ChunkRole.CHILD,
                    parent_chunk_id=parent_id,
                    text=sc,
                    hierarchy=hier,
                    location=loc,
                    cross_references=cross_refs_to_models(sc),
                    quality=QualityMetrics(text_confidence=0.92, extraction_method="docling_v2"),
                    token_estimate=_estimate_tokens(sc),
                )
            )

    return chunks, index
