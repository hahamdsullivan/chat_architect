"""Tests for cross-reference resolver."""

from scripts.pipeline.cross_ref_resolver import (
    cross_refs_to_models,
    detect_cycles,
    extract_enriched,
    resolve_chunk_cross_references,
)
from scripts.pipeline.schema import ChunkDocument, ChunkRole, ChunkType, HierarchyInfo, LocationInfo


def test_extract_enriched_annex():
    t = "See Annex C for details and Table 12.4 and Fig. 3.1"
    d = extract_enriched(t)
    assert "12.4" in d["tables"] or any("12" in x for x in d["tables"])


def test_resolve_clause_refs():
    c1 = ChunkDocument(
        chunk_id="doc_cl1_parent_0",
        chunk_type=ChunkType.TEXT,
        role=ChunkRole.PARENT,
        text="See clause 4.2.3 for more.",
        hierarchy=HierarchyInfo(clause_number="1.1"),
        location=LocationInfo(page_number=1),
        cross_references=cross_refs_to_models("See clause 4.2.3 for more."),
    )
    c2 = ChunkDocument(
        chunk_id="doc_cl4_2_3_parent_0",
        chunk_type=ChunkType.TEXT,
        role=ChunkRole.PARENT,
        text="Target clause text here with enough length.",
        hierarchy=HierarchyInfo(clause_number="4.2.3"),
        location=LocationInfo(page_number=2),
        cross_references=[],
    )
    idx = {"4.2.3": "doc_cl4_2_3_parent_0"}
    out, edges = resolve_chunk_cross_references([c1, c2], idx)
    assert edges
    assert any(e["resolved"] for e in edges)


def test_detect_cycles_2cycle():
    edges = [
        {"source_chunk_id": "a", "target_chunk_id": "b", "resolved": True},
        {"source_chunk_id": "b", "target_chunk_id": "a", "resolved": True},
    ]
    cyc = detect_cycles(edges)
    assert cyc
