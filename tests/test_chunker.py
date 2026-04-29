"""Tests for v2 chunker."""

from scripts.pipeline.chunker import build_chunks_from_docling_dict


def test_chunker_builds_parent_child():
    data = {
        "name": "nbc2016vol1",
        "texts": [
            {
                "label": "section_header",
                "level": 1,
                "text": "PART 3 — FIRE SAFETY",
                "prov": [{"page_no": 10}],
            },
            {
                "label": "section_header",
                "level": 2,
                "text": "Section 4 Means of egress",
                "prov": [{"page_no": 10}],
            },
            {
                "label": "text",
                "level": 3,
                "text": "4.2.3) Minimum corridor width shall be 1.5 m for institutional buildings.",
                "prov": [{"page_no": 10}],
            },
            {
                "label": "text",
                "level": 3,
                "text": "Additional paragraph with enough characters to satisfy minimum length for inclusion in the chunker pipeline test suite here.",
                "prov": [{"page_no": 10}],
            },
        ],
    }
    chunks, index = build_chunks_from_docling_dict(data, doc_slug="nbc2016vol1", volume=1)
    assert index
    parents = [c for c in chunks if c.role.value == "parent"]
    assert parents
    assert any("cl4_2_3" in c.chunk_id or "cl4_2_3" in c.chunk_id.replace("__", "_") for c in chunks)
