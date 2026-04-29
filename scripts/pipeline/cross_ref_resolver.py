"""
Two-pass cross-reference extraction and resolution to chunk IDs; Neo4j edge list export.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from scripts.pipeline.reference_patterns import ReferencePatternExtractor
from scripts.pipeline.schema import ChunkDocument, CrossReference


ANNEX_PATTERN = re.compile(r"(?i)Annex\s+([A-Z0-9]+)")
STANDARD_PATTERN = re.compile(r"(?i)(?:IS|IEC|ASTM)\s*[:\s]?\s*(\d+[\w./-]*)")


def extract_enriched(text: str) -> Dict[str, List[str]]:
    base = ReferencePatternExtractor.extract_all(text)
    base["annexes"] = ANNEX_PATTERN.findall(text)
    base["standards"] = STANDARD_PATTERN.findall(text)
    return base


def cross_refs_to_models(text: str) -> List[CrossReference]:
    data = extract_enriched(text)
    out: List[CrossReference] = []
    for c in data.get("clauses", [])[:40]:
        out.append(CrossReference(ref_type="clause", ref_text=str(c), resolved=False))
    for t in data.get("tables", [])[:20]:
        out.append(CrossReference(ref_type="table", ref_text=str(t), resolved=False))
    for f in data.get("figures", [])[:20]:
        out.append(CrossReference(ref_type="figure", ref_text=str(f), resolved=False))
    for p in data.get("parts", [])[:10]:
        out.append(CrossReference(ref_type="part", ref_text=str(p), resolved=False))
    return out


def resolve_chunk_cross_references(
    chunks: List[ChunkDocument],
    clause_to_chunk_id: Dict[str, str],
) -> Tuple[List[ChunkDocument], List[Dict[str, Any]]]:
    """
    Resolve targets using clause_number string match -> parent chunk id.
    Returns updated chunks and flat edge list for Neo4j.
    """
    # Normalize index: strip trailing alpha for numeric match
    norm_index: Dict[str, str] = {}
    for k, v in clause_to_chunk_id.items():
        norm_index[k] = v
        base = re.sub(r"([a-z])$", "", k)
        if base not in norm_index:
            norm_index[base] = v

    edges: List[Dict[str, Any]] = []

    def _target_clause(ref_text: str) -> Optional[str]:
        rt = ref_text.strip()
        if rt in norm_index:
            return rt
        base = re.sub(r"([a-z])$", "", rt)
        if base in norm_index:
            return base
        return None

    for chunk in chunks:
        new_refs: List[CrossReference] = []
        for ref in chunk.cross_references:
            if ref.ref_type != "clause":
                new_refs.append(ref)
                continue
            tgt_clause = _target_clause(ref.ref_text)
            if tgt_clause:
                tid = norm_index.get(tgt_clause) or norm_index.get(ref.ref_text)
                if tid:
                    new_refs.append(
                        CrossReference(
                            ref_type=ref.ref_type,
                            ref_text=ref.ref_text,
                            target_clause_id=tgt_clause,
                            target_chunk_id=tid,
                            resolved=True,
                        )
                    )
                    edges.append(
                        {
                            "source_chunk_id": chunk.chunk_id,
                            "target_chunk_id": tid,
                            "ref_type": ref.ref_type,
                            "ref_text": ref.ref_text,
                            "resolved": True,
                        }
                    )
                    continue
            new_refs.append(ref)
        chunk.cross_references = new_refs

    return chunks, edges


def detect_cycles(edges: List[Dict[str, Any]]) -> List[List[str]]:
    """Report 2-cycles A->B and B->A on resolved edges."""
    pairs: Set[Tuple[str, str]] = set()
    cycles: List[List[str]] = []
    for e in edges:
        if not e.get("resolved"):
            continue
        s, t = e["source_chunk_id"], e["target_chunk_id"]
        if (t, s) in pairs:
            cycles.append([s, t, s])
        pairs.add((s, t))
    return cycles
