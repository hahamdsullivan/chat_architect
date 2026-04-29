# NBC 2016 RAG System - Schema Documentation

## 1. Data Model Overview

The system uses **dual-storage architecture**:
- **Qdrant** (Vector DB): Semantic search, hybrid retrieval, chunks + embeddings
- **Neo4j** (Graph DB): Cross-reference traversal, clause relationships

## 2. Document Hierarchy (from Docling JSON)

```
Document
├── Part (e.g., "Part 3 - Development Control Rules")
│   └── Section (e.g., "Section 1 - Planning")
│       └── Subsection
│           └── Clause (e.g., "3.1.1 - Building Height")
│               └── Content Block (text, table, image, formula)
```

## 3. Qdrant Collection Schema

### Collection: `nbc_chunks`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique chunk ID (e.g., `vol1_part3_sec1_3.1.1`) |
| `vector_dense` | dense float[1024] | BGE-M3 dense embedding |
| `vector_sparse` | sparse | BGE-M3 sparse/BM25 weights |
| `text` | string | Chunk content |
| `chunk_type` | enum | `text`, `table`, `image`, `formula` |
| `parent_id` | string | Parent chunk ID for auto-merging |
| `metadata` | object | See below |

### Metadata Object

```json
{
  "document_name": "nbc2016vol1",
  "volume": 1,
  "part": "Part 3",
  "section": "Section 1",
  "clause_number": "3.1.1",
  "clause_title": "Building Height",
  "page_number": 45,
  "chunk_type": "text",
  "has_image": false,
  "image_path": null,
  "has_table": false,
  "table_markdown": null,
  "has_formula": false,
  "formula_latex": null,
  "cross_references": ["3.1.2", "Table 5", "Fig. 2"],
  "document_tags": ["fire_safety", "residential"],
  "content_layer": "body"
}
```

## 4. Neo4j Graph Schema

### Nodes

| Label | Properties |
|-------|------------|
| `:Chunk` | `id`, `text`, `clause_number`, `part`, `section`, `chunk_type` |
| `:Clause` | `clause_number`, `title`, `part`, `section` |
| `:Section` | `section_id`, `title`, `part` |
| `:Part` | `part_id`, `title` |
| `:Document` | `name`, `volume` |

### Relationships

| Type | Direction | Description |
|------|-----------|-------------|
| `:CONTAINS` | (Part)->(Section) | Section belongs to Part |
| `:CONTAINS` | (Section)->(Clause) | Clause belongs to Section |
| `:CONTAINS` | (Clause)->(Chunk) | Chunk belongs to Clause |
| `:REFERENCES` | (Chunk)->(Chunk) | Resolved cross-reference (v2 uses target chunk id) |
| `:PARENT_OF` | (ParentChunk)->(ChildChunk) | Hierarchical chunk relation |

### Cross-Reference Patterns (NBC-specific)

```
Regex: (?:Clause|Section|Table|Figure|Fig\.?)\s*(\d+(?:\.\d+)*)
Examples:
  - "per Clause 4.2.1" -> references clause 4.2.1
  - "see Table 5 in Section 3.1" -> references Table 5
  - "Figure 2.3" -> references figure 2.3
```

## 5. Ingestion Pipeline Data Flow

```
JSON (Docling)
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 1. Hierarchy Extraction                                 │
│    - Parse Part/Section/Clause from structure          │
│    - Extract page numbers from prov                    │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 2. Chunking Strategy                                    │
│    - Parent chunks: Full clause/section text           │
│    - Child chunks: Paragraphs, tables, images          │
│    - Link via parent_id                                 │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 3. Cross-Reference Extraction                           │
│    - Regex match for "Clause X.Y.Z" patterns           │
│    - Build edges for Neo4j                              │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 4. Image Processing (if multimodal enabled)            │
│    - Extract images from JSON pictures                  │
│    - VLM generates text description                     │
│    - Store image_path in metadata                       │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 5. Embedding Generation                                 │
│    - bge-m3: dense + sparse vectors                    │
│    - Separate vectors for tables/images                 │
└─────────────────────────────────────────────────────────┘
    │
    ▼
    ├─► Qdrant (vectors + metadata)
    └─► Neo4j (nodes + edges)
```

## 6. Query Pipeline Data Flow

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 1. Query Pre-processing                                 │
│    - Detect if querying clause number (exact match)    │
│    - Extract intent (formula, table, image)            │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 2. Hybrid Search (Qdrant)                               │
│    - Dense: Semantic similarity (bge-m3)                │
│    - Sparse: BM25 keyword matching                     │
│    - Fuse: RRF (Reciprocal Rank Fusion)                │
│    - Top-K: 50 candidates                               │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 3. Graph Expansion (Neo4j)                             │
│    - For each retrieved chunk:                         │
│    - Query REFERENCES edges                            │
│    - Fetch 1-hop referenced chunks                      │
│    - Add to context pool                                │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 4. Reranking                                            │
│    - Cross-encoder: bge-reranker-v2-m3                │
│    - Re-score Top-50 → Top-10                          │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 5. Parent Context Fetch                                 │
│    - For each Top-10: fetch parent chunk              │
│    - Preserve surrounding context                       │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 6. Context Assembly                                     │
│    - Main chunks: Top-10 with parent context           │
│    - Reference chunks: 1-hop cross-references          │
│    - Format for LLM prompt                             │
└─────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│ 7. Generation                                           │
│    - Multimodal LLM (if images in context)             │
│    - Include citations (clause, page)                  │
└─────────────────────────────────────────────────────────┘
    │
    ▼
Answer + Citations
```

## 7. Key Configuration Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `CHILD_CHUNK_SIZE` | 150-200 words | Semantic retrieval units |
| `PARENT_CHUNK_SIZE` | 1000-1500 words | Full clause/section |
| `HYBRID_TOP_K` | 50 | Candidates before reranking |
| `RERANK_TOP_K` | 10 | Final chunks for LLM |
| `GRAPH_HOP_LIMIT` | 1 | Cross-reference depth |
| `EMBEDDING_MODEL` | BAAI/bge-m3 | Dense + sparse |
| `RERANKER_MODEL` | BAAI/bge-reranker-v2-m3 | Cross-encoder |

## 8. Citation Format

Generated answers include source metadata:

```json
{
  "answer": "...",
  "citations": [
    {
      "clause": "3.1.1",
      "part": "Part 3",
      "section": "Section 1",
      "page": 45,
      "chunk_id": "vol1_part3_sec1_3.1.1_child_2",
      "type": "text"
    },
    {
      "clause": "3.1.2",
      "part": "Part 3",
      "section": "Section 1", 
      "page": 47,
      "type": "reference"
    }
  ]
}
```

## 9. Parsed v2 chunk schema (`data/parsed_v2/`)

Each `chunks/*.json` file is a **ChunkDocument** (Pydantic, `scripts/pipeline/schema.py`):

| Field | Description |
|-------|-------------|
| `chunk_id` | Deterministic id, e.g. `{doc}_p{part}_s{section}_cl{clause}_{parent\|child}_{idx}` |
| `chunk_type` | `text`, `table`, `image`, `formula` |
| `role` | `parent`, `child`, `table`, `image`, `formula` |
| `parent_chunk_id` | Link for hierarchy / tables / figures |
| `hierarchy` | `document_name`, `volume`, `part`, `section`, `clause_number`, `clause_title` |
| `location` | `page_number`, optional `bbox` |
| `table` / `figure` / `formula` | Structured payloads when applicable |
| `cross_references` | `{ref_type, ref_text, target_chunk_id, resolved}` |
| `quality` | `text_confidence`, `extraction_method`, `validation_flags` |
| `has_footnote` / `footnote_text` | Footnote capture |

**Qdrant metadata** (after ingest) adds: `confidence_score`, `extraction_method`, `has_footnote`, `footnote_text` on the existing payload.

**Neo4j (v2 ingest)** builds:

- `(Document)-[:HAS_PART]->(Part)-[:HAS_SECTION]->(Section)-[:HAS_CLAUSE]->(Clause)-[:CONTAINS]->(Chunk)`
- `(Chunk)-[:PARENT_OF]->(Chunk)` when `parent_chunk_id` is set
- `(Chunk)-[:REFERENCES]->(Chunk)` from `cross_refs.json` resolved edges

See [pipeline_architecture.md](pipeline_architecture.md) for stage details and env vars.