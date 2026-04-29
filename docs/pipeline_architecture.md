# Hybrid PDF Pipeline v2

Modular parsing pipeline under `scripts/pipeline/`, orchestrated by `PipelineOrchestrator`. Legacy Docling-only export remains as **v1** (`data/parsed_docs/`); v2 writes **Pydantic-validated** chunks to `data/parsed_v2/<pdf_stem>/`.

## Flow

```mermaid
flowchart TD
    pdf[PDF] --> layout[LayoutAnalyzer_Docling]
    layout --> norm[TextNormalizer]
    layout --> tables[TableExtractor]
    layout --> images[ImageExtractor]
    layout --> formulas[FormulaExtractor]
    norm --> chunker[Chunker]
    tables --> chunker
    images --> chunker
    formulas --> chunker
    chunker --> xref[CrossRefResolver]
    xref --> quality[QualityValidator]
    quality --> out[parsed_v2_JSON]
    out --> ingest[Ingest_Qdrant_Neo4j]
```

## CLI

| Command | Purpose |
|--------|---------|
| `python scripts/docling_parse_pipeline.py --pipeline v2 [--pdf X.pdf]` | Run full v2 pipeline into `data/parsed_v2/` |
| `python -m scripts.pipeline.orchestrator --pdf data/nbc2016vol1.pdf --pages 1-5` | Single range sample |
| `python -m scripts.pipeline.quality_validator --input data/parsed_v2/nbc2016vol1 --pages 100` | Aggregate quality report |

## Configuration

`PipelineConfig` (`scripts/pipeline/config.py`) and environment overrides:

| Env | Effect |
|-----|--------|
| `PIPELINE_TARGET_DPI` | Docling `images_scale` derived for target DPI (default 300) |
| `PIPELINE_FORCE_FULL_PAGE_OCR` | Force full-page OCR when `true` |
| `MARKER_USE_LLM` | Enable litellm post-correction for formulas |
| `MARKER_LLM_MODEL` | e.g. `gemma4:31b-cloud` |
| `MARKER_LLM_BASE_URL` / `MARKER_LLM_API_KEY` | Cloud LLM endpoint |
| `MARKER_RUN_CONVERT` | When `true`, run full Marker `convert_single_pdf` (heavy GPU) |

Neo4j (ingestion): `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`.

## Output layout

```
data/parsed_v2/<stem>/
  chunks/<chunk_id>.json
  index.json              # clause_number -> parent chunk id
  cross_refs.json         # resolved REFERENCES edges
  quality_report.json
```

## Ingestion v2

```bash
python scripts/ingest.py --schema v2 --parsed-v2-dir data/parsed_v2/nbc2016vol1
```

## Troubleshooting

- **GPU OOM**: reduce `--batch-size` or use `--device cpu` on `docling_parse_pipeline.py`.
- **Marker / Texify**: optional; formulas still work via regex + optional litellm.
- **Neo4j connection refused**: start Neo4j (`docker compose up neo4j`) before v2 ingest.
