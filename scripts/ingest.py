"""
NBC 2016 RAG System - Ingestion Pipeline

Ingests Docling JSON batches into Qdrant + Neo4j.
Integrates image/table processing with chunking.

v2: set IngestionConfig.schema_version='v2' and parsed_v2_dir to a volume folder
    produced by scripts.pipeline.orchestrator (data/parsed_v2/<stem>/).
"""

import gc
import hashlib
import json
import logging
import os
import re
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Iterator

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tqdm import tqdm

from scripts.retrieval_pipeline import (
    NBCRetrievalPipeline,
    NBCReferenceExtractor,
    NBCChunker,
    ChunkMetadata,
    ChunkType,
)
from scripts.image_table_processor import NBCImageTableProcessor
from scripts.pipeline.schema import ChunkDocument

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class IngestionConfig:
    batch_dir: Path
    output_images_dir: Path = Path("data/images")
    qdrant_url: str = "http://localhost:6333"
    neo4j_uri: str = field(default_factory=lambda: os.environ.get("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = field(default_factory=lambda: os.environ.get("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: os.environ.get("NEO4J_PASSWORD", "password"))
    collection_name: str = "nbc_chunks"
    embedding_model: str = "BAAI/bge-m3"
    vlm_model: Optional[str] = None
    child_chunk_max_words: int = 200
    parent_chunk_max_words: int = 1500
    max_workers: int = 4
    flush_interval: int = 5
    schema_version: str = "v1"
    parsed_v2_dir: Optional[Path] = None


@dataclass
class ProcessedChunk:
    chunk_id: str
    text: str
    parent_id: Optional[str]
    metadata: ChunkMetadata


def chunk_document_v2_to_processed(chunk: ChunkDocument) -> ProcessedChunk:
    """Map Pydantic v2 chunk JSON to legacy ProcessedChunk for Qdrant indexing."""
    h = chunk.hierarchy
    ct = ChunkType(chunk.chunk_type.value)
    md = ChunkMetadata(
        document_name=h.document_name,
        volume=h.volume,
        part=h.part,
        section=h.section,
        clause_number=h.clause_number,
        clause_title=h.clause_title,
        page_number=chunk.location.page_number,
        chunk_type=ct,
        parent_id=chunk.parent_chunk_id,
        has_image=chunk.figure is not None,
        image_path=chunk.figure.image_path if chunk.figure else None,
        figure_number=chunk.figure.figure_number if chunk.figure else None,
        has_table=chunk.table is not None,
        table_markdown=chunk.table.markdown if chunk.table else None,
        table_number=chunk.table.table_number if chunk.table else None,
        has_formula=chunk.formula is not None,
        formula_latex=chunk.formula.latex if chunk.formula else None,
        cross_references=[x.ref_text for x in chunk.cross_references],
        document_tags=[],
        confidence_score=float(chunk.quality.text_confidence),
        extraction_method=str(chunk.quality.extraction_method),
        has_footnote=bool(chunk.has_footnote),
        footnote_text=chunk.footnote_text,
    )
    return ProcessedChunk(
        chunk_id=chunk.chunk_id,
        text=chunk.text,
        parent_id=chunk.parent_chunk_id,
        metadata=md,
    )


def _write_neo4j_for_chunks(driver, chunks: List[ProcessedChunk]) -> None:
    """MERGE Document → Part → Section → Clause → Chunk and PARENT_OF edges."""

    def write_tx(tx, c: ProcessedChunk) -> None:
        m = c.metadata
        doc_id = f"{m.document_name}"
        part_id = f"{doc_id}::{m.part}"
        section_id = f"{doc_id}::{m.section}"
        clause_id = f"{doc_id}::{m.clause_number}"
        tx.run(
            """
            MERGE (d:Document {id: $doc_id})
            ON CREATE SET d.name = $doc_name, d.volume = $vol
            MERGE (p:Part {id: $part_id})
            SET p.title = $part_title
            MERGE (d)-[:HAS_PART]->(p)
            MERGE (s:Section {id: $section_id})
            SET s.title = $section_title
            MERGE (p)-[:HAS_SECTION]->(s)
            MERGE (cl:Clause {id: $clause_id})
            SET cl.number = $clause_number, cl.title = $clause_title
            MERGE (s)-[:HAS_CLAUSE]->(cl)
            MERGE (ch:Chunk {id: $chunk_id})
            SET ch.text = $text, ch.chunk_type = $ctype, ch.page = $page, ch.document = $doc_name
            MERGE (cl)-[:CONTAINS]->(ch)
            """,
            doc_id=doc_id,
            doc_name=m.document_name,
            vol=int(m.volume),
            part_id=part_id,
            part_title=m.part,
            section_id=section_id,
            section_title=m.section,
            clause_id=clause_id,
            clause_number=m.clause_number,
            clause_title=m.clause_title or "",
            chunk_id=c.chunk_id,
            text=c.text[:8000],
            ctype=m.chunk_type.value,
            page=int(m.page_number),
        )
        if c.parent_id:
            tx.run(
                """
                MERGE (parent:Chunk {id: $pid})
                MERGE (child:Chunk {id: $cid})
                MERGE (parent)-[:PARENT_OF]->(child)
                """,
                pid=c.parent_id,
                cid=c.chunk_id,
            )

    with driver.session() as session:
        for c in chunks:
            session.execute_write(write_tx, c)


def _write_neo4j_references(driver, edges: List[Dict[str, Any]]) -> None:
    def ref_tx(tx, src: str, tgt: str) -> None:
        tx.run(
            """
            MERGE (a:Chunk {id: $src})
            MERGE (b:Chunk {id: $tgt})
            MERGE (a)-[:REFERENCES]->(b)
            """,
            src=src,
            tgt=tgt,
        )

    with driver.session() as session:
        for e in edges:
            if not e.get("resolved"):
                continue
            session.execute_write(ref_tx, e["source_chunk_id"], e["target_chunk_id"])


@dataclass
class IngestionStats:
    documents_processed: int = 0
    chunks_created: int = 0
    tables_processed: int = 0
    images_processed: int = 0
    formulas_processed: int = 0
    cross_refs_extracted: int = 0
    errors: List[str] = field(default_factory=list)


class NBCHierarchyParser:
    """Parse NBC document hierarchy from Docling JSON."""

    SECTION_HEADERS = ["section_header", "subsection_header"]
    TEXT_LABELS = ["text", "paragraph", "formula", "equation"]
    FURNITURE_LABELS = ["page_header", "page_footer", "footnote"]

    PART_PATTERN = re.compile(r"PART\s+(\d+)\s*[—–-]?\s*(.+)", re.IGNORECASE)
    SECTION_PATTERN = re.compile(r"Section\s+(\d+)\s*[—–-]?\s*(.+)", re.IGNORECASE)
    SUB_SECTION_PATTERN = re.compile(
        r"(\d+\.\d+(?:\.\d+)*)\s*[).:]\s*(.+)", re.IGNORECASE
    )
    CLAUSE_PATTERN = re.compile(r"(\d+(?:\.\d+)*)\s*[).,:\-]\s*(.+)", re.IGNORECASE)
    ALPHA_CLAUSE_PATTERN = re.compile(
        r"(\d+(?:\.\d+)*)([a-z])\s*[-–—]\s*(.+)", re.IGNORECASE
    )
    FORMULA_EXCLUDE_PATTERNS = [
        r"^[\s\d\+\-\*/\=\(\)\[\]]+$",
        r"^\d+\s*[\+\-\*/]\s*\d+\s*=?\s*\d*$",
    ]

    @classmethod
    def parse_hierarchy(cls, text_item: Dict) -> Dict[str, str]:
        """Extract hierarchy info from a text item."""
        label = text_item.get("label", "")
        text = text_item.get("text", "")
        level = text_item.get("level", 0)

        result = {
            "type": "content",
            "part": "Unknown",
            "section": "Unknown",
            "clause_number": "0.0",
            "clause_title": "",
        }

        if label in cls.SECTION_HEADERS or level >= 2:
            result["type"] = "header"

            part_match = cls.PART_PATTERN.search(text)
            if part_match:
                result["type"] = "part"
                result["part"] = text.strip()
                return result

            section_match = cls.SECTION_PATTERN.search(text)
            if section_match:
                result["type"] = "section"
                result["section"] = text.strip()
                return result

            alpha_match = cls.ALPHA_CLAUSE_PATTERN.search(text)
            if alpha_match:
                result["type"] = "clause"
                result["clause_number"] = alpha_match.group(1) + alpha_match.group(2)
                result["clause_title"] = alpha_match.group(3).strip()
                return result

            sub_section_match = cls.SUB_SECTION_PATTERN.search(text)
            if sub_section_match:
                result["type"] = "clause"
                result["clause_number"] = sub_section_match.group(1)
                result["clause_title"] = sub_section_match.group(2).strip()
                return result

            clause_match = cls.CLAUSE_PATTERN.search(text)
            if clause_match:
                result["type"] = "clause"
                result["clause_number"] = clause_match.group(1)
                result["clause_title"] = clause_match.group(2).strip()
                return result

            if level >= 3:
                result["type"] = "clause"
                parts = text.split(None, 1)
                if parts and cls._looks_like_clause_number(parts[0]):
                    result["clause_number"] = parts[0]
                    result["clause_title"] = parts[1] if len(parts) > 1 else text

        return result

    @classmethod
    def _looks_like_clause_number(cls, text: str) -> bool:
        """Check if text looks like a valid NBC clause number."""
        pattern = r"^\d+(\.\d+)*([a-z])?$"
        return bool(re.match(pattern, text.strip()))

    @classmethod
    def should_include(cls, text_item: Dict) -> bool:
        """Check if text item should be included in chunks."""
        label = text_item.get("label", "")
        text = text_item.get("text", "")

        if label in cls.FURNITURE_LABELS:
            return False

        text_start = text.strip()[:30].lower()
        noise_prefixes = (
            "supplied by",
            "booksupplybureau",
            "under the license",
            "printed at",
            "published by",
            "manak bhavan",
            "bsi mark",
            "licensee",
            "infocom",
        )
        if any(text_start.startswith(prefix) for prefix in noise_prefixes):
            return False

        if label in ("formula", "equation"):
            if cls._is_mere_equation(text):
                return False

        if len(text.strip()) < 30:
            return False

        return True

    @classmethod
    def _is_mere_equation(cls, text: str) -> bool:
        """Check if formula is just a simple equation without context."""
        text = text.strip()
        for pattern in cls.FORMULA_EXCLUDE_PATTERNS:
            if re.match(pattern, text):
                return True
        return False


class NBCIngestionPipeline:
    """
    Full ingestion pipeline for NBC documents.

    1. Load Docling JSON batches
    2. Process tables, images, formulas
    3. Create hierarchical chunks
    4. Index to Qdrant
    5. Build Neo4j relationships
    """

    def __init__(self, config: IngestionConfig):
        self.config = config
        self.hierarchy_parser = NBCHierarchyParser()
        self.image_processor = NBCImageTableProcessor(
            vlm_model=config.vlm_model,
            output_dir=config.output_images_dir,
        )
        self._stats = IngestionStats()
        self._pipeline: Optional[NBCRetrievalPipeline] = None
        self._processed_images: Dict[str, Any] = {}
        self._processed_tables: Dict[str, Any] = {}

    def _generate_chunk_id(self, doc_name: str, clause: str, index: int) -> str:
        """Generate unique chunk ID."""
        base = f"{doc_name}_{clause}_{index}"
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, base))

    def _load_batches(self) -> Iterator[Path]:
        """Load all batch JSON files from directory."""
        batch_files = sorted(self.config.batch_dir.glob("batch_*.json"))
        for batch_file in batch_files:
            yield batch_file

    def _process_document_batches(self) -> Iterator[Dict[str, Any]]:
        """Process all batches and yield merged documents."""
        for batch_path in self._load_batches():
            try:
                with open(batch_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._stats.documents_processed += 1
                yield data
            except Exception as e:
                logger.error(f"Error loading {batch_path}: {e}")
                self._stats.errors.append(f"Batch load error: {batch_path.name}")

    def _extract_content_blocks(self, doc_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract and organize content blocks from document."""
        blocks = []
        current_hierarchy = {
            "part": "Part 1",
            "section": "Section 1",
            "clause_number": "0.0",
            "clause_title": "",
        }

        texts = doc_data.get("texts", [])
        doc_name = doc_data.get("name", "nbc")

        for text_item in texts:
            hierarchy = self.hierarchy_parser.parse_hierarchy(text_item)

            if hierarchy["type"] == "part":
                current_hierarchy["part"] = hierarchy["part"]
                continue

            if hierarchy["type"] == "section":
                current_hierarchy["section"] = hierarchy["section"]
                continue

            if hierarchy["type"] == "clause":
                current_hierarchy["clause_number"] = hierarchy["clause_number"]
                current_hierarchy["clause_title"] = hierarchy["clause_title"]

            if not self.hierarchy_parser.should_include(text_item):
                continue

            label = text_item.get("label", "text")
            text = text_item.get("text", "")
            prov = text_item.get("prov", [])
            page = prov[0].get("page_no", 0) if prov else 0

            cross_refs = NBCReferenceExtractor.extract_clause_numbers(text)

            block = {
                "text": text,
                "label": label,
                "page": page,
                "part": current_hierarchy["part"],
                "section": current_hierarchy["section"],
                "clause_number": current_hierarchy["clause_number"],
                "clause_title": current_hierarchy["clause_title"],
                "cross_refs": cross_refs,
                "doc_name": doc_name,
            }
            blocks.append(block)

        return blocks

    def _create_chunks_from_blocks(
        self, blocks: List[Dict[str, Any]]
    ) -> List[ProcessedChunk]:
        """Create chunks from content blocks with parent-child relationships."""
        chunks = []
        grouped_by_clause: Dict[str, List[Dict]] = {}

        for block in blocks:
            clause = block["clause_number"]
            if clause not in grouped_by_clause:
                grouped_by_clause[clause] = []
            grouped_by_clause[clause].append(block)

        for clause, clause_blocks in grouped_by_clause.items():
            if not clause_blocks:
                continue

            parent_text = "\n\n".join(b["text"] for b in clause_blocks)
            parent_id = self._generate_chunk_id(clause_blocks[0]["doc_name"], clause, 0)

            first_block = clause_blocks[0]
            parent_metadata = ChunkMetadata(
                document_name=first_block["doc_name"],
                volume=1,
                part=first_block["part"],
                section=first_block["section"],
                clause_number=clause,
                clause_title=first_block["clause_title"],
                page_number=first_block["page"],
                chunk_type=ChunkType.TEXT,
                cross_references=list(
                    set(ref for b in clause_blocks for ref in b["cross_refs"])
                ),
            )

            chunks.append(
                ProcessedChunk(
                    chunk_id=parent_id,
                    text=parent_text[: self.config.parent_chunk_max_words * 6],
                    parent_id=None,
                    metadata=parent_metadata,
                )
            )

            for i, block in enumerate(clause_blocks):
                child_metadata = ChunkMetadata(
                    document_name=block["doc_name"],
                    volume=1,
                    part=block["part"],
                    section=block["section"],
                    clause_number=block["clause_number"],
                    clause_title=block["clause_title"],
                    page_number=block["page"],
                    chunk_type=self._label_to_chunk_type(block["label"]),
                    parent_id=parent_id,
                    cross_references=block["cross_refs"],
                )

                child_id = self._generate_chunk_id(
                    block["doc_name"], block["clause_number"], i + 1
                )

                chunks.append(
                    ProcessedChunk(
                        chunk_id=child_id,
                        text=block["text"],
                        parent_id=parent_id,
                        metadata=child_metadata,
                    )
                )

        return chunks

    def _label_to_chunk_type(self, label: str) -> ChunkType:
        """Map Docling label to ChunkType."""
        mapping = {
            "table": ChunkType.TABLE,
            "formula": ChunkType.FORMULA,
            "equation": ChunkType.FORMULA,
            "picture": ChunkType.IMAGE,
            "figure": ChunkType.IMAGE,
        }
        return mapping.get(label, ChunkType.TEXT)

    def _process_tables(self, doc_data: Dict) -> List[ProcessedChunk]:
        """Process tables from document."""
        table_chunks = []
        doc_name = doc_data.get("name", "nbc")

        for idx, table_data in enumerate(doc_data.get("tables", [])):
            try:
                table_md = self.image_processor.process_table(table_data, idx)
                self._processed_tables[f"{doc_name}_table_{idx}"] = table_md

                prov = table_data.get("prov", [])
                page = prov[0].get("page_no", 0) if prov else 0

                table_metadata = ChunkMetadata(
                    document_name=doc_name,
                    volume=1,
                    part="Unknown",
                    section="Unknown",
                    clause_number=f"T{idx}",
                    clause_title=table_md.caption,
                    page_number=page,
                    chunk_type=ChunkType.TABLE,
                    has_table=True,
                    table_markdown=table_md.markdown,
                    table_number=table_md.table_number,
                )

                chunk_id = str(
                    uuid.uuid5(uuid.NAMESPACE_DNS, f"table_{doc_name}_{idx}")
                )
                table_chunks.append(
                    ProcessedChunk(
                        chunk_id=chunk_id,
                        text=table_md.markdown,
                        parent_id=None,
                        metadata=table_metadata,
                    )
                )

                self._stats.tables_processed += 1

            except Exception as e:
                logger.warning(f"Table processing error: {e}")
                self._stats.errors.append(f"Table error: {e}")

        return table_chunks

    def _process_images(self, doc_data: Dict) -> List[ProcessedChunk]:
        """Process images from document."""
        image_chunks = []
        doc_name = doc_data.get("name", "nbc")

        for idx, picture_data in enumerate(doc_data.get("pictures", [])):
            try:
                img_desc = self.image_processor.process_image(
                    picture_data,
                    idx,
                    doc_name,
                )
                if not img_desc:
                    continue

                self._processed_images[f"{doc_name}_img_{idx}"] = img_desc

                image_metadata = ChunkMetadata(
                    document_name=doc_name,
                    volume=1,
                    part="Unknown",
                    section="Unknown",
                    clause_number=f"F{idx}",
                    clause_title=img_desc.caption[:50],
                    page_number=img_desc.page_number,
                    chunk_type=ChunkType.IMAGE,
                    has_image=True,
                    image_path=img_desc.image_path,
                    figure_number=img_desc.figure_number,
                )

                chunk_id = str(
                    uuid.uuid5(uuid.NAMESPACE_DNS, f"image_{doc_name}_{idx}")
                )
                image_chunks.append(
                    ProcessedChunk(
                        chunk_id=chunk_id,
                        text=img_desc.caption,
                        parent_id=None,
                        metadata=image_metadata,
                    )
                )

                self._stats.images_processed += 1

            except Exception as e:
                logger.warning(f"Image processing error: {e}")
                self._stats.errors.append(f"Image error: {e}")

        return image_chunks

    def _index_to_qdrant(self, chunks: List[ProcessedChunk]):
        """Index chunks to Qdrant via retrieval pipeline."""
        from llama_index.core import VectorStoreIndex, StorageContext
        from llama_index.core.schema import TextNode
        from qdrant_client import QdrantClient

        if not self._pipeline:
            client = QdrantClient(url=self.config.qdrant_url)
            self._pipeline = NBCRetrievalPipeline(
                qdrant_client=client,
                embedding_model=self.config.embedding_model,
                reranker_model=None,  # Do not load reranker during ingestion to save VRAM
            )

        vector_store = self._pipeline._build_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        nodes = []
        for chunk in chunks:
            node_id = str(uuid.uuid4())
            nodes.append(
                TextNode(
                    id_=node_id,
                    text=chunk.text,
                    metadata={**chunk.metadata.to_dict(), "original_chunk_id": chunk.chunk_id},
                )
            )

        logger.info(f"Embedding and inserting {len(nodes)} chunks into Qdrant...")
        VectorStoreIndex(nodes, storage_context=storage_context, show_progress=False)

    def _build_neo4j_graph(
        self,
        chunks: List[ProcessedChunk],
        cross_refs: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Build Neo4j graph: Document→Part→Section→Clause→Chunk, PARENT_OF, REFERENCES."""
        try:
            from neo4j import GraphDatabase
        except ImportError:
            logger.warning("neo4j not installed; skipping graph build")
            return

        for chunk in chunks:
            self._stats.cross_refs_extracted += len(chunk.metadata.cross_references)

        driver = GraphDatabase.driver(
            self.config.neo4j_uri,
            auth=(self.config.neo4j_user, self.config.neo4j_password),
        )
        try:
            _write_neo4j_for_chunks(driver, chunks)
            if cross_refs:
                _write_neo4j_references(driver, cross_refs)
                self._stats.cross_refs_extracted += sum(
                    1 for e in cross_refs if e.get("resolved")
                )
        except Exception as e:
            logger.error(f"Neo4j graph build failed: {e}")
            self._stats.errors.append(f"Neo4j: {e}")
        finally:
            driver.close()

    def _run_v2(self, chunk_limit: Optional[int] = None) -> IngestionStats:
        """Ingest pre-built parsed_v2 volume (chunks/*.json + cross_refs.json)."""
        root = self.config.parsed_v2_dir
        if not root:
            raise ValueError("parsed_v2_dir is required when schema_version=v2")

        chunks_dir = root / "chunks"
        if not chunks_dir.is_dir():
            raise FileNotFoundError(f"Missing chunks dir: {chunks_dir}")

        logger.info(f"[v2] Loading chunks from {chunks_dir}")
        files = sorted(chunks_dir.glob("*.json"))
        if chunk_limit is not None:
            files = files[:chunk_limit]

        edges: List[Dict[str, Any]] = []
        cref = root / "cross_refs.json"
        if cref.exists():
            edges = json.loads(cref.read_text(encoding="utf-8"))

        self._stats.documents_processed = 1
        
        BATCH_SIZE = 5
        
        processed: List[ProcessedChunk] = []
        total_chunks = 0
        
        for i, p in enumerate(files):
            try:
                doc = ChunkDocument.model_validate_json(p.read_text(encoding="utf-8"))
                processed.append(chunk_document_v2_to_processed(doc))
            except Exception as e:
                logger.warning(f"Skip invalid chunk {p.name}: {e}")
                self._stats.errors.append(p.name)
                continue
            
            if len(processed) >= BATCH_SIZE or i == len(files) - 1:
                self._index_to_qdrant(processed)
                self._build_neo4j_graph(processed, cross_refs=None)
                total_chunks += len(processed)
                
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        mem_allocated = torch.cuda.memory_allocated() / 1024**3
                        mem_reserved = torch.cuda.memory_reserved() / 1024**3
                        logger.info(f"  Batch {i//BATCH_SIZE + 1}: GPU memory flush - {mem_allocated:.2f}GB allocated, {mem_reserved:.2f}GB reserved")
                except ImportError:
                    pass
                
                processed = []
        
        self._stats.chunks_created = total_chunks

        self._print_stats()
        return self._stats

    def run(self, batch_limit: Optional[int] = None) -> IngestionStats:
        """
        Execute full ingestion pipeline.

        Args:
            batch_limit: Optional limit on number of batches to process

        Returns:
            IngestionStats with processing metrics
        """
        if self.config.schema_version == "v2":
            return self._run_v2(chunk_limit=batch_limit)

        logger.info(f"Starting ingestion from {self.config.batch_dir}")
        logger.info(f"Embedding model: {self.config.embedding_model}")
        logger.info(f"VLM model: {self.config.vlm_model or 'disabled'}")

        try:
            import torch

            if torch.cuda.is_available():
                logger.info(f"Compute Device: GPU ({torch.cuda.get_device_name(0)})")
            else:
                logger.info("Compute Device: CPU")
        except ImportError:
            pass

        total_chunks = 0
        batch_count = 0

        for doc_data in self._process_document_batches():
            if batch_limit and batch_count >= batch_limit:
                break

            logger.info(f"Processing: {doc_data.get('name', 'unknown')}")

            blocks = self._extract_content_blocks(doc_data)
            text_chunks = self._create_chunks_from_blocks(blocks)
            table_chunks = self._process_tables(doc_data)
            image_chunks = self._process_images(doc_data)

            batch_chunks = []
            batch_chunks.extend(text_chunks)
            batch_chunks.extend(table_chunks)
            batch_chunks.extend(image_chunks)

            if batch_chunks:
                self._index_to_qdrant(batch_chunks)
                self._build_neo4j_graph(batch_chunks, cross_refs=None)

            total_chunks += len(batch_chunks)
            batch_count += 1
            self._stats.chunks_created = total_chunks

            logger.info(
                f"  Blocks: {len(blocks)}, Chunks: {len(text_chunks)}, "
                f"Tables: {len(table_chunks)}, Images: {len(image_chunks)}"
            )

            del blocks, text_chunks, table_chunks, image_chunks, batch_chunks
            gc.collect()

            if batch_count % self.config.flush_interval == 0:
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        mem_allocated = torch.cuda.memory_allocated() / 1024**3
                        mem_reserved = torch.cuda.memory_reserved() / 1024**3
                        logger.info(
                            f"  GPU memory flush: {mem_allocated:.2f}GB allocated, {mem_reserved:.2f}GB reserved"
                        )
                except ImportError:
                    pass

        logger.info(f"Total chunks to index: {total_chunks}")

        self._print_stats()
        return self._stats

    def _print_stats(self):
        """Print ingestion statistics."""
        logger.info("=" * 50)
        logger.info("INGESTION COMPLETE")
        logger.info("=" * 50)
        logger.info(f"Documents processed: {self._stats.documents_processed}")
        logger.info(f"Total chunks created: {self._stats.chunks_created}")
        logger.info(f"Tables processed: {self._stats.tables_processed}")
        logger.info(f"Images processed: {self._stats.images_processed}")
        logger.info(f"Formulas processed: {self._stats.formulas_processed}")
        logger.info(f"Cross-references extracted: {self._stats.cross_refs_extracted}")

        if self._stats.errors:
            logger.warning(f"Errors encountered: {len(self._stats.errors)}")
            for error in self._stats.errors[:5]:
                logger.warning(f"  - {error}")


def main():
    """CLI entry point for ingestion."""
    import argparse

    parser = argparse.ArgumentParser(description="NBC 2016 Ingestion Pipeline")
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=Path("data/parsed_docs/nbc2016vol1_batches"),
        help="Directory containing Docling JSON batches",
    )
    parser.add_argument(
        "--batch-limit",
        type=int,
        default=None,
        help="Limit number of batches to process",
    )
    parser.add_argument(
        "--vlm-model",
        type=str,
        default=None,
        help="VLM model for image captioning (e.g., llava-v1.5-13b)",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="BAAI/bge-m3",
        help="Embedding model for vector search",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default="http://localhost:6333",
        help="Qdrant server URL",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default="nbc_chunks",
        help="Qdrant collection name",
    )
    parser.add_argument(
        "--flush-interval",
        type=int,
        default=5,
        help="Number of batches before forcing GPU memory flush (default: 5, reduce if OOM)",
    )
    parser.add_argument(
        "--schema",
        type=str,
        choices=["v1", "v2"],
        default="v1",
        help="v1: Docling batch JSON. v2: parsed_v2 chunk JSON directory.",
    )
    parser.add_argument(
        "--parsed-v2-dir",
        type=Path,
        default=None,
        help="For --schema v2: path to data/parsed_v2/<volume_stem>/",
    )

    args = parser.parse_args()

    parsed_v2 = args.parsed_v2_dir
    if args.schema == "v2" and parsed_v2 is None:
        parsed_v2 = Path("data/parsed_v2/nbc2016vol1")

    config = IngestionConfig(
        batch_dir=args.batch_dir if args.schema == "v1" else Path("."),
        qdrant_url=args.qdrant_url,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        vlm_model=args.vlm_model,
        flush_interval=args.flush_interval,
        schema_version=args.schema,
        parsed_v2_dir=parsed_v2,
    )

    pipeline = NBCIngestionPipeline(config)
    stats = pipeline.run(batch_limit=args.batch_limit)

    print(f"\nIngestion completed. Stats: {stats}")


if __name__ == "__main__":
    main()
