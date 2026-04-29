"""
NBC 2016 RAG System - Retrieval Pipeline

Dual-storage architecture:
- Qdrant (Vector DB): Hybrid dense + sparse search, reranking
- Neo4j (Graph DB): Cross-reference traversal, clause relationships

Uses LlamaIndex as the backbone framework.
"""

import re
import json
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings,
    Document,
    PropertyGraphIndex,
)
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.graph_stores.neo4j import Neo4jGraphStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.postprocessor import SentenceTransformerRerank


try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, SparseVectorParams
except ImportError:
    QdrantClient = None

try:
    from neo4j import GraphDatabase
except ImportError:
    GraphDatabase = None

from scripts.pipeline.reference_patterns import ReferencePatternExtractor as NBCReferenceExtractor


class ChunkType(Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    FORMULA = "formula"


@dataclass
class ChunkMetadata:
    document_name: str
    volume: int
    part: str
    section: str
    clause_number: str
    clause_title: str
    page_number: int
    chunk_type: ChunkType
    parent_id: Optional[str] = None
    has_image: bool = False
    image_path: Optional[str] = None
    figure_number: Optional[str] = None
    has_table: bool = False
    table_markdown: Optional[str] = None
    table_number: Optional[str] = None
    has_formula: bool = False
    formula_latex: Optional[str] = None
    cross_references: List[str] = field(default_factory=list)
    document_tags: List[str] = field(default_factory=list)
    confidence_score: float = 0.9
    extraction_method: str = "docling"
    has_footnote: bool = False
    footnote_text: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_name": self.document_name,
            "volume": self.volume,
            "part": self.part,
            "section": self.section,
            "clause_number": self.clause_number,
            "clause_title": self.clause_title,
            "page_number": self.page_number,
            "chunk_type": self.chunk_type.value,
            "parent_id": self.parent_id,
            "has_image": self.has_image,
            "image_path": self.image_path,
            "figure_number": self.figure_number,
            "has_table": self.has_table,
            "table_markdown": self.table_markdown,
            "table_number": self.table_number,
            "has_formula": self.has_formula,
            "formula_latex": self.formula_latex,
            "cross_references": self.cross_references,
            "document_tags": self.document_tags,
            "confidence_score": self.confidence_score,
            "extraction_method": self.extraction_method,
            "has_footnote": self.has_footnote,
            "footnote_text": self.footnote_text,
        }


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    metadata: ChunkMetadata
    is_reference: bool = False


@dataclass
class QueryContext:
    main_chunks: List[RetrievedChunk] = field(default_factory=list)
    reference_chunks: List[RetrievedChunk] = field(default_factory=list)
    image_paths: List[str] = field(default_factory=list)


def _metadata_from_node(node) -> ChunkMetadata:
    clause_title = node.metadata.get("clause_title", "")
    text = getattr(node, "text", "") or ""
    figure_number = node.metadata.get("figure_number")
    table_number = node.metadata.get("table_number")
    if not figure_number:
        figure_match = NBCReferenceExtractor.FIGURE_PATTERN.search(
            f"{clause_title}\n{text}"
        )
        figure_number = figure_match.group(1) if figure_match else None
    if not table_number:
        table_match = NBCReferenceExtractor.TABLE_PATTERN.search(
            f"{clause_title}\n{text}"
        )
        table_number = table_match.group(1) if table_match else None

    return ChunkMetadata(
        document_name=node.metadata.get("document_name", ""),
        volume=node.metadata.get("volume", 1),
        part=node.metadata.get("part", ""),
        section=node.metadata.get("section", ""),
        clause_number=node.metadata.get("clause_number", ""),
        clause_title=clause_title,
        page_number=node.metadata.get("page_number", 0),
        chunk_type=ChunkType(node.metadata.get("chunk_type", "text")),
        parent_id=node.metadata.get("parent_id"),
        has_image=node.metadata.get("has_image", False),
        image_path=node.metadata.get("image_path"),
        figure_number=figure_number,
        has_table=node.metadata.get("has_table", False),
        table_markdown=node.metadata.get("table_markdown"),
        table_number=table_number,
        has_formula=node.metadata.get("has_formula", False),
        formula_latex=node.metadata.get("formula_latex"),
        cross_references=node.metadata.get("cross_references", []),
        document_tags=node.metadata.get("document_tags", []),
        confidence_score=float(node.metadata.get("confidence_score", 0.9)),
        extraction_method=str(node.metadata.get("extraction_method", "docling")),
        has_footnote=bool(node.metadata.get("has_footnote", False)),
        footnote_text=node.metadata.get("footnote_text"),
    )


class NBCQueryExpander:
    """Expand common NBC/planning terminology to improve retrieval recall."""

    TERM_MAP: Dict[str, List[str]] = {
        "ground cover": [
            "ground coverage",
            "site coverage",
            "covered area",
            "floor area ratio",
            "far",
        ],
        "ground coverage": ["ground cover", "site coverage", "covered area"],
        "setback": [
            "setbacks",
            "open spaces",
            "marginal open spaces",
            "front margin",
            "side margin",
            "rear margin",
        ],
        "hospital": [
            "hospitals",
            "institutional building",
            "institutional buildings",
            "group c",
            "healthcare facility",
        ],
        "institutional": [
            "group c",
            "hospital",
            "institutional buildings",
            "healthcare",
        ],
        "open space": [
            "open spaces",
            "setbacks",
            "fire tender access",
            "common open space",
        ],
        "fire tender": [
            "motorable access",
            "hard surface",
            "driveway",
            "fire engine access",
        ],
        "height": ["building height", "eaves height", "ground level", "max height"],
        "plinth": ["plinth area", "plinth height", "basement", "cellar"],
        "floor": ["storey", "level", "storeys", "floors"],
        "mixed use": [
            "multiplex",
            "commercial-cum-residential",
            "commercial and residential",
        ],
        "parking": [
            "vehicle parking",
            "car parking",
            "st parking",
            "two wheeler parking",
        ],
        "toilet": ["wc", "water closet", "lavatory", "sanitary convenience"],
        "staircase": ["stair", "steps", "stepped access"],
        "lift": ["elevator", "passenger lift", "goods lift"],
        "ventilation": [
            "natural ventilation",
            "mechanical ventilation",
            "air movement",
        ],
        "lighting": ["day lighting", "natural lighting", "artificial lighting"],
        "exit": ["means of escape", "egress", "emergency exit"],
        "fire resistance": ["fire rating", "fire resistant", "fire proof"],
        "sprinkler": ["sprinkler system", "fire sprinkler", "automatic sprinkler"],
        "detector": ["fire detector", "smoke detector", "heat detector"],
        "wall": ["partition", "load bearing", "non load bearing"],
        "column": ["pillar", "post", "structural column"],
        "beam": ["girder", "joist", " RCC beam"],
        "foundation": ["footing", "pile foundation", "raft foundation"],
        "fire": ["flame", "combustion", "flammable"],
        "means of escape": ["exit", "egress", "evacuation"],
    }

    @classmethod
    def expand(cls, query: str) -> str:
        normalized = query.lower()
        expansions: List[str] = []
        for term, related_terms in cls.TERM_MAP.items():
            if term in normalized:
                expansions.extend(related_terms)

        if "ground cover" in normalized and any(
            token in normalized
            for token in [
                "hospital",
                "building",
                "buildings",
                "plot",
                "site",
                "coverage",
                "setback",
                "far",
                "institutional",
            ]
        ):
            expansions.extend(
                [
                    "ground coverage",
                    "site coverage",
                    "plot coverage",
                    "development control",
                    "coverage percentage",
                    "setbacks",
                    "open spaces",
                    "institutional building",
                    "group c",
                ]
            )

        if not expansions:
            return query

        seen: set[str] = set()
        deduped = []
        for term in expansions:
            if term not in seen and term not in normalized:
                seen.add(term)
                deduped.append(term)

        if not deduped:
            return query

        return f"{query} {' '.join(deduped)}"


class NBCQueryIntent:
    """Infer lightweight retrieval intent for ambiguous building-code queries."""

    QUERY_PATTERNS = {
        "ground_coverage": {
            "keywords": [
                "ground cover",
                "ground coverage",
                "site coverage",
                "plot coverage",
            ],
            "boost_terms": [
                "ground coverage",
                "site coverage",
                "plot coverage",
                "development control",
                "coverage percentage",
                "setback",
                "setbacks",
                "open spaces",
                "far",
                "floor area ratio",
            ],
            "penalize_terms": [
                "landscape",
                "plants",
                "shrub",
                "shrubs",
                "lawn",
                "lawns",
                "planting",
            ],
            "boost": 1.2,
            "penalize": -1.5,
        },
        "parking": {
            "keywords": ["parking", "car parking", "vehicle parking"],
            "boost_terms": [
                "parking",
                "car parking",
                "two wheeler",
                "st parking",
                "vehicle parking",
                "parking area",
                "parking requirement",
            ],
            "boost": 1.0,
        },
        "setback": {
            "keywords": [
                "setback",
                "setbacks",
                "margins",
                "front margin",
                "side margin",
                "rear margin",
            ],
            "boost_terms": [
                "setback",
                "setbacks",
                "marginal",
                "front margin",
                "side margin",
                "rear margin",
                "open space",
                "clear margin",
            ],
            "boost": 1.0,
        },
        "fire_exit": {
            "keywords": [
                "fire exit",
                "exit",
                "means of escape",
                "egress",
                "evacuation",
            ],
            "boost_terms": [
                "exit",
                "means of escape",
                "egress",
                "evacuation",
                "fire exit",
                "emergency exit",
                " evacuation route",
            ],
            "boost": 1.0,
        },
        "natural_light": {
            "keywords": ["natural light", "daylight", "lighting", "ventilation"],
            "boost_terms": [
                "natural light",
                "daylight",
                "day lighting",
                "natural ventilation",
                " air",
                "window",
                "opening",
            ],
            "boost": 0.8,
        },
        "toilet": {
            "keywords": ["toilet", "wc", "lavatory", "sanitary"],
            "boost_terms": ["toilet", "wc", "lavatory", "water closet", "sanitary"],
            "boost": 1.0,
        },
        "height": {
            "keywords": ["height", "storey", "storeys", "floor"],
            "boost_terms": ["height", "building height", "storey", "storeys", "eaves"],
            "boost": 0.8,
        },
    }

    @staticmethod
    def _detect_query_type(query: str) -> str:
        normalized = query.lower()
        for qtype, config in NBCQueryIntent.QUERY_PATTERNS.items():
            if any(kw in normalized for kw in config["keywords"]):
                return qtype
        return ""

    @staticmethod
    def is_building_coverage_query(query: str) -> bool:
        normalized = query.lower()
        return (
            "ground cover" in normalized
            or "ground coverage" in normalized
            or "site coverage" in normalized
            or "plot coverage" in normalized
        ) and any(
            token in normalized
            for token in [
                "hospital",
                "building",
                "buildings",
                "plot",
                "site",
                "coverage",
                "setback",
                "far",
                "institutional",
                "group c",
            ]
        )

    @staticmethod
    def relevance_adjustment(query: str, chunk: RetrievedChunk) -> float:
        normalized_query = query.lower()
        text_blob = (
            f"{chunk.metadata.part}\n{chunk.metadata.section}\n"
            f"{chunk.metadata.clause_title}\n{chunk.text}"
        ).lower()

        adjustment = 0.0
        query_type = NBCQueryIntent._detect_query_type(normalized_query)

        config = NBCQueryIntent.QUERY_PATTERNS.get(query_type)
        if config:
            if any(term in text_blob for term in config["boost_terms"]):
                adjustment += config["boost"]
            if "penalize_terms" in config:
                if any(term in text_blob for term in config["penalize_terms"]):
                    adjustment += config["penalize"]

        if NBCQueryIntent.is_building_coverage_query(normalized_query):
            if any(
                term in text_blob
                for term in [
                    "ground coverage",
                    "site coverage",
                    "plot coverage",
                    "development control",
                    "coverage percentage",
                    "setback",
                    "setbacks",
                    "open spaces",
                ]
            ):
                adjustment += 1.2
            if any(
                term in text_blob
                for term in [
                    "hospital",
                    "institutional",
                    "group c",
                    "institutional building",
                    "institutional buildings",
                ]
            ):
                adjustment += 0.6
            if any(
                term in text_blob
                for term in [
                    "landscape development",
                    "ground cover plants",
                    "ground cover plant",
                    "shrub",
                    "shrubs",
                    "lawn",
                    "lawns",
                    "planting",
                ]
            ) and not any(
                term in text_blob
                for term in ["ground coverage", "site coverage", "plot coverage"]
            ):
                adjustment -= 1.5

        return adjustment


class NBCChunker:
    """Hierarchical parent-child chunking for NBC documents."""

    CHILD_MAX_WORDS = 200
    PARENT_MAX_WORDS = 1500

    @staticmethod
    def create_parent_chunk(text: str, metadata: ChunkMetadata) -> tuple[str, str]:
        """Create parent chunk from clause/section content."""
        parent_id = f"parent_{metadata.clause_number}_{metadata.document_name}"
        return text[: NBCChunker.PARENT_MAX_WORDS * 6], parent_id

    @staticmethod
    def create_child_chunks(
        text: str, parent_id: str, metadata: ChunkMetadata
    ) -> List[tuple[str, ChunkMetadata]]:
        """Split text into semantic child chunks."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []

        for i, para in enumerate(paragraphs):
            word_count = len(para.split())
            if word_count < 20:
                continue

            child_metadata = ChunkMetadata(
                document_name=metadata.document_name,
                volume=metadata.volume,
                part=metadata.part,
                section=metadata.section,
                clause_number=metadata.clause_number,
                clause_title=metadata.clause_title,
                page_number=metadata.page_number,
                chunk_type=metadata.chunk_type,
                parent_id=parent_id,
                has_image=metadata.has_image,
                image_path=metadata.image_path,
                figure_number=metadata.figure_number,
                has_table=metadata.has_table,
                table_markdown=metadata.table_markdown,
                table_number=metadata.table_number,
                has_formula=metadata.has_formula,
                formula_latex=metadata.formula_latex,
                cross_references=NBCReferenceExtractor.extract_clause_numbers(para),
                document_tags=metadata.document_tags,
                confidence_score=metadata.confidence_score,
                extraction_method=metadata.extraction_method,
                has_footnote=metadata.has_footnote,
                footnote_text=metadata.footnote_text,
            )

            chunk_id = f"child_{metadata.clause_number}_{i}_{metadata.document_name}"
            chunks.append((para, child_metadata))

        return chunks


class QdrantConfig:
    """Qdrant vector store configuration."""

    COLLECTION_NAME = "nbc_chunks"

    @staticmethod
    def get_vector_params() -> Dict[str, Any]:
        return {
            "vectors": {
                "dense": VectorParams(
                    size=1024,
                    distance=Distance.COSINE,
                ),
            },
            "sparse_vectors": {
                "sparse": SparseVectorParams(),
            },
        }


class Neo4jConfig:
    """Neo4j graph store configuration."""

    NODE_LABELS = ["Chunk", "Clause", "Section", "Part", "Document"]
    RELATIONSHIP_TYPES = [
        "CONTAINS",
        "REFERENCES",
        "PARENT_OF",
    ]


class NBCRetrievalPipeline:
    """
    Main retrieval pipeline combining Qdrant + Neo4j.

    Pipeline:
    1. Hybrid search (dense + sparse) via Qdrant
    2. Graph expansion via Neo4j (1-hop cross-references)
    3. Reranking via cross-encoder
    4. Parent context fetching
    """

    def __init__(
        self,
        qdrant_client: Optional[Any] = None,
        neo4j_driver: Optional[Any] = None,
        embedding_model: str = "BAAI/bge-m3",
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        hybrid_top_k: int = 50,
        rerank_top_k: int = 10,
        graph_hop_limit: int = 1,
    ):
        self.hybrid_top_k = hybrid_top_k
        self.rerank_top_k = rerank_top_k
        self.graph_hop_limit = graph_hop_limit

        if embedding_model:
            Settings.embed_model = HuggingFaceEmbedding(
                model_name=embedding_model,
                embed_batch_size=2,  # Reduced from 32 to prevent VRAM overflow on 4GB GPUs
            )

        self.qdrant_client = qdrant_client
        self.neo4j_driver = neo4j_driver
        self.reranker = None

        if reranker_model:
            self.reranker = SentenceTransformerRerank(
                model=reranker_model,
                top_n=rerank_top_k,
            )

        self._index = None
        self._retriever = None

    def _build_vector_store(self) -> QdrantVectorStore:
        """Build Qdrant vector store."""
        if not self.qdrant_client:
            self.qdrant_client = QdrantClient(host="localhost", port=6333)

        return QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=QdrantConfig.COLLECTION_NAME,
            dense_vector_field="dense",
            sparse_vector_field="sparse",
        )

    def _build_graph_store(self) -> Neo4jGraphStore:
        """Build Neo4j graph store."""
        if not self.neo4j_driver:
            self.neo4j_driver = GraphDatabase.driver(
                "bolt://localhost:7687",
                auth=("neo4j", "password"),
            )

        return Neo4jGraphStore(
            username="neo4j",
            password="password",
            url="bolt://localhost:7687",
            database="neo4j",
        )

    def initialize_index(self, documents: List[Document]):
        """Initialize the retrieval index from documents."""
        vector_store = self._build_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        self._index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True,
        )

        self._retriever = self._index.as_retriever(
            similarity_top_k=self.hybrid_top_k,
        )

    def load_existing_index(self):
        """Load existing index from Qdrant."""
        vector_store = self._build_vector_store()
        self._index = VectorStoreIndex.from_vector_store(vector_store)
        self._retriever = self._index.as_retriever(
            similarity_top_k=self.hybrid_top_k,
        )

    def _query_neo4j_cross_references(self, chunk_ids: List[str]) -> List[str]:
        """Query Neo4j for cross-referenced chunk IDs."""
        if not self.neo4j_driver:
            return []

        query = """
        MATCH (c:Chunk)-[:REFERENCES]->(ref:Clause)
        WHERE c.chunk_id IN $chunk_ids
        RETURN DISTINCT ref.clause_number as ref_clause
        """

        try:
            with self.neo4j_driver.session() as session:
                result = session.run(query, chunk_ids=chunk_ids)
                return [record["ref_clause"] for record in result]
        except Exception:
            return []

    def _fetch_referenced_chunks(
        self, referenced_clauses: List[str]
    ) -> List[RetrievedChunk]:
        """Fetch chunks that are referenced by the retrieved content."""
        if not self._index or not referenced_clauses:
            return []

        referenced_chunks = []
        for clause in referenced_clauses[:5]:
            query = f"clause {clause}"
            results = self._retriever.retrieve(query)

            for node in results[:2]:
                chunk = RetrievedChunk(
                    chunk_id=node.id_,
                    text=node.text,
                    score=node.score,
                    metadata=_metadata_from_node(node),
                    is_reference=True,
                )
                referenced_chunks.append(chunk)

        return referenced_chunks

    def _fetch_referenced_visual_chunks(
        self, chunks: List[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        """Fetch figure/table chunks referenced by retrieved text chunks."""
        if not self._index or not self._retriever:
            return []

        figure_refs: set[str] = set()
        table_refs: set[str] = set()
        for chunk in chunks:
            refs = NBCReferenceExtractor.extract_all(chunk.text)
            figure_refs.update(refs.get("figures", []))
            table_refs.update(refs.get("tables", []))

        visual_chunks: List[RetrievedChunk] = []
        seen_ids: set[str] = set()

        def add_results(query: str, expected_type: ChunkType, ref_number: str) -> None:
            results = self._retriever.retrieve(query)
            for node in results[:5]:
                metadata = _metadata_from_node(node)
                if metadata.chunk_type != expected_type:
                    continue
                if (
                    expected_type == ChunkType.IMAGE
                    and metadata.figure_number != ref_number
                ):
                    continue
                if (
                    expected_type == ChunkType.TABLE
                    and metadata.table_number != ref_number
                ):
                    continue
                if node.id_ in seen_ids:
                    continue
                seen_ids.add(node.id_)
                visual_chunks.append(
                    RetrievedChunk(
                        chunk_id=node.id_,
                        text=node.text,
                        score=node.score,
                        metadata=metadata,
                        is_reference=True,
                    )
                )

        for figure_ref in sorted(figure_refs):
            add_results(f"Figure {figure_ref}", ChunkType.IMAGE, figure_ref)

        for table_ref in sorted(table_refs):
            add_results(f"Table {table_ref}", ChunkType.TABLE, table_ref)

        return visual_chunks

    def _apply_reranking(
        self, query: str, chunks: List[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        """Apply cross-encoder reranking."""
        if not self.reranker or not self._index:
            return chunks[: self.rerank_top_k]

        query_engine = self._index.as_query_engine(
            node_postprocessors=[self.reranker],
        )

        try:
            response = query_engine.query(query)
            reranked = []

            for node in response.source_nodes[: self.rerank_top_k]:
                chunk = RetrievedChunk(
                    chunk_id=node.id_,
                    text=node.text,
                    score=node.score,
                    metadata=_metadata_from_node(node),
                )
                reranked.append(chunk)

            return reranked
        except Exception:
            return chunks[: self.rerank_top_k]

    def _fetch_parent_context(
        self, chunks: List[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        """Fetch parent chunks for context preservation."""
        parent_chunks = []

        for chunk in chunks:
            if chunk.metadata.parent_id:
                parent_query = f"id:{chunk.metadata.parent_id}"
                try:
                    results = self._retriever.retrieve(parent_query)
                    if results:
                        parent_node = results[0]
                        parent_chunk = RetrievedChunk(
                            chunk_id=parent_node.id_,
                            text=parent_node.text,
                            score=parent_chunk.score
                            if "parent_chunk" in locals()
                            else 1.0,
                            metadata=chunk.metadata,
                        )
                        parent_chunks.append(parent_chunk)
                except Exception:
                    continue

        return parent_chunks

    def retrieve(self, query: str) -> QueryContext:
        """
        Execute full retrieval pipeline.

        Returns:
            QueryContext with main chunks, reference chunks, and image paths
        """
        if not self._retriever:
            raise RuntimeError(
                "Index not initialized. Call load_existing_index() or initialize_index()"
            )

        detected_clauses = NBCReferenceExtractor.extract_clause_numbers(query)
        if detected_clauses:
            query = f"{query} clause {detected_clauses[0]}"

        query = NBCQueryExpander.expand(query)

        initial_results = self._retriever.retrieve(query)

        retrieved_chunks = []
        for node in initial_results[: self.hybrid_top_k]:
            chunk = RetrievedChunk(
                chunk_id=node.id_,
                text=node.text,
                score=node.score,
                metadata=_metadata_from_node(node),
            )
            retrieved_chunks.append(chunk)

        for chunk in retrieved_chunks:
            chunk.score += NBCQueryIntent.relevance_adjustment(query, chunk)

        retrieved_chunks.sort(key=lambda chunk: chunk.score, reverse=True)

        reranked_chunks = self._apply_reranking(query, retrieved_chunks)

        for chunk in reranked_chunks:
            chunk.score += NBCQueryIntent.relevance_adjustment(query, chunk)
        reranked_chunks.sort(key=lambda chunk: chunk.score, reverse=True)

        main_chunks = []
        for chunk in reranked_chunks[: self.rerank_top_k]:
            chunk.metadata.cross_references = (
                NBCReferenceExtractor.extract_clause_numbers(chunk.text)
            )
            main_chunks.append(chunk)

        referenced_clauses = []
        for chunk in main_chunks:
            referenced_clauses.extend(chunk.metadata.cross_references)
        referenced_clauses = list(set(referenced_clauses))[:10]

        reference_chunks = self._fetch_referenced_chunks(referenced_clauses)
        visual_chunks = self._fetch_referenced_visual_chunks(main_chunks)
        for chunk in visual_chunks:
            if chunk.chunk_id not in {c.chunk_id for c in reference_chunks}:
                reference_chunks.append(chunk)

        image_paths = [
            c.metadata.image_path
            for c in main_chunks + reference_chunks
            if c.metadata.image_path and c.metadata.has_image
        ]

        return QueryContext(
            main_chunks=main_chunks,
            reference_chunks=reference_chunks,
            image_paths=image_paths,
        )

    def format_prompt(
        self, query: str, context: QueryContext
    ) -> tuple[str, List[Dict]]:
        """Format context into LLM prompt with citations."""
        prompt_parts = [f"Query: {query}\n\n"]

        prompt_parts.append("=== MAIN CONTEXT ===\n")
        for i, chunk in enumerate(context.main_chunks, 1):
            prompt_parts.append(
                f"[{i}] Clause {chunk.metadata.clause_number} "
                f"(Part {chunk.metadata.part}, Sec {chunk.metadata.section}, "
                f"Page {chunk.metadata.page_number}):\n{chunk.text}\n"
            )

        if context.reference_chunks:
            prompt_parts.append("\n=== SUPPLEMENTARY REFERENCES ===\n")
            for i, chunk in enumerate(context.reference_chunks, 1):
                prompt_parts.append(
                    f"[Ref {i}] Clause {chunk.metadata.clause_number}: "
                    f"(Cross-referenced)\n{chunk.text}\n"
                )

        citations = []
        for chunk in context.main_chunks + context.reference_chunks:
            citations.append(
                {
                    "clause": chunk.metadata.clause_number,
                    "part": chunk.metadata.part,
                    "section": chunk.metadata.section,
                    "page": chunk.metadata.page_number,
                    "chunk_id": chunk.chunk_id,
                    "type": chunk.metadata.chunk_type.value,
                    "confidence": float(
                        getattr(chunk.metadata, "confidence_score", 0.9) or 0.9
                    ),
                }
            )

        prompt = "".join(prompt_parts)
        prompt += "\n\nProvide your answer with explicit citations to the clause numbers above."

        return prompt, citations


class NBCIngestionPipeline:
    """Ingestion pipeline for NBC documents."""

    def __init__(
        self,
        qdrant_client: Optional[Any] = None,
        neo4j_driver: Optional[Any] = None,
    ):
        self.retrieval_pipeline = NBCRetrievalPipeline(
            qdrant_client=qdrant_client,
            neo4j_driver=neo4j_driver,
        )

    def process_docling_json(
        self, json_path: str, output_images: bool = False
    ) -> List[Document]:
        """Process Docling JSON output into LlamaIndex Documents."""
        with open(json_path, "r", encoding="utf-8") as f:
            docling_data = json.load(f)

        documents = []
        texts = docling_data.get("texts", [])
        tables = docling_data.get("tables", [])
        pictures = docling_data.get("pictures", [])

        part = "Unknown"
        section = "Unknown"
        clause_number = "0.0"
        clause_title = "Unknown"

        for text_item in texts:
            label = text_item.get("label", "")
            content = text_item.get("text", "")
            level = text_item.get("level", 0)

            if label == "section_header":
                if level == 1:
                    part = content
                elif level == 2:
                    section = content
                elif level >= 3:
                    clause_number = content.split()[0] if content.split() else "0.0"
                    clause_title = (
                        " ".join(content.split()[1:])
                        if len(content.split()) > 1
                        else ""
                    )

            if label == "text" and content:
                prov = text_item.get("prov", [])
                page = prov[0].get("page_no", 0) if prov else 0

                cross_refs = NBCReferenceExtractor.extract_clause_numbers(content)

                metadata = ChunkMetadata(
                    document_name=docling_data.get("name", "nbc2016"),
                    volume=1,
                    part=part,
                    section=section,
                    clause_number=clause_number,
                    clause_title=clause_title,
                    page_number=page,
                    chunk_type=ChunkType.TEXT,
                    cross_references=cross_refs,
                )

                doc = Document(
                    text=content,
                    metadata=metadata.to_dict(),
                    id_=f"chunk_{clause_number}_{len(documents)}",
                )
                documents.append(doc)

        return documents

    def ingest_documents(self, documents: List[Document]):
        """Ingest documents into Qdrant and Neo4j."""
        self.retrieval_pipeline.initialize_index(documents)

    def build_graph_relationships(self):
        """Build Neo4j graph from indexed chunks."""
        if not self.retrieval_pipeline._index:
            return

        graph_store = self.retrieval_pipeline._build_graph_store()

        for node in self.retrieval_pipeline._index.vector_store._collection:
            metadata = node.metadata or {}

            graph_store.upsert_nodes(
                [
                    {
                        "label": "Chunk",
                        "properties": {
                            "chunk_id": node.id_,
                            "clause_number": metadata.get("clause_number", ""),
                            "part": metadata.get("part", ""),
                            "section": metadata.get("section", ""),
                            "text": node.text[:200],
                        },
                    }
                ]
            )

            clause = metadata.get("clause_number", "")
            if clause:
                graph_store.upsert_nodes(
                    [
                        {
                            "label": "Clause",
                            "properties": {
                                "clause_number": clause,
                                "title": metadata.get("clause_title", ""),
                                "part": metadata.get("part", ""),
                            },
                        }
                    ]
                )

                graph_store.upsert_relationships(
                    [
                        {
                            "label": "CONTAINS",
                            "source": {"label": "Clause", "clause_number": clause},
                            "target": {"label": "Chunk", "chunk_id": node.id_},
                        }
                    ]
                )

            cross_refs = metadata.get("cross_references", [])
            for ref in cross_refs[:3]:
                graph_store.upsert_relationships(
                    [
                        {
                            "label": "REFERENCES",
                            "source": {"label": "Chunk", "chunk_id": node.id_},
                            "target": {"label": "Clause", "clause_number": ref},
                        }
                    ]
                )


def main():
    """Example usage of the retrieval pipeline."""
    pipeline = NBCRetrievalPipeline(
        embedding_model="BAAI/bge-m3",
        reranker_model="BAAI/bge-reranker-v2-m3",
        hybrid_top_k=50,
        rerank_top_k=10,
    )

    pipeline.load_existing_index()

    query = "What are the fire safety requirements for high-rise buildings?"
    context = pipeline.retrieve(query)

    prompt, citations = pipeline.format_prompt(query, context)

    print(f"Query: {query}")
    print(f"Retrieved {len(context.main_chunks)} main chunks")
    print(f"Retrieved {len(context.reference_chunks)} reference chunks")
    print(f"Found {len(context.image_paths)} images")
    print(f"\nCitations: {citations}")


if __name__ == "__main__":
    main()
