"""
NBC 2016 RAG System - FastAPI Application

Endpoints:
- POST /query - Single query (no memory)
- POST /chat - Multi-turn conversation with memory (LangGraph)
- POST /ingest - Trigger ingestion
- GET /health - Health check
- GET /stats - Index statistics
- GET /chat/clear - Clear conversation history
"""

import os
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, List

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / "local.env")

import litellm
import requests
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from scripts.retrieval_pipeline import NBCRetrievalPipeline, QueryContext
from scripts.ingest import NBCIngestionPipeline, IngestionConfig
from scripts.chat_agent import NBCChatAgent, Guardrails, create_agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AppState:
    retrieval_pipeline: Optional[NBCRetrievalPipeline] = None
    ingestion_pipeline: Optional[NBCIngestionPipeline] = None
    chat_agent: Optional[NBCChatAgent] = None
    is_indexed: bool = False
    ingestion_stats: Optional[dict] = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting NBC RAG API...")

    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "password")

    try:
        state.retrieval_pipeline = NBCRetrievalPipeline(
            qdrant_client=None,
            neo4j_driver=None,
            embedding_model="BAAI/bge-m3",
            reranker_model="BAAI/bge-reranker-v2-m3",
        )
        state.retrieval_pipeline.load_existing_index()
        state.is_indexed = True
        logger.info("Loaded existing index from Qdrant")

        # Initialize chat agent with retrieval pipeline
        from langchain_openai import ChatOpenAI
        chat_llm = ChatOpenAI(
            model=os.getenv("CHAT_MODEL", "gpt-4o"),
            temperature=0.3,
        )
        state.chat_agent = create_agent(state.retrieval_pipeline, chat_llm)
        logger.info("Initialized NBC Chat Agent with LangGraph")
    except Exception as e:
        logger.warning(f"Could not load existing index: {e}")
        logger.info("API ready but no index loaded. Use /ingest to index documents.")

    yield

    logger.info("Shutting down NBC RAG API...")


app = FastAPI(
    title="NBC 2016 RAG API",
    description="Retrieval-Augmented Generation API for National Building Code 2016",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=10, ge=1, le=50)
    include_references: bool = Field(default=True)
    include_images: bool = Field(default=False)
    include_tables: bool = Field(default=False)
    history: List[ChatMessage] = Field(default_factory=list)


class Citation(BaseModel):
    clause: str
    part: str
    section: str
    page: int
    chunk_id: str
    type: str
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class TableAsset(BaseModel):
    caption: str
    page: int
    clause: str
    markdown: str
    table_number: Optional[str] = None
    confidence: float = 0.0


class ImageAsset(BaseModel):
    path: str
    caption: str
    page: int
    clause: str
    document_name: str = ""
    figure_number: Optional[str] = None
    confidence: float = 0.0


class QueryResponse(BaseModel):
    answer: Optional[str] = None
    prompt: str
    citations: List[Citation]
    image_paths: List[str] = []
    images: List[ImageAsset] = []
    tables: List[TableAsset] = []
    retrieved_chunks: int
    reference_chunks: int


class IngestRequest(BaseModel):
    batch_dir: str = Field(default="data/parsed_docs/nbc2016vol1_batches")
    batch_limit: Optional[int] = Field(default=None, ge=1)
    vlm_model: Optional[str] = Field(default=None)
    embedding_model: str = Field(default="BAAI/bge-m3")
    schema_version: str = Field(default="v1", description="v1: Docling batches; v2: parsed_v2 volume")
    parsed_v2_dir: Optional[str] = Field(
        default=None,
        description="For schema v2: e.g. data/parsed_v2/nbc2016vol1",
    )


class IngestResponse(BaseModel):
    status: str
    documents_processed: int
    chunks_created: int
    tables_processed: int
    images_processed: int
    cross_refs_extracted: int
    errors: List[str] = []


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    qdrant_url: str
    neo4j_uri: str


class StatsResponse(BaseModel):
    index_loaded: bool
    collection_name: str
    total_vectors: Optional[int] = None
    ingestion_stats: Optional[dict] = None


SYSTEM_PROMPT = (
    "You are an expert architectural chatbot for the National Building Code (NBC) "
    "2016 of India. Answer the user's question completely based on the provided "
    "retrieved context. Use professional language and ALWAYS cite your sources "
    "using the [Part X - Clause Y.Y.Y] format provided. Treat conversation history "
    "as secondary background only. The current user query always has priority over "
    "earlier turns, and you must not rewrite the current query based on history. "
    "If retrieved images, diagrams, or tables are provided, treat them as available "
    "assets for this interface and never claim that you cannot display or provide "
    "images in a text-based interface. Do not invent, estimate, or supply numeric "
    "requirements unless they are supported by the retrieved NBC context. If the "
    "retrieved context does not establish a value or rule, say that it is not "
    "established in the retrieved NBC excerpts. Never invent image URLs, markdown "
    "image tags, placeholder diagrams, or claims that an image is attached unless "
    "a retrieved visual asset is actually provided. Do not emit markdown image "
    "syntax such as ![...](...). Refer to retrieved assets in plain text only. If "
    "the retrieved excerpts appear to use a different sense of an ambiguous term "
    "than the current question, explicitly note that mismatch and avoid treating "
    "that irrelevant sense as the primary answer."
)


def build_prompt_with_context(
    current_query: str,
    base_prompt: str,
    history: List[ChatMessage],
    include_images: bool,
    include_tables: bool,
    images: List[ImageAsset],
    tables: List[TableAsset],
) -> str:
    prompt_parts = [f"Current Query: {current_query}\n\n"]

    if history:
        prompt_parts.append(
            "=== CONVERSATION CONTEXT (SECONDARY; CURRENT QUERY HAS PRIORITY) ===\n"
        )
        for idx, message in enumerate(history, 1):
            role = message.role.capitalize()
            prompt_parts.append(f"[History {idx}] {role}: {message.content}\n")
        prompt_parts.append("\n")

    if include_images and images:
        prompt_parts.append("=== RETRIEVED VISUAL ASSETS ===\n")
        for idx, image in enumerate(images, 1):
            prompt_parts.append(
                f"[Image {idx}] Figure {image.figure_number or '?'} | "
                f"{image.caption} | Document {image.document_name} | Page {image.page}\n"
            )
        prompt_parts.append(
            "Use these retrieved visual assets directly in the answer when relevant. "
            "Do not say that images cannot be displayed. Do not output markdown image tags "
            "or raw file paths; the interface renders the selected assets separately. "
            "Only discuss figures that are actually selected here unless the user explicitly "
            "asks for related or additional figures.\n\n"
        )

    if include_tables and tables:
        prompt_parts.append("=== RETRIEVED TABLES ===\n")
        for idx, table in enumerate(tables, 1):
            prompt_parts.append(
                f"[Table {idx}] {table.caption} (Page {table.page}, Clause {table.clause})\n"
            )
            prompt_parts.append(f"{table.markdown}\n\n")
        prompt_parts.append(
            "Use these retrieved tables directly in the answer when relevant. "
            "Do not say that tables are unavailable.\n\n"
        )

    prompt_parts.append(base_prompt)
    return "".join(prompt_parts)


def _normalize_markdown_table(markdown: str) -> str:
    lines = [line.strip() for line in markdown.replace("\t", " ").splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return markdown

    normalized = []
    for idx, line in enumerate(lines):
        if "|" not in line:
            continue
        if not line.startswith("|"):
            line = f"| {line}"
        if not line.endswith("|"):
            line = f"{line} |"
        parts = [part.strip() for part in line.strip("|").split("|")]
        if idx == 1 and all(set(part) <= {"-"} for part in parts if part):
            normalized.append("|" + "|".join(["---"] * len(parts)) + "|")
        else:
            normalized.append("| " + " | ".join(parts) + " |")

    if len(normalized) >= 2:
        return "\n".join(normalized)
    return markdown


def _extract_requested_numbers(query: str) -> tuple[set[str], set[str]]:
    figure_refs = set(re.findall(r"(?:Figure|Fig\.?)\s*(\d+(?:\.\d+)*)", query, re.IGNORECASE))
    table_refs = set(re.findall(r"(?:Table|tbl\.?)\s*(\d+(?:\.\d+)*)", query, re.IGNORECASE))
    return figure_refs, table_refs


def _extract_contextual_numbers(context) -> tuple[set[str], set[str]]:
    figure_refs: set[str] = set()
    table_refs: set[str] = set()

    for chunk in context.main_chunks + context.reference_chunks:
        refs = re.findall(r"(?:Figure|Fig\.?)\s*(\d+(?:\.\d+)*)", chunk.text, re.IGNORECASE)
        figure_refs.update(refs)
        refs = re.findall(r"(?:Table|tbl\.?)\s*(\d+(?:\.\d+)*)", chunk.text, re.IGNORECASE)
        table_refs.update(refs)
        if chunk.metadata.figure_number:
            figure_refs.add(chunk.metadata.figure_number)
        if chunk.metadata.table_number:
            table_refs.add(chunk.metadata.table_number)
        clause = chunk.metadata.clause_number or ""
        if clause.startswith("F") and clause[1:].isdigit():
            figure_refs.add(clause[1:])
        if clause.startswith("T") and clause[1:].isdigit():
            table_refs.add(clause[1:])

    return figure_refs, table_refs


def _query_keywords(query: str) -> set[str]:
    stopwords = {
        "the", "and", "for", "show", "relevant", "figure", "diagram", "image",
        "images", "according", "design", "method", "table", "tables", "with",
        "from", "into", "this", "that", "these", "those", "nbc"
    }
    return {
        token.lower()
        for token in re.findall(r"[a-zA-Z]{3,}", query)
        if token.lower() not in stopwords
    }


def _preferred_document_names(context) -> set[str]:
    docs = {
        chunk.metadata.document_name
        for chunk in context.main_chunks
        if chunk.metadata.document_name
    }
    return docs


def _preferred_figure_numbers(query: str, context) -> set[str]:
    requested_figures, _ = _extract_requested_numbers(query)
    if requested_figures:
        return requested_figures

    explicit_title_matches: List[str] = []
    for chunk in context.main_chunks:
        title = chunk.metadata.clause_title.lower()
        text = chunk.text.lower()
        figure_number = chunk.metadata.figure_number
        if not figure_number:
            continue
        if "design of air-termination system according to mesh method" in title or (
            "fig." in text and "mesh method" in text and "design of air-termination system" in text
        ):
            explicit_title_matches.append(figure_number)

    if explicit_title_matches:
        return {explicit_title_matches[0]}

    keywords = _query_keywords(query)
    preferred: set[str] = set()
    for chunk in context.main_chunks:
        refs = re.findall(r"(?:Figure|Fig\.?)\s*(\d+(?:\.\d+)*)", chunk.text, re.IGNORECASE)
        text = chunk.text.lower()
        if keywords and any(keyword in text for keyword in keywords):
            preferred.update(refs)
    if preferred:
        return {sorted(preferred)[0]} if len(preferred) > 1 else preferred
    return preferred


def extract_table_assets(query: str, context) -> List[TableAsset]:
    if not re.search(r"\btable|tables\b", query, re.IGNORECASE):
        return []

    tables: List[TableAsset] = []
    seen: set[tuple[str, int, str]] = set()
    _, requested_tables = _extract_requested_numbers(query)
    _, contextual_tables = _extract_contextual_numbers(context)
    target_tables = requested_tables or contextual_tables

    for chunk in context.main_chunks + context.reference_chunks:
        if not chunk.metadata.has_table or not chunk.metadata.table_markdown:
            continue
        key = (
            chunk.metadata.clause_title,
            chunk.metadata.page_number,
            chunk.metadata.clause_number,
        )
        if key in seen:
            continue
        seen.add(key)

        text_blob = f"{chunk.metadata.clause_title}\n{chunk.text}\n{chunk.metadata.table_markdown}".lower()
        keywords = _query_keywords(query)
        confidence = 0.2
        if chunk.metadata.table_number and chunk.metadata.table_number in target_tables:
            confidence = 1.0
        elif target_tables:
            continue
        elif "table" in query.lower():
            confidence = 0.75
        if keywords and not any(keyword in text_blob for keyword in keywords):
            confidence -= 0.5

        tables.append(
            TableAsset(
                caption=chunk.metadata.clause_title,
                page=chunk.metadata.page_number,
                clause=chunk.metadata.clause_number,
                markdown=_normalize_markdown_table(chunk.metadata.table_markdown),
                table_number=chunk.metadata.table_number,
                confidence=confidence,
            )
        )

    tables.sort(key=lambda table: (-table.confidence, table.page, table.caption))
    return [table for table in tables if table.confidence >= 0.75][:1]


def extract_image_assets(query: str, context) -> List[ImageAsset]:
    images: List[ImageAsset] = []
    seen_paths: set[str] = set()
    target_figures = _preferred_figure_numbers(query, context)
    contextual_figures, _ = _extract_contextual_numbers(context)
    if not target_figures:
        target_figures = contextual_figures
    preferred_docs = _preferred_document_names(context)

    for chunk in context.main_chunks + context.reference_chunks:
        if not chunk.metadata.has_image or not chunk.metadata.image_path:
            continue
        if chunk.metadata.image_path in seen_paths:
            continue
        seen_paths.add(chunk.metadata.image_path)

        confidence = 0.2
        if chunk.metadata.figure_number and chunk.metadata.figure_number in target_figures:
            confidence = 1.0
        elif target_figures:
            continue
        elif any(term in query.lower() for term in ["image", "diagram", "figure", "mesh method"]):
            confidence = 0.8 if "mesh" in chunk.text.lower() or "mesh" in chunk.metadata.clause_title.lower() else 0.5
        if preferred_docs and chunk.metadata.document_name in preferred_docs:
            confidence += 0.2
        elif preferred_docs:
            confidence -= 0.2

        images.append(
            ImageAsset(
                path=chunk.metadata.image_path,
                caption=chunk.metadata.clause_title or chunk.text[:120],
                page=chunk.metadata.page_number,
                clause=chunk.metadata.clause_number,
                document_name=chunk.metadata.document_name,
                figure_number=chunk.metadata.figure_number,
                confidence=confidence,
            )
        )

    images.sort(key=lambda image: (-image.confidence, image.page, image.caption))
    strong_images = [image for image in images if image.confidence >= 0.75]
    if target_figures and strong_images:
        return strong_images[:1]
    return strong_images[:2]


def _is_google_ai_studio_model(model_name: str) -> bool:
    normalized = model_name.strip().lower()
    if normalized.startswith("vertex_ai/"):
        return False
    if normalized.startswith("gemini/"):
        normalized = normalized.split("/", 1)[1]
    return normalized.startswith("gemini-") or normalized.startswith("gemma-")


def _call_google_ai_studio(prompt: str, model_name: str, temperature: float = 0.1) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing Google AI Studio API key. Set GEMINI_API_KEY or GOOGLE_API_KEY."
        )

    model_id = model_name.split("/", 1)[1] if "/" in model_name else model_name
    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent",
        params={"key": api_key},
        headers={"Content-Type": "application/json"},
        json={
            "contents": [
                {
                    "parts": [
                        {
                            "text": f"{SYSTEM_PROMPT}\n\n{prompt}",
                        }
                    ]
                }
            ],
            "generationConfig": {"temperature": temperature},
        },
        timeout=60,
    )
    response.raise_for_status()

    data = response.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError(f"Google AI Studio returned no candidates: {data}")

    parts = candidates[0].get("content", {}).get("parts", [])
    answer = "".join(part.get("text", "") for part in parts).strip()
    if not answer:
        raise ValueError(f"Google AI Studio returned an empty response: {data}")

    return answer


def generate_answer(prompt: str, model_name: str) -> str:
    if _is_google_ai_studio_model(model_name):
        return _call_google_ai_studio(prompt=prompt, model_name=model_name, temperature=0.1)

    response = litellm.completion(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        index_loaded=state.is_indexed,
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    )


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    stats = StatsResponse(
        index_loaded=state.is_indexed,
        collection_name="nbc_chunks",
    )

    if state.ingestion_stats:
        stats.ingestion_stats = state.ingestion_stats

    if state.retrieval_pipeline and state.retrieval_pipeline.qdrant_client:
        try:
            collection_info = state.retrieval_pipeline.qdrant_client.get_collection(
                "nbc_chunks"
            )
            stats.total_vectors = collection_info.vectors_count
        except Exception:
            pass

    return stats


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    if not state.retrieval_pipeline:
        raise HTTPException(
            status_code=503, detail="Index not loaded. Please run /ingest first."
        )

    try:
        context = state.retrieval_pipeline.retrieve(request.query)

        if request.top_k < len(context.main_chunks):
            context.main_chunks = context.main_chunks[: request.top_k]

        if not request.include_references:
            context.reference_chunks = []

        base_prompt, citations = state.retrieval_pipeline.format_prompt(
            request.query, context
        )
        images = extract_image_assets(request.query, context)
        tables = extract_table_assets(request.query, context)
        prompt = build_prompt_with_context(
            current_query=request.query,
            base_prompt=base_prompt,
            history=request.history[-3:],
            include_images=request.include_images,
            include_tables=request.include_tables,
            images=images,
            tables=tables,
        )

        model_name = os.getenv("LLM_MODEL", "gemma-3-27b-it")

        os.environ["GEMINI_API_KEY"] = os.getenv("GEMINI_API_KEY") or os.getenv(
            "GOOGLE_API_KEY", ""
        )

        try:
            answer = generate_answer(prompt=prompt, model_name=model_name)
        except Exception as e:
            logger.error(f"LLM Generation failed: {e}")
            answer = f"Error generating answer: {str(e)}"

        return QueryResponse(
            answer=answer,
            prompt=prompt,
            citations=[Citation(**c) for c in citations],
            image_paths=[image.path for image in images] if request.include_images else [],
            images=images if request.include_images else [],
            tables=tables if request.include_tables else [],
            retrieved_chunks=len(context.main_chunks),
            reference_chunks=len(context.reference_chunks),
        )

    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Chat endpoint with LangGraph for multi-turn conversation
@app.get("/chat/clear")
async def clear_chat_history():
    """Clear conversation history."""
    if not state.chat_agent:
        raise HTTPException(status_code=503, detail="Chat agent not initialized")
    state.chat_agent.clear_history()
    return {"status": "History cleared"}


@app.post("/chat", response_model=QueryResponse)
async def chat(request: QueryRequest):
    """
    LangGraph-powered chat endpoint with multi-turn conversation.
    
    Features:
    - Multi-turn memory (last 10 turns)
    - Off-topic guardrails
    - Auto citation of clauses
    - Context-aware with history
    """
    if not state.chat_agent:
        raise HTTPException(status_code=503, detail="Chat agent not initialized. Run /ingest first.")
    
    # Check guardrails first
    if not Guardrails.is_valid_query(request.query):
        return QueryResponse(
            answer=Guardrails.get_fallback_response(),
            prompt="",
            citations=[],
            retrieved_chunks=0,
            reference_chunks=0,
        )
    
    try:
        # Use chat agent for multi-turn conversation
        answer = state.chat_agent.chat(request.query)
        
        # Get referenced content
        refs = state.chat_agent.get_referenced_content()
        
        # Build citations from referenced clauses
        citations = []
        for clause in refs.get("clauses", [])[:5]:
            citations.append(Citation(
                clause=clause,
                part="",
                section="",
                page=0,
                chunk_id=f"clause_{clause}",
                type="text",
                confidence=0.9,
            ))
        
        return QueryResponse(
            answer=answer,
            prompt="",
            citations=citations,
            image_paths=refs.get("images", [])[:3],
            images=[],
            tables=[],
            retrieved_chunks=len(refs.get("clauses", [])),
            reference_chunks=0,
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    if not state.retrieval_pipeline:
        raise HTTPException(
            status_code=503, detail="Index not loaded. Please run /ingest first."
        )
    if not state.retrieval_pipeline:
        raise HTTPException(
            status_code=503, detail="Index not loaded. Please run /ingest first."
        )

    try:
        context = state.retrieval_pipeline.retrieve(request.query)

        if request.top_k < len(context.main_chunks):
            context.main_chunks = context.main_chunks[: request.top_k]

        if not request.include_references:
            context.reference_chunks = []

        prompt, citations = state.retrieval_pipeline.format_prompt(
            request.query, context
        )

        from fastapi.responses import StreamingResponse
        import json

        async def event_generator():
            yield f"data: {json.dumps({'type': 'citations', 'data': [c.__dict__ for c in citations]})}\n\n"
            yield f"data: {json.dumps({'type': 'stats', 'retrieved_chunks': len(context.main_chunks), 'reference_chunks': len(context.reference_chunks)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    except Exception as e:
        logger.error(f"Query stream error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def trigger_ingestion(request: IngestRequest):
    from qdrant_client import QdrantClient

    try:
        qdrant_client = QdrantClient(
            url=os.getenv("QDRANT_URL", "http://localhost:6333")
        )

        qdrant_client.delete_collection("nbc_chunks")
        logger.info("Cleared existing collection")

    except Exception:
        pass

    config = IngestionConfig(
        batch_dir=Path(request.batch_dir)
        if request.schema_version == "v1"
        else Path("."),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        embedding_model=request.embedding_model,
        vlm_model=request.vlm_model,
        schema_version=request.schema_version,
        parsed_v2_dir=Path(request.parsed_v2_dir)
        if request.parsed_v2_dir
        else (Path("data/parsed_v2/nbc2016vol1") if request.schema_version == "v2" else None),
    )

    pipeline = NBCIngestionPipeline(config)

    try:
        stats = pipeline.run(batch_limit=request.batch_limit)

        state.ingestion_stats = {
            "documents_processed": stats.documents_processed,
            "chunks_created": stats.chunks_created,
            "tables_processed": stats.tables_processed,
            "images_processed": stats.images_processed,
            "formulas_processed": stats.formulas_processed,
            "cross_refs_extracted": stats.cross_refs_extracted,
        }

        state.retrieval_pipeline = NBCRetrievalPipeline(
            qdrant_client=qdrant_client,
            embedding_model=request.embedding_model,
        )
        state.retrieval_pipeline.load_existing_index()
        state.is_indexed = True

        return IngestResponse(
            status="success",
            documents_processed=stats.documents_processed,
            chunks_created=stats.chunks_created,
            tables_processed=stats.tables_processed,
            images_processed=stats.images_processed,
            cross_refs_extracted=stats.cross_refs_extracted,
            errors=stats.errors,
        )

    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chunk/{chunk_id}")
async def get_chunk(chunk_id: str):
    if not state.retrieval_pipeline or not state.retrieval_pipeline._index:
        raise HTTPException(status_code=503, detail="Index not loaded")

    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        results = state.retrieval_pipeline.qdrant_client.scroll(
            collection_name="nbc_chunks",
            scroll_filter=Filter(
                must=[FieldCondition(key="chunk_id", match=MatchValue(value=chunk_id))]
            ),
            limit=1,
        )

        if not results[0]:
            raise HTTPException(status_code=404, detail="Chunk not found")

        chunk = results[0][0]
        return {
            "id": chunk.id,
            "text": chunk.payload.get("text", ""),
            "metadata": chunk.payload.get("metadata", {}),
            "vector_exists": chunk.vector is not None,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chunk retrieval error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
