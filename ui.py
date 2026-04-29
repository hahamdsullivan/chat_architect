"""
NBC 2016 RAG System - Streamlit UI

Chat interface for querying the NBC 2016 building code.
"""

import streamlit as st
import requests
import json
import re
from typing import List, Dict, Optional

API_BASE = "http://localhost:8000"
QUERY_TIMEOUT_SECONDS = 120
VISUAL_REQUEST_PATTERN = re.compile(
    r"\b(image|images|diagram|diagrams|figure|figures|table|tables|show|visual|sketch)\b",
    re.IGNORECASE,
)
TABLE_REQUEST_PATTERN = re.compile(r"\b(table|tables)\b", re.IGNORECASE)


def check_health() -> Dict:
    try:
        return requests.get(f"{API_BASE}/health", timeout=5).json()
    except Exception:
        return {"status": "error", "index_loaded": False}


def should_include_visuals(query: str) -> bool:
    return bool(VISUAL_REQUEST_PATTERN.search(query))


def should_include_tables(query: str) -> bool:
    return bool(TABLE_REQUEST_PATTERN.search(query))


def build_history(messages: List[Dict], max_turns: int = 3) -> List[Dict]:
    return [
        {"role": message["role"], "content": message["content"]}
        for message in messages[-(max_turns * 2) :]
    ]


def render_assets(message: Dict) -> None:
    if message.get("images"):
        st.markdown("### Images / Diagrams")
        for image in message["images"]:
            figure_label = (
                f"Figure {image['figure_number']}"
                if image.get("figure_number")
                else "Relevant Figure"
            )
            caption = (
                f"{figure_label} | {image['caption']} | Page {image['page']}"
            )
            st.image(image["path"], caption=caption)

    if message.get("tables"):
        st.markdown("### Tables")
        for table in message["tables"]:
            table_label = (
                f"Table {table['table_number']}"
                if table.get("table_number")
                else "Relevant Table"
            )
            st.caption(
                f"{table_label} | {table['caption']} | Clause {table['clause']} | Page {table['page']}"
            )
            st.markdown(table["markdown"])


def query_rag(
    query: str,
    top_k: int = 10,
    include_references: bool = True,
    history: Optional[List[Dict]] = None,
    include_visuals: bool = False,
    include_tables: bool = False,
) -> Dict:
    response = requests.post(
        f"{API_BASE}/query",
        json={
            "query": query,
            "top_k": top_k,
            "include_references": include_references,
            "include_images": include_visuals,
            "include_tables": include_tables,
            "history": history or [],
        },
        timeout=QUERY_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def trigger_ingestion(
    batch_dir: str = "data/parsed_docs/nbc2016vol1_batches",
    batch_limit: Optional[int] = None,
    vlm_model: Optional[str] = None,
) -> Dict:
    response = requests.post(
        f"{API_BASE}/ingest",
        json={
            "batch_dir": batch_dir,
            "batch_limit": batch_limit,
            "vlm_model": vlm_model,
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


def get_stats() -> Dict:
    try:
        return requests.get(f"{API_BASE}/stats", timeout=5).json()
    except Exception:
        return {}


st.set_page_config(
    page_title="NBC 2016 RAG Chat",
    page_icon="🏗️",
    layout="wide",
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "context" not in st.session_state:
    st.session_state.context = None


st.title("🏗️ NBC 2016 Building Code Assistant")

with st.sidebar:
    st.header("Settings")

    health = check_health()

    if health.get("status") == "error":
        st.error("API Unavailable")
        st.info("Start the API with: `python api.py`")
        st.stop()

    st.success("API Connected" if health.get("status") == "healthy" else "API Error")

    if health.get("index_loaded"):
        st.info("✅ Index Loaded")
    else:
        st.warning("⚠️ No Index")
        if st.button("Run Ingestion", type="primary"):
            with st.spinner("Ingesting documents..."):
                try:
                    result = trigger_ingestion(batch_limit=5)
                    st.success(f"Ingested {result['chunks_created']} chunks")
                    st.rerun()
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    st.divider()

    st.subheader("Query Settings")
    top_k = st.slider("Top-K chunks", 1, 30, 10)
    include_refs = st.checkbox("Include cross-references", value=True)
    include_visuals_toggle = st.checkbox(
        "Auto-include images/diagrams/tables", value=True
    )

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.context = None
        st.rerun()

    st.divider()

    stats = get_stats()
    if stats:
        st.subheader("Index Stats")
        st.metric("Vectors", stats.get("total_vectors", "N/A"))
        if stats.get("ingestion_stats"):
            ing = stats["ingestion_stats"]
            st.caption(f"Documents: {ing.get('documents_processed', 0)}")
            st.caption(f"Tables: {ing.get('tables_processed', 0)}")
            st.caption(f"Images: {ing.get('images_processed', 0)}")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_assets(message)

        if message.get("citations"):
            with st.expander("📚 Citations"):
                for cite in message["citations"]:
                    st.caption(
                        f"**{cite['clause']}** | {cite['part']} | "
                        f"Section {cite['section']} | Page {cite['page']}"
                    )


if prompt := st.chat_input("Ask about building codes..."):
    history = build_history(st.session_state.messages, max_turns=3)
    include_visuals = include_visuals_toggle and should_include_visuals(prompt)
    include_tables = include_visuals_toggle and should_include_tables(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            try:
                result = query_rag(
                    prompt,
                    top_k=top_k,
                    include_references=include_refs,
                    history=history,
                    include_visuals=include_visuals,
                    include_tables=include_tables,
                )

                st.session_state.context = result

                st.markdown("### Retrieved Context")
                st.info(
                    f"Found {result['retrieved_chunks']} chunks + {result['reference_chunks']} references"
                )

                with st.expander("📋 Full Prompt"):
                    st.code(result["prompt"], language="text")

                if result.get("citations"):
                    st.markdown("### Citations")
                    for cite in result["citations"]:
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.caption(f"**Clause {cite['clause']}**")
                        with col2:
                            st.caption(f"{cite['part']}")
                        with col3:
                            st.caption(f"Section {cite['section']}")
                        with col4:
                            st.caption(f"Page {cite['page']}")

                answer = result.get("answer", "No generated answer provided.")
                st.markdown("### Answer")
                st.markdown(answer)
                render_assets(result)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "citations": result.get("citations", []),
                        "image_paths": result.get("image_paths", []),
                        "images": result.get("images", []),
                        "tables": result.get("tables", []),
                    }
                )

            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 503:
                    st.error("Index not loaded. Please run ingestion first.")
                else:
                    st.error(f"Query failed: {e}")
            except Exception as e:
                st.error(f"Error: {e}")
