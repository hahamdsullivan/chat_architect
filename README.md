# NBC 2016 RAG Chatbot

AI-powered chatbot for the National Building Code of India 2016 (NBC 2016). Built with LangGraph, Qdrant, and Neo4j.

## Features

- **Hybrid Search**: Dense + sparse vector search via Qdrant
- **Multi-turn Conversation**: LangGraph with 10-turn memory
- **Guardrails**: Off-topic detection for NBC-related queries
- **Clause Citation**: References NBC clauses in answers
- **Graph Traversal**: Neo4j for cross-reference expansion

## Architecture

```
User → API → LangGraph Agent → Qdrant (vectors) + Neo4j (graph) → LLM → Response
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- OpenAI API key (or configure alternative LLM)

### Run with Docker

```bash
# Start services
docker compose up -d

# API at http://localhost:8000
# UI at http://localhost:8501
```

### Manual Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Start Qdrant + Neo4j
docker compose up -d qdrant neo4j

# Ingest documents
python scripts/ingest.py --schema v2 --parsed-v2-dir data/parsed_v2/nbc2016vol1

# Run API
python api.py

# Or run UI
streamlit run ui.py
```

## Environment Variables

Create `.env`:

```
OPENAI_API_KEY=sk-...
QDRANT_URL=http://localhost:6333
NEO4J_URI=bolt://localhost:7687
NEO4J_PASSWORD=password
CHAT_MODEL=gpt-4o
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| POST /query | Single query (no memory) |
| POST /chat | Multi-turn chat with memory |
| GET /chat/clear | Clear conversation history |
| POST /ingest | Index documents |
| GET /health | Health check |
| GET /stats | Index statistics |

## Project Structure

```
chat_architect/
├── api.py              # FastAPI application
├── ui.py              # Streamlit UI
├── scripts/
│   ├── ingest.py     # Document ingestion
│   ├── retrieval_pipeline.py  # Qdrant + Neo4j retrieval
│   └── chat_agent.py # LangGraph chat agent
├── data/
│   └── parsed_v2/   # Indexed documents
├── docker-compose.yml # Services
└── requirements.txt # Dependencies
```

## License

MIT License