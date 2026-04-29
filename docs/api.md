# NBC 2016 RAG API Documentation

## Quick Start

### 1. Start Infrastructure
```bash
docker-compose up -d
```

### 2. Start API Server
```bash
python api.py
```

### 3. Start UI
```bash
streamlit run ui.py --server.port 8501
```

Or use `run.bat` for automated startup.

## API Endpoints

### Health Check
```
GET /health
```
Returns API status and service connections.

### Query RAG
```
POST /query
{
  "query": "What are fire safety requirements for high-rise buildings?",
  "top_k": 10,
  "include_references": true,
  "include_images": false
}
```
Returns retrieved context and citations.

### Trigger Ingestion
```
POST /ingest
{
  "batch_dir": "data/parsed_docs/nbc2016vol1_batches",
  "batch_limit": 5,
  "vlm_model": null,
  "embedding_model": "BAAI/bge-m3"
}
```
Ingests documents into Qdrant.

### Get Stats
```
GET /stats
```
Returns index statistics.

### Get Chunk
```
GET /chunk/{chunk_id}
```
Retrieve specific chunk by ID.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection URI |
| `NEO4J_PASSWORD` | `password` | Neo4j password |

## Example Usage

### Python Client
```python
import requests

# Query
response = requests.post("http://localhost:8000/query", json={
    "query": "minimum ceiling height for residential buildings"
})
data = response.json()
print(data["citations"])

# Ingest
response = requests.post("http://localhost:8000/ingest", json={
    "batch_limit": 10
})
```

### cURL
```bash
# Health check
curl http://localhost:8000/health

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "fire exit requirements"}'

# Ingest
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"batch_limit": 5}'
```

## API Documentation

Interactive API docs available at: http://localhost:8000/docs (Swagger UI)