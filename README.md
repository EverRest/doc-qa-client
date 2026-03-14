# Document Q&A MVP

AI-powered question answering over uploaded documents using **Retrieval-Augmented Generation (RAG)**.

Upload a document, the system extracts text, splits it into chunks, generates vector embeddings, stores them in a vector database, and lets you ask natural-language questions — with source citations.

## Features

- **Multi-format support** — PDF, DOCX, PPTX, XLSX, HTML, CSV, RTF, EPUB, ODT, JSON, XML, Markdown, and more (21 formats total)
- **RAG pipeline** — semantic search over document chunks + LLM-generated answers
- **Multi-Query Retrieval** — expands vague questions into 5 diverse sub-queries for better recall
- **Source citations** — every answer references the exact document and page/section it came from
- **Streaming responses** — ChatGPT-like typing effect via Server-Sent Events
- **Simple UI** — Streamlit chat interface with file upload, document list, and conversation history
- **REST API** — FastAPI with `/upload`, `/ask`, `/ask/stream`, `/documents`, `/health` endpoints
- **Fully tested** — 99 unit tests covering all modules

## Architecture

```
User → Streamlit (port 8501) → FastAPI (port 8000) → Qdrant (port 6333)
                                                   → Ollama (port 11434)
```

| Service    | Role                          | Port  |
| ---------- | ----------------------------- | ----- |
| Streamlit  | Chat UI + file upload         | 8501  |
| FastAPI    | API + RAG orchestration       | 8000  |
| Qdrant     | Vector database               | 6333  |
| Ollama     | LLM inference + embeddings    | 11434 |

### RAG Pipeline

```
Upload → Extract text → Clean → Chunk (500 tokens, 100 overlap) → Embed (nomic-embed-text) → Store in Qdrant
Ask    → [Expand to 5+ queries] → Embed each → Search each → Merge & dedup → Rank → Budget → LLM answer → Stream
```

## Supported File Formats

| Category     | Formats                                                    |
| ------------ | ---------------------------------------------------------- |
| Documents    | `.pdf`, `.docx`, `.odt`, `.rtf`                            |
| Presentations| `.pptx`                                                    |
| Spreadsheets | `.xlsx`, `.csv`                                            |
| Web          | `.html`, `.htm`                                            |
| E-books      | `.epub`                                                    |
| Data         | `.json`, `.xml`                                            |
| Text         | `.txt`, `.md`, `.rst`, `.log`                              |
| Config       | `.yaml`, `.yml`, `.ini`, `.cfg`, `.toml`                   |

## Quick Start

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and Docker Compose
- [Ollama](https://ollama.ai/) running locally with required models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 1. Clone and configure

```bash
git clone https://github.com/yourname/pdf-qa-mvp.git
cd doc-qa-mvp
cp .env.example .env
```

### 2. Run with Docker Compose

```bash
docker compose up --build
```

This starts Qdrant, FastAPI backend, and Streamlit frontend. Open the UI at:

```
http://localhost:8501
```

### 3. Or run locally (development)

Start Qdrant:

```bash
docker run -d -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest
```

In two separate terminals:

```bash
# Terminal 1: Backend
make run-backend

# Terminal 2: Frontend
make run-frontend
```

## Usage

### Via UI (Streamlit)

1. Open `http://localhost:8501`
2. Upload a document via the sidebar
3. Ask questions in the chat input
4. View answers with source citations

### Via API (curl)

**Upload a document:**

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf"
```

**Ask a question:**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic?"}'
```

**Response:**

```json
{
  "answer": "The document discusses...",
  "sources": [
    {
      "document": "document.pdf",
      "page": 2,
      "excerpt": "...",
      "score": 0.92
    }
  ]
}
```

**Stream answer (SSE):**

```bash
curl -N -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic?"}'
```

**List documents:**

```bash
curl http://localhost:8000/documents
```

**Health check:**

```bash
curl http://localhost:8000/health
```

## Project Structure

```
pdf-qa-mvp/
├── src/pdf_qa/
│   ├── __init__.py
│   ├── config.py                 # Pydantic settings from env
│   ├── document_processing.py    # Multi-format extraction + chunking
│   ├── schemas.py                # API request/response models
│   ├── vector_store.py           # Qdrant wrapper
│   ├── llm.py                    # Ollama LLM wrapper
│   ├── query_expansion.py        # Multi-Query Retrieval (expand + merge)
│   ├── pipeline.py               # RAG pipeline orchestration
│   ├── memory.py                 # Redis-backed conversation memory
│   ├── exceptions.py             # Custom exception hierarchy
│   ├── logging_config.py         # Structured logging (structlog + JSON)
│   ├── backend.py                # FastAPI application
│   └── frontend.py               # Streamlit UI
├── tests/
│   ├── conftest.py               # Shared fixtures
│   ├── test_backend.py           # API endpoint tests
│   ├── test_config.py            # Configuration tests
│   ├── test_document_processing.py  # Format extraction tests
│   ├── test_llm.py               # LLM service tests
│   ├── test_schemas.py           # Schema validation tests
│   └── test_vector_store.py      # Vector store tests
├── docker-compose.yml
├── Dockerfile
├── Makefile
├── pyproject.toml
├── .env.example
└── README.md
```

## Development

### Available commands

```bash
make help            # Show all commands
make run-backend     # Run FastAPI backend locally
make run-frontend    # Run Streamlit frontend locally
make test            # Run tests
make lint            # Lint with ruff
make format          # Format with ruff
make up              # Start all services in Docker
make down            # Stop all services
make clean           # Remove caches
```

### Running tests

```bash
make test
```

Tests use mocked Qdrant and Ollama clients, so they run in under 2 seconds without any external services.

### Environment variables

| Variable          | Default                          | Description                    |
| ----------------- | -------------------------------- | ------------------------------ |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1`      | Ollama API endpoint            |
| `QDRANT_URL`      | `http://localhost:6333`          | Qdrant server URL              |
| `EMBED_MODEL`     | `nomic-embed-text`               | Embedding model name           |
| `LLM_MODEL`       | `llama3.2`                       | LLM model name                 |
| `COLLECTION_NAME` | `pdf_documents`                  | Qdrant collection name         |
| `API_URL`         | `http://localhost:8000`          | Backend URL (for frontend)     |
| `CHUNK_SIZE`      | `500`                            | Max characters per text chunk  |
| `CHUNK_OVERLAP`   | `50`                             | Overlap between chunks         |
| `TOP_K`           | `5`                              | Number of search results       |
| `MULTI_QUERY_ENABLED` | `true`                       | Expand questions into sub-queries |
| `MULTI_QUERY_COUNT`   | `5`                          | Number of alternative queries  |

## Tech Stack

- **FastAPI** — async REST API
- **Streamlit** — interactive UI
- **Qdrant** — vector similarity search
- **Ollama** — local LLM inference
- **PyMuPDF** — PDF extraction
- **python-docx** — DOCX extraction
- **python-pptx** — PPTX extraction
- **openpyxl** — XLSX extraction
- **BeautifulSoup4** — HTML/EPUB parsing
- **Pydantic** — data validation
- **Docker Compose** — deployment

## License

MIT
