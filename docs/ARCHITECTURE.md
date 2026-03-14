# Architecture

This document describes the system architecture of the **PDF Q&A RAG application**.

The system allows users to upload PDF documents and ask questions about their content using a **Retrieval-Augmented Generation (RAG)** pipeline.

---

# System Context

```mermaid
flowchart LR

User --> Streamlit

Streamlit --> FastAPI

FastAPI --> Qdrant
FastAPI --> Ollama
```

### Components

| Component | Description                                    |
| --------- | ---------------------------------------------- |
| Streamlit | Web UI for uploading PDFs and asking questions |
| FastAPI   | Backend API that orchestrates the RAG pipeline |
| Qdrant    | Vector database used for semantic search       |
| Ollama    | Local LLM inference for generating answers     |

---

# Container Architecture

```mermaid
flowchart TB

subgraph Client
User
end

subgraph Frontend
Streamlit
end

subgraph Backend
FastAPI
end

subgraph AI
Ollama
end

subgraph Storage
Qdrant
end

User --> Streamlit
Streamlit --> FastAPI
FastAPI --> Qdrant
FastAPI --> Ollama
```

---

# RAG Pipeline

The system follows a **Retrieval-Augmented Generation** pipeline.

```mermaid
flowchart LR

PDF --> Parser
Parser --> Chunker
Chunker --> Embedding
Embedding --> VectorDB
VectorDB --> Retriever
Retriever --> LLM
LLM --> Answer
```

### Steps

1. PDF document is uploaded
2. Text is extracted from the document
3. Text is split into chunks
4. Embeddings are generated
5. Vectors are stored in Qdrant
6. User question is embedded
7. Relevant chunks are retrieved
8. LLM generates final answer

---

# Document Upload Flow

```mermaid
sequenceDiagram

User->>Streamlit: Upload PDF
Streamlit->>FastAPI: POST /upload
FastAPI->>Parser: Extract text
Parser->>Chunker: Split text
Chunker->>Embedding: Generate vectors
Embedding->>Qdrant: Store vectors
FastAPI-->>Streamlit: Upload complete
```

---

# Question Answer Flow

```mermaid
sequenceDiagram

User->>Streamlit: Ask question
Streamlit->>FastAPI: POST /ask

FastAPI->>Embedding: Embed question
Embedding-->>FastAPI: Vector

FastAPI->>Qdrant: Vector search
Qdrant-->>FastAPI: Relevant chunks

FastAPI->>Ollama: Generate answer
Ollama-->>FastAPI: LLM response

FastAPI-->>Streamlit: JSON answer
Streamlit-->>User: Display result
```

---

# Technology Stack

| Technology | Role             |
| ---------- | ---------------- |
| FastAPI    | Backend API      |
| Streamlit  | User interface   |
| Qdrant     | Vector database  |
| Ollama     | LLM inference    |
| Docker     | Containerization |

---

# Future Improvements

Possible architectural improvements:

* Hybrid search (BM25 + vector search)
* Reranking with cross-encoder models
* Response streaming
* Document metadata filtering
* Authentication
* Multi-user document collections
