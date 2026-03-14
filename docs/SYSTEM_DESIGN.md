# System Design

This document describes the high-level system design of the **PDF Q&A RAG application**.

The goal of the system is to allow users to upload PDF documents and ask questions about their content using an AI-powered retrieval pipeline.

---

# High-Level Architecture

```mermaid
flowchart TB

User --> UI

subgraph Frontend
UI[Streamlit UI]
end

subgraph API
FastAPI
RAGService
end

subgraph AI
LLM[Ollama LLM]
EmbeddingService
end

subgraph Storage
Qdrant[(Vector DB)]
end

UI --> FastAPI
FastAPI --> RAGService
RAGService --> Qdrant
RAGService --> LLM
FastAPI --> EmbeddingService
```

---

# System Responsibilities

| Layer       | Responsibility                                   |
| ----------- | ------------------------------------------------ |
| UI          | User interface for document upload and questions |
| API         | Request handling and orchestration               |
| RAG Service | Retrieval-Augmented Generation pipeline          |
| Vector DB   | Storage and similarity search                    |
| LLM         | Natural language answer generation               |

---

# Data Flow

```mermaid
flowchart LR

User --> Question
Question --> Embedding
Embedding --> VectorSearch
VectorSearch --> Context
Context --> LLM
LLM --> Answer
Answer --> User
```

---
