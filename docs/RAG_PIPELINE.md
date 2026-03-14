# RAG Pipeline

This document explains the **Retrieval-Augmented Generation pipeline** used in the system.

The pipeline combines:

* document retrieval
* vector search
* large language models

to generate accurate answers grounded in documents.

---

# Pipeline Overview

```mermaid
flowchart LR

Document --> TextExtraction
TextExtraction --> Chunking
Chunking --> Embedding
Embedding --> VectorDatabase
VectorDatabase --> Retrieval
Retrieval --> LLM
LLM --> Answer
```

---

# Step 1 — Document Processing

When a PDF is uploaded:

1. Extract text from the document
2. Clean the extracted content
3. Split text into chunks

Example chunk:

```
Chunk size: 500 tokens
Overlap: 100 tokens
```

Chunking improves retrieval accuracy.

---

# Step 2 — Embedding Generation

Each chunk is converted into a vector representation.

Example embedding model:

```
nomic-embed-text
```

The vector captures the semantic meaning of the text.

---

# Step 3 — Vector Storage

Vectors are stored in the vector database.

Example record:

```
{
    chunk_text,
    embedding_vector,
    metadata
}
```

Metadata may include:

* page number
* document id
* section title

---

# Step 4 — Query Processing

When the user asks a question:

1. Convert question into embedding
2. Perform vector similarity search
3. Retrieve top relevant chunks

Example:

```
top_k = 5
```

---

# Step 5 — Context Construction

Retrieved chunks are combined into a prompt.

Example prompt:

```
Context:
[chunk1]
[chunk2]

Question:
What is the main topic?
```

---

# Step 6 — Answer Generation

The prompt is sent to the language model.

The LLM generates a final answer based on:

* retrieved context
* user question

---

# Final Result

The system returns:

```
{
   answer,
   sources
}
```

This ensures the answer is **grounded in the document**.

---

# Future Improvements

Possible RAG improvements:

* hybrid search (BM25 + vector)
* reranking models
* context compression
* multi-document retrieval
* streaming responses
