# Architecture Decisions

This document records important technical decisions made during the development of the system.

Recording decisions helps future contributors understand why specific technologies and approaches were chosen.

---

# Decision 1 — FastAPI for Backend

### Alternatives considered

* Flask
* Django
* Node.js

### Reason

FastAPI provides:

* high performance
* automatic OpenAPI documentation
* async support
* strong typing

---

# Decision 2 — Qdrant for Vector Database

### Alternatives considered

* Pinecone
* Weaviate
* FAISS

### Reason

Qdrant was selected because:

* open-source
* easy Docker deployment
* fast vector search
* good Python support

---

# Decision 3 — Ollama for Local LLM

### Alternatives considered

* OpenAI API
* HuggingFace inference
* local transformers

### Reason

Ollama allows:

* local LLM inference
* no external API cost
* simple deployment

---

# Decision 4 — Streamlit for UI

### Alternatives considered

* React
* Vue
* Gradio

### Reason

Streamlit enables:

* rapid prototyping
* minimal frontend code
* fast iteration

---

# Decision 5 — Docker for Deployment

### Alternatives considered

* local Python environment
* virtual machines

### Reason

Docker provides:

* reproducible environments
* easy onboarding
* consistent deployment

---

# Future Architectural Decisions

Possible improvements:

* authentication system
* multi-user document collections
* distributed vector database
* streaming LLM responses
* hybrid search pipeline
