# Demo Guide

This document describes how to demonstrate the **PDF Q&A system**.

The full demo takes approximately **3 minutes**.

---

# Demo Goal

Show how the system:

1. Uploads PDF documents
2. Indexes their content
3. Allows natural language questions
4. Generates answers using an LLM

---

# Demo Script

## Step 1 — Introduction

Example script:

> This project is an AI-powered PDF Q&A system that allows users to upload documents and ask questions about their content using a Retrieval-Augmented Generation pipeline.

---

## Step 2 — Upload Document

1. Open the web interface

```
http://localhost:8501
```

2. Upload a PDF file.

Explain:

> When the document is uploaded, the backend extracts the text, splits it into chunks, generates embeddings, and stores them in the vector database.

---

## Step 3 — Ask Question

Example question:

```
What is the main topic of this document?
```

Explain:

> The system converts the question into a vector embedding, searches for the most relevant text chunks in the vector database, and sends the context to the LLM.

---

## Step 4 — Generated Answer

Show the generated response in the UI.

Explain:

> The LLM uses the retrieved context to generate an accurate answer grounded in the document.

---

# Architecture Explanation

During the demo you can briefly explain the architecture.

```
User → Streamlit → FastAPI → Qdrant / Ollama
```

* Streamlit provides the user interface
* FastAPI orchestrates the pipeline
* Qdrant performs vector similarity search
* Ollama runs the language model

---

# Demo Tips

For a good demo:

* Use a small PDF (2–5 pages)
* Ask simple questions first
* Show multiple questions
* Explain the architecture briefly

---

# Optional Demo Recording

You can record a demo video using:

* OBS Studio
* Loom
* Screen Studio

Upload it to the repository:

```
/docs/demo.mp4
```

or embed it in the README.
