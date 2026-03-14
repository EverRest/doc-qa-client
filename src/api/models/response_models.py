"""Pydantic models for API response validation."""

from pydantic import BaseModel, Field


class SourceInfo(BaseModel):
    document: str
    page: int | None = None
    excerpt: str
    score: float


class PipelineInfo(BaseModel):
    """Metadata about the RAG pipeline execution."""

    chunks_retrieved: int
    chunks_used: int
    context_tokens: int
    context_budget: int
    queries_used: list[str] = Field(default_factory=list)


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    pipeline: PipelineInfo | None = None


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunks: int
    uploaded_at: str


class HealthResponse(BaseModel):
    status: str
    documents_count: int
    collection_ready: bool


class UploadTaskResponse(BaseModel):
    """Returned immediately from POST /upload (202 Accepted)."""

    task_id: str
    status: str
    filename: str


class UploadTaskStatus(BaseModel):
    """Full status of a background upload task."""

    task_id: str
    status: str  # extracting | chunking | embedding | indexing | completed | failed
    filename: str
    progress: str | None = None
    result: DocumentInfo | None = None
    error: str | None = None
    created_at: float = Field(default_factory=lambda: __import__("time").time())


class ErrorResponse(BaseModel):
    error: str
