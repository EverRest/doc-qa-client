"""Configuration via environment variables with pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ConfigDict, Field
from pydantic_settings import BaseSettings

_project_root = Path(__file__).resolve().parent.parent.parent
load_dotenv(_project_root / ".env")


class Settings(BaseSettings):
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    embed_model: str = Field(default="nomic-embed-text")
    llm_model: str = Field(default="llama3.2")
    qdrant_url: str = Field(default="http://localhost:6333")
    collection_name: str = Field(default="pdf_documents")
    api_url: str = Field(default="http://localhost:8000")

    chunk_size: int = Field(default=500)
    chunk_overlap: int = Field(default=100)
    top_k: int = Field(default=5)

    # Context window budget: max tokens of retrieved context to send to LLM.
    # llama3.2 has 4096 context window; 3500 leaves room for system prompt + question + answer.
    context_budget: int = Field(default=3500)
    # Minimum cosine similarity score to keep a chunk (filters noise)
    min_score: float = Field(default=0.3)

    # Redis for conversation memory
    redis_url: str = Field(default="redis://localhost:6379/0")
    # Window memory: max messages to keep per session (user + assistant turns combined)
    memory_window: int = Field(default=20)
    # Token budget carved out of context_budget for conversation history
    history_token_budget: int = Field(default=800)
    # Session TTL in seconds (default 1 hour)
    session_ttl: int = Field(default=3600)

    # Multi-Query Retrieval: expand user question into N diverse sub-queries
    multi_query_enabled: bool = Field(default=True)
    multi_query_count: int = Field(default=5)

    # Timeouts & retries for external calls (Ollama, Qdrant)
    llm_timeout: float = Field(default=30.0)
    embed_timeout: float = Field(default=30.0)
    max_retries: int = Field(default=3)

    # Upload processing batch sizes
    embed_batch_size: int = Field(default=32)
    upsert_batch_size: int = Field(default=100)

    # How long to keep finished upload tasks in memory (seconds, default 30 days)
    task_ttl: int = Field(default=30 * 24 * 60 * 60)

    debug: bool = Field(default=False)

    model_config = ConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
