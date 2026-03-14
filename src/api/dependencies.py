"""Shared application state and service singletons.

Avoids circular imports: main.py and routes/* both import from here.
"""

import time

from openai import OpenAI
from qdrant_client import QdrantClient

from api.config import get_settings
from api.logging_config import get_logger
from api.models.response_models import UploadTaskStatus
from api.repositories.qdrant_repository import VectorStore
from api.services.llm_service import LLMService
from api.services.memory_service import ConversationMemory, history_to_messages, trim_history_to_budget

logger = get_logger(__name__)

# ── Global state ──────────────────────────────────────────────────────

documents: dict[str, dict] = {}
upload_tasks: dict[str, UploadTaskStatus] = {}
next_id: int = 0

_llm: LLMService | None = None
_vs: VectorStore | None = None
memory: ConversationMemory | None = None


# ── Service factories ─────────────────────────────────────────────────


def _build_services() -> tuple[LLMService, VectorStore]:
    s = get_settings()
    ollama = OpenAI(base_url=s.ollama_base_url, api_key="ollama")
    qdrant = QdrantClient(url=s.qdrant_url)
    llm_svc = LLMService(
        client=ollama,
        embed_model=s.embed_model,
        llm_model=s.llm_model,
        llm_timeout=s.llm_timeout,
        embed_timeout=s.embed_timeout,
        max_retries=s.max_retries,
    )
    vs = VectorStore(client=qdrant, collection_name=s.collection_name, max_retries=s.max_retries)
    return llm_svc, vs


def get_llm() -> LLMService:
    global _llm, _vs
    if _llm is None:
        _llm, _vs = _build_services()
    return _llm


def get_vs() -> VectorStore:
    global _llm, _vs
    if _vs is None:
        _llm, _vs = _build_services()
    return _vs


def get_memory() -> ConversationMemory | None:
    return memory


# ── Helpers ───────────────────────────────────────────────────────────


def ensure_collection() -> None:
    """Ensure Qdrant collection exists, auto-detecting vector dimension."""
    vs = get_vs()
    if not vs.collection_exists:
        dim = get_llm().get_vector_size()
        vs.ensure_collection(dim)
    else:
        vs.ensure_collection(0)


def get_trimmed_history(session_id: str | None, budget: int) -> list[dict[str, str]]:
    """Load conversation history from Redis, trim to budget, convert to messages."""
    if not session_id or not memory:
        return []
    raw_history = memory.get_history(session_id)
    if not raw_history:
        return []
    trimmed = trim_history_to_budget(raw_history, budget)
    return history_to_messages(trimmed)


def evict_expired_tasks() -> None:
    """Remove completed/failed tasks older than settings.task_ttl."""
    cutoff = time.time() - get_settings().task_ttl
    expired = [
        tid for tid, t in upload_tasks.items()
        if t.status in ("completed", "failed") and t.created_at < cutoff
    ]
    for tid in expired:
        del upload_tasks[tid]
    if expired:
        logger.info("tasks_evicted", count=len(expired))
