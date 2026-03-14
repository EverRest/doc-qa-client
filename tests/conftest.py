"""Shared fixtures for all tests."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.logging_config import setup_logging

setup_logging("WARNING")


@pytest.fixture
def mock_ollama():
    """Mock OpenAI client (Ollama) with predictable responses."""
    client = MagicMock()

    embed_resp = MagicMock()
    embed_item = MagicMock()
    embed_item.embedding = [0.1] * 768
    embed_resp.data = [embed_item]
    client.embeddings.create.return_value = embed_resp

    chat_resp = MagicMock()
    chat_resp.choices = [MagicMock()]
    chat_resp.choices[0].message.content = "This is a test answer based on the provided context."
    client.chat.completions.create.return_value = chat_resp

    return client


@pytest.fixture
def mock_qdrant():
    """Mock QdrantClient with in-memory behavior."""
    client = MagicMock()
    client.collection_exists.return_value = True
    client.count.return_value = MagicMock(count=0)

    search_result = MagicMock()
    hit = MagicMock()
    hit.payload = {
        "text": "Sample chunk text about the document topic.",
        "source": "test.pdf",
        "page": 1,
        "document_id": "abc-123",
    }
    hit.score = 0.95
    search_result.points = [hit]
    client.query_points.return_value = search_result

    return client


@pytest.fixture
def mock_memory():
    """Mock ConversationMemory that stores messages in-memory for tests."""
    mem = MagicMock()
    mem.available = True
    mem.get_history.return_value = []
    mem.get_session_ids.return_value = []
    return mem


@pytest.fixture
def api_client(mock_ollama, mock_qdrant, mock_memory):
    """FastAPI test client with mocked external services and patched sleep."""
    from api.repositories.qdrant_repository import VectorStore
    from api.services.llm_service import LLMService

    settings = MagicMock()
    settings.ollama_base_url = "http://localhost:11434/v1"
    settings.qdrant_url = "http://localhost:6333"
    settings.redis_url = "redis://localhost:6379/0"
    settings.embed_model = "nomic-embed-text"
    settings.llm_model = "llama3.2"
    settings.collection_name = "test_collection"
    settings.chunk_size = 500
    settings.chunk_overlap = 100
    settings.top_k = 5
    settings.context_budget = 3500
    settings.min_score = 0.0
    settings.memory_window = 20
    settings.history_token_budget = 800
    settings.session_ttl = 3600
    settings.multi_query_enabled = False
    settings.multi_query_count = 5
    settings.llm_timeout = 30.0
    settings.embed_timeout = 30.0
    settings.max_retries = 3
    settings.embed_batch_size = 32
    settings.upsert_batch_size = 100
    settings.task_ttl = 30 * 24 * 60 * 60
    settings.debug = False

    llm_svc = LLMService(client=mock_ollama, embed_model="nomic-embed-text", llm_model="llama3.2")
    vs = VectorStore(client=mock_qdrant, collection_name="test_collection")

    with (
        patch("api.dependencies._build_services", return_value=(llm_svc, vs)),
        patch("api.dependencies.get_settings", return_value=settings),
        patch("api.routes.upload.get_settings", return_value=settings),
        patch("api.routes.ask.get_settings", return_value=settings),
        patch("api.main.get_settings", return_value=settings),
        patch("api.main.ConversationMemory", return_value=mock_memory),
        patch("api.services.llm_service.time.sleep"),
        patch("api.repositories.qdrant_repository.time.sleep"),
    ):
        import api.dependencies as deps

        deps._llm = None
        deps._vs = None
        deps.memory = mock_memory
        deps.next_id = 0
        deps.documents.clear()
        deps.upload_tasks.clear()

        from api.main import app

        yield TestClient(app, raise_server_exceptions=False)

        deps._llm = None
        deps._vs = None
        deps.memory = None
