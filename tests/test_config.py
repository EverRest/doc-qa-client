"""Tests for configuration module."""

from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit


class TestSettings:
    def test_default_values(self):
        with patch.dict("os.environ", {}, clear=True):
            from api.config import Settings

            s = Settings()
            assert s.ollama_base_url == "http://localhost:11434/v1"
            assert s.qdrant_url == "http://localhost:6333"
            assert s.embed_model == "nomic-embed-text"
            assert s.llm_model == "llama3.2"
            assert s.collection_name == "pdf_documents"
            assert s.chunk_size == 500
            assert s.chunk_overlap == 100
            assert s.top_k == 5
            assert s.context_budget == 3500
            assert s.min_score == 0.3
            assert s.redis_url == "redis://localhost:6379/0"
            assert s.memory_window == 20
            assert s.history_token_budget == 800
            assert s.session_ttl == 3600
            assert s.multi_query_enabled is True
            assert s.multi_query_count == 5
            assert s.llm_timeout == 30.0
            assert s.embed_timeout == 30.0
            assert s.max_retries == 3
            assert s.embed_batch_size == 32
            assert s.upsert_batch_size == 100
            assert s.task_ttl == 30 * 24 * 60 * 60
            assert s.debug is False

    def test_env_override(self):
        env = {
            "OLLAMA_BASE_URL": "http://custom:11434/v1",
            "LLM_MODEL": "mistral",
            "CHUNK_SIZE": "1000",
        }
        with patch.dict("os.environ", env, clear=False):
            from api.config import Settings

            s = Settings()
            assert s.ollama_base_url == "http://custom:11434/v1"
            assert s.llm_model == "mistral"
            assert s.chunk_size == 1000

    def test_api_url_default(self):
        from api.config import Settings

        s = Settings()
        assert s.api_url == "http://localhost:8000"
