"""Tests for the Qdrant vector store: CRUD, retry, and error handling."""

from unittest.mock import MagicMock, patch

import pytest

from api.exceptions import VectorStoreError, VectorStoreUnavailableError
from api.repositories.qdrant_repository import VectorStore

pytestmark = pytest.mark.unit


@pytest.fixture
def mock_client():
    client = MagicMock()
    client.collection_exists.return_value = False
    return client


@pytest.fixture
def store(mock_client):
    return VectorStore(client=mock_client, collection_name="test_col")


class TestEnsureCollection:
    def test_creates_collection_when_missing(self, store, mock_client):
        mock_client.collection_exists.return_value = False
        store.ensure_collection(vector_size=768)
        mock_client.create_collection.assert_called_once()
        args = mock_client.create_collection.call_args
        assert args.kwargs["collection_name"] == "test_col"

    def test_skips_creation_when_exists(self, store, mock_client):
        mock_client.collection_exists.return_value = True
        store.ensure_collection(vector_size=768)
        mock_client.create_collection.assert_not_called()

    def test_idempotent_after_first_call(self, store, mock_client):
        mock_client.collection_exists.return_value = False
        store.ensure_collection(vector_size=768)
        store.ensure_collection(vector_size=768)
        mock_client.create_collection.assert_called_once()


class TestUpsertChunks:
    def test_upserts_correct_number_of_points(self, store, mock_client):
        texts = ["chunk 1", "chunk 2", "chunk 3"]
        vectors = [[0.1] * 768, [0.2] * 768, [0.3] * 768]
        payloads = [{"source": "a.pdf"}, {"source": "a.pdf"}, {"source": "a.pdf"}]

        next_id = store.upsert_chunks(texts, vectors, payloads, start_id=0)

        assert next_id == 3
        mock_client.upsert.assert_called_once()
        points = mock_client.upsert.call_args.kwargs["points"]
        assert len(points) == 3

    def test_point_ids_start_from_offset(self, store, mock_client):
        texts = ["chunk"]
        vectors = [[0.1] * 768]
        payloads = [{"source": "b.pdf"}]

        next_id = store.upsert_chunks(texts, vectors, payloads, start_id=10)

        assert next_id == 11
        points = mock_client.upsert.call_args.kwargs["points"]
        assert points[0].id == 10

    def test_payload_includes_text(self, store, mock_client):
        texts = ["hello world"]
        vectors = [[0.1] * 768]
        payloads = [{"source": "c.pdf", "page": 1}]

        store.upsert_chunks(texts, vectors, payloads, start_id=0)

        points = mock_client.upsert.call_args.kwargs["points"]
        assert points[0].payload["text"] == "hello world"
        assert points[0].payload["source"] == "c.pdf"
        assert points[0].payload["page"] == 1

    def test_batches_large_upserts(self, store, mock_client):
        n = 250
        texts = [f"chunk {i}" for i in range(n)]
        vectors = [[0.1] * 768 for _ in range(n)]
        payloads = [{"source": "big.pdf"} for _ in range(n)]

        next_id = store.upsert_chunks(texts, vectors, payloads, start_id=0, batch_size=100)

        assert next_id == 250
        assert mock_client.upsert.call_count == 3

    def test_single_batch_when_small(self, store, mock_client):
        texts = ["chunk 1", "chunk 2"]
        vectors = [[0.1] * 768, [0.2] * 768]
        payloads = [{"source": "a.pdf"}, {"source": "a.pdf"}]

        store.upsert_chunks(texts, vectors, payloads, start_id=0, batch_size=100)
        mock_client.upsert.assert_called_once()


class TestUpsertRetry:
    @patch("api.repositories.qdrant_repository.time.sleep")
    def test_retries_on_connection_error(self, mock_sleep, store, mock_client):
        mock_client.upsert.side_effect = [ConnectionError("connection refused"), None]

        store.upsert_chunks(["text"], [[0.1] * 768], [{"source": "a.pdf"}], start_id=0)
        assert mock_client.upsert.call_count == 2

    @patch("api.repositories.qdrant_repository.time.sleep")
    def test_raises_unavailable_after_retries(self, mock_sleep, store, mock_client):
        mock_client.upsert.side_effect = ConnectionError("connection refused")

        with pytest.raises(VectorStoreUnavailableError):
            store.upsert_chunks(["text"], [[0.1] * 768], [{"source": "a.pdf"}], start_id=0)

    def test_raises_error_on_non_transient(self, store, mock_client):
        mock_client.upsert.side_effect = ValueError("invalid data")

        with pytest.raises(VectorStoreError):
            store.upsert_chunks(["text"], [[0.1] * 768], [{"source": "a.pdf"}], start_id=0)


class TestSearch:
    def test_returns_formatted_results(self, store, mock_client):
        hit = MagicMock()
        hit.payload = {"text": "found text", "source": "doc.pdf", "page": 3, "document_id": "xyz"}
        hit.score = 0.92
        mock_client.query_points.return_value = MagicMock(points=[hit])

        results = store.search([0.1] * 768, top_k=5)

        assert len(results) == 1
        assert results[0]["text"] == "found text"
        assert results[0]["source"] == "doc.pdf"
        assert results[0]["page"] == 3
        assert results[0]["score"] == 0.92

    def test_empty_results(self, store, mock_client):
        mock_client.query_points.return_value = MagicMock(points=[])
        results = store.search([0.1] * 768)
        assert results == []


class TestSearchRetry:
    @patch("api.repositories.qdrant_repository.time.sleep")
    def test_search_retries_on_timeout(self, mock_sleep, store, mock_client):
        hit = MagicMock()
        hit.payload = {"text": "ok", "source": "a.pdf", "page": None, "document_id": "x"}
        hit.score = 0.9

        mock_client.query_points.side_effect = [
            TimeoutError("timeout"),
            MagicMock(points=[hit]),
        ]

        results = store.search([0.1] * 768)
        assert len(results) == 1
        assert mock_client.query_points.call_count == 2


class TestCount:
    def test_returns_count(self, store, mock_client):
        mock_client.count.return_value = MagicMock(count=42)
        assert store.count() == 42

    def test_returns_zero_on_error(self, store, mock_client):
        mock_client.count.side_effect = Exception("connection failed")
        assert store.count() == 0
