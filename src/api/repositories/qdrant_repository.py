"""Qdrant vector store with structured logging and retry on transient errors."""

import time

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from api.exceptions import VectorStoreError, VectorStoreUnavailableError
from api.logging_config import get_logger

logger = get_logger(__name__)

RETRY_BASE_DELAY = 0.5


def _is_transient(exc: Exception) -> bool:
    """Check if a Qdrant error is likely transient (connection, timeout)."""
    transient_markers = ("connection", "timeout", "unavailable", "reset", "refused", "broken pipe")
    msg = str(exc).lower()
    return any(m in msg for m in transient_markers)


def _retry_qdrant(func, operation: str, max_retries: int = 3):
    """Execute a Qdrant operation with retry on transient errors."""
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            if _is_transient(exc) and attempt < max_retries:
                delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    "qdrant_retry",
                    operation=operation,
                    attempt=attempt,
                    max_retries=max_retries,
                    delay_s=delay,
                    error=str(exc),
                )
                time.sleep(delay)
            elif _is_transient(exc):
                logger.error("qdrant_retries_exhausted", operation=operation, attempts=max_retries, error=str(exc))
                raise VectorStoreUnavailableError(
                    f"Qdrant unreachable after {max_retries} retries: {exc}"
                ) from exc
            else:
                logger.error("qdrant_error", operation=operation, error=str(exc))
                raise VectorStoreError(f"Qdrant {operation} failed: {exc}") from exc
    raise last_exc  # type: ignore[misc]


class VectorStore:
    """Wraps QdrantClient with structured logging, retry, and error handling."""

    def __init__(self, client: QdrantClient, collection_name: str, max_retries: int = 3):
        self._client = client
        self._collection = collection_name
        self._max_retries = max_retries
        self._ready = False

    def ensure_collection(self, vector_size: int) -> None:
        """Create collection if it doesn't exist yet."""
        if self._ready:
            return

        def _check():
            return self._client.collection_exists(self._collection)

        exists = _retry_qdrant(_check, "collection_exists", self._max_retries)
        if not exists:
            def _create():
                self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )

            _retry_qdrant(_create, "create_collection", self._max_retries)
            logger.info("collection_created", collection=self._collection, vector_size=vector_size)

        self._ready = True

    def upsert_chunks(
        self,
        texts: list[str],
        vectors: list[list[float]],
        payloads: list[dict],
        start_id: int = 0,
        batch_size: int = 100,
    ) -> int:
        """Insert text chunks with their embeddings into Qdrant.

        Batches into groups of `batch_size` to stay under Qdrant's payload
        size limit (default 32 MB). Each batch is retried independently.
        """
        all_points = [
            PointStruct(id=start_id + i, vector=vec, payload={**payload, "text": text})
            for i, (text, vec, payload) in enumerate(zip(texts, vectors, payloads, strict=True))
        ]
        start = time.perf_counter()
        total = len(all_points)

        for batch_start in range(0, total, batch_size):
            batch = all_points[batch_start : batch_start + batch_size]

            def _upsert(b=batch):
                self._client.upsert(collection_name=self._collection, points=b)

            _retry_qdrant(_upsert, "upsert", self._max_retries)

        latency = (time.perf_counter() - start) * 1000

        logger.info(
            "qdrant_upsert",
            collection=self._collection,
            points_count=total,
            batches=((total - 1) // batch_size) + 1,
            latency_ms=round(latency, 1),
        )
        return start_id + total

    def search(self, query_vector: list[float], top_k: int = 5) -> list[dict]:
        """Semantic search with retry and structured logging."""
        start = time.perf_counter()

        def _search():
            return self._client.query_points(
                collection_name=self._collection,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )

        results = _retry_qdrant(_search, "search", self._max_retries)
        latency = (time.perf_counter() - start) * 1000

        hits = [
            {
                "text": hit.payload["text"],
                "source": hit.payload.get("source", "unknown"),
                "page": hit.payload.get("page"),
                "document_id": hit.payload.get("document_id"),
                "score": hit.score,
            }
            for hit in results.points
        ]

        logger.info(
            "qdrant_search",
            collection=self._collection,
            top_k=top_k,
            results_count=len(hits),
            top_score=round(hits[0]["score"], 4) if hits else 0,
            latency_ms=round(latency, 1),
        )
        return hits

    def count(self) -> int:
        """Return total number of points in the collection."""
        try:
            return self._client.count(collection_name=self._collection).count
        except Exception:
            return 0

    @property
    def collection_exists(self) -> bool:
        try:
            return self._client.collection_exists(self._collection)
        except Exception:
            return False
