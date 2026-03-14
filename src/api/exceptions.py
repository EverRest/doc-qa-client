"""Custom exception hierarchy for user-friendly error handling.

Each exception maps to a specific HTTP status code and a safe message
that can be shown to users (no stack traces or internal details).
"""


class ServiceError(Exception):
    """Base for all service-level errors."""

    status_code: int = 500
    user_message: str = "An internal error occurred. Please try again."

    def __init__(self, detail: str = "", user_message: str | None = None):
        self.detail = detail
        if user_message:
            self.user_message = user_message
        super().__init__(detail or self.user_message)


class LLMUnavailableError(ServiceError):
    """Ollama is down or unreachable."""

    status_code = 503
    user_message = "LLM service temporarily unavailable. Please retry."


class LLMTimeoutError(ServiceError):
    """LLM call exceeded the timeout."""

    status_code = 504
    user_message = "LLM request timed out. Try a simpler question or retry."


class EmbeddingError(ServiceError):
    """Failed to generate embeddings."""

    status_code = 502
    user_message = "Embedding service error. Please retry."


class VectorStoreUnavailableError(ServiceError):
    """Qdrant is down or unreachable."""

    status_code = 503
    user_message = "Vector database temporarily unavailable. Please retry."


class VectorStoreError(ServiceError):
    """Qdrant operation failed after retries."""

    status_code = 502
    user_message = "Vector database error. Please retry."


class DocumentProcessingError(ServiceError):
    """Failed to extract or process document content."""

    status_code = 422
    user_message = "Could not process the uploaded document."
