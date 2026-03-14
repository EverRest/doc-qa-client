"""Tests for the custom exception hierarchy."""

import pytest

from api.exceptions import (
    DocumentProcessingError,
    EmbeddingError,
    LLMTimeoutError,
    LLMUnavailableError,
    ServiceError,
    VectorStoreError,
    VectorStoreUnavailableError,
)

pytestmark = pytest.mark.unit


class TestServiceError:
    def test_base_defaults(self):
        exc = ServiceError()
        assert exc.status_code == 500
        assert "internal error" in exc.user_message.lower()

    def test_custom_detail(self):
        exc = ServiceError(detail="raw traceback info")
        assert exc.detail == "raw traceback info"
        assert "internal error" in exc.user_message.lower()

    def test_custom_user_message(self):
        exc = ServiceError(user_message="Custom message for user")
        assert exc.user_message == "Custom message for user"


class TestLLMErrors:
    def test_unavailable_status(self):
        exc = LLMUnavailableError("connection refused")
        assert exc.status_code == 503
        assert "unavailable" in exc.user_message.lower()

    def test_timeout_status(self):
        exc = LLMTimeoutError("took too long")
        assert exc.status_code == 504
        assert "timed out" in exc.user_message.lower() or "timeout" in exc.user_message.lower()

    def test_embedding_status(self):
        exc = EmbeddingError()
        assert exc.status_code == 502


class TestVectorStoreErrors:
    def test_unavailable_status(self):
        exc = VectorStoreUnavailableError()
        assert exc.status_code == 503

    def test_generic_error_status(self):
        exc = VectorStoreError()
        assert exc.status_code == 502


class TestDocumentProcessingError:
    def test_status_code(self):
        exc = DocumentProcessingError("bad PDF")
        assert exc.status_code == 422


class TestInheritance:
    def test_all_inherit_from_service_error(self):
        for cls in (
            LLMUnavailableError, LLMTimeoutError, EmbeddingError,
            VectorStoreUnavailableError, VectorStoreError, DocumentProcessingError,
        ):
            assert issubclass(cls, ServiceError)
            assert issubclass(cls, Exception)
