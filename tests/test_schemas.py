"""Tests for Pydantic schema validation."""

import pytest
from pydantic import ValidationError

from api.models.request_models import AskRequest
from api.models.response_models import (
    AskResponse,
    DocumentInfo,
    ErrorResponse,
    HealthResponse,
    PipelineInfo,
    SourceInfo,
    UploadTaskResponse,
    UploadTaskStatus,
)

pytestmark = pytest.mark.unit


class TestAskRequest:
    def test_valid_request(self):
        req = AskRequest(question="What is this?")
        assert req.question == "What is this?"
        assert req.top_k == 5
        assert req.session_id is None

    def test_custom_top_k(self):
        req = AskRequest(question="test", top_k=10)
        assert req.top_k == 10

    def test_with_session_id(self):
        req = AskRequest(question="test", session_id="abc-123")
        assert req.session_id == "abc-123"

    def test_session_id_optional(self):
        req = AskRequest(question="test")
        assert req.session_id is None

    def test_empty_question_rejected(self):
        with pytest.raises(ValidationError):
            AskRequest(question="")

    def test_top_k_bounds(self):
        with pytest.raises(ValidationError):
            AskRequest(question="test", top_k=0)
        with pytest.raises(ValidationError):
            AskRequest(question="test", top_k=21)


class TestAskResponse:
    def test_valid_response(self):
        resp = AskResponse(
            answer="The document discusses AI.",
            sources=[SourceInfo(document="doc.pdf", page=1, excerpt="AI is...", score=0.95)],
        )
        assert resp.answer == "The document discusses AI."
        assert len(resp.sources) == 1

    def test_response_with_pipeline_info(self):
        resp = AskResponse(
            answer="Answer.",
            sources=[],
            pipeline=PipelineInfo(chunks_retrieved=5, chunks_used=3, context_tokens=1200, context_budget=3500),
        )
        assert resp.pipeline is not None
        assert resp.pipeline.chunks_used == 3
        assert resp.pipeline.context_budget == 3500

    def test_pipeline_info_optional(self):
        resp = AskResponse(answer="Answer.", sources=[])
        assert resp.pipeline is None

    def test_empty_sources(self):
        resp = AskResponse(answer="No results.", sources=[])
        assert resp.sources == []

    def test_source_without_page(self):
        source = SourceInfo(document="doc.txt", page=None, excerpt="text", score=0.8)
        assert source.page is None


class TestPipelineInfo:
    def test_valid(self):
        info = PipelineInfo(chunks_retrieved=5, chunks_used=3, context_tokens=1200, context_budget=3500)
        assert info.chunks_retrieved == 5
        assert info.chunks_used == 3
        assert info.queries_used == []

    def test_with_queries_used(self):
        info = PipelineInfo(
            chunks_retrieved=5,
            chunks_used=3,
            context_tokens=1200,
            context_budget=3500,
            queries_used=["original", "alt1", "alt2"],
        )
        assert len(info.queries_used) == 3
        assert info.queries_used[0] == "original"

    def test_serialization(self):
        info = PipelineInfo(chunks_retrieved=5, chunks_used=3, context_tokens=1200, context_budget=3500)
        data = info.model_dump()
        assert data == {
            "chunks_retrieved": 5,
            "chunks_used": 3,
            "context_tokens": 1200,
            "context_budget": 3500,
            "queries_used": [],
        }


class TestDocumentInfo:
    def test_valid_document(self):
        doc = DocumentInfo(document_id="abc-123", filename="test.pdf", chunks=10, uploaded_at="2026-01-01T00:00:00")
        assert doc.filename == "test.pdf"
        assert doc.chunks == 10


class TestHealthResponse:
    def test_valid_health(self):
        health = HealthResponse(status="ok", documents_count=5, collection_ready=True)
        assert health.status == "ok"
        assert health.collection_ready is True


class TestUploadTaskResponse:
    def test_valid(self):
        resp = UploadTaskResponse(task_id="abc-123", status="processing", filename="doc.pdf")
        assert resp.task_id == "abc-123"
        assert resp.status == "processing"
        assert resp.filename == "doc.pdf"

    def test_serialization(self):
        resp = UploadTaskResponse(task_id="abc", status="processing", filename="f.txt")
        data = resp.model_dump()
        assert data == {"task_id": "abc", "status": "processing", "filename": "f.txt"}


class TestUploadTaskStatus:
    def test_minimal(self):
        s = UploadTaskStatus(task_id="abc", status="extracting", filename="f.pdf")
        assert s.progress is None
        assert s.result is None
        assert s.error is None
        assert s.created_at > 0

    def test_with_progress(self):
        s = UploadTaskStatus(task_id="abc", status="embedding", filename="f.pdf", progress="42 chunks")
        assert s.progress == "42 chunks"

    def test_completed_with_result(self):
        doc = DocumentInfo(document_id="d1", filename="f.pdf", chunks=10, uploaded_at="2026-01-01T00:00:00")
        s = UploadTaskStatus(task_id="abc", status="completed", filename="f.pdf", result=doc)
        assert s.result is not None
        assert s.result.chunks == 10

    def test_failed_with_error(self):
        s = UploadTaskStatus(task_id="abc", status="failed", filename="f.pdf", error="parse error")
        assert s.error == "parse error"

    def test_created_at_auto_populated(self):
        import time

        before = time.time()
        s = UploadTaskStatus(task_id="abc", status="extracting", filename="f.pdf")
        after = time.time()
        assert before <= s.created_at <= after


class TestErrorResponse:
    def test_valid_error(self):
        err = ErrorResponse(error="Something went wrong")
        assert err.error == "Something went wrong"

    def test_serialization(self):
        err = ErrorResponse(error="LLM service temporarily unavailable. Please retry.")
        data = err.model_dump()
        assert data == {"error": "LLM service temporarily unavailable. Please retry."}
