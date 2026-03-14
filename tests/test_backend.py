"""Tests for FastAPI backend endpoints: CRUD, error handling, user-friendly errors."""

import json
import time
from io import BytesIO
from unittest.mock import MagicMock

import pytest
from openai import APIConnectionError, APITimeoutError

pytestmark = pytest.mark.integration


def _wait_for_task(client, task_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/upload/status/{task_id}/poll")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.1)
    raise TimeoutError(f"Task {task_id} did not finish within {timeout}s")


class TestHealth:
    def test_health_returns_ok(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "documents_count" in data
        assert "collection_ready" in data


class TestUpload:
    def test_upload_returns_202_with_task_id(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = b"This is test content for upload testing. " * 10
        resp = api_client.post("/upload", files={"file": ("test.txt", BytesIO(content), "text/plain")})
        assert resp.status_code == 202
        data = resp.json()
        assert "task_id" in data
        assert data["status"] == "processing"
        assert data["filename"] == "test.txt"

    def test_upload_txt_completes(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = b"This is test content for upload testing. " * 10
        resp = api_client.post("/upload", files={"file": ("test.txt", BytesIO(content), "text/plain")})
        assert resp.status_code == 202
        task_id = resp.json()["task_id"]
        result = _wait_for_task(api_client, task_id)
        assert result["status"] == "completed"
        assert result["result"]["filename"] == "test.txt"
        assert result["result"]["chunks"] > 0

    def test_upload_md_file(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = b"# Heading\n\nParagraph content here.\n\n## Section\n\nMore text content."
        resp = api_client.post("/upload", files={"file": ("readme.md", BytesIO(content), "text/markdown")})
        assert resp.status_code == 202
        result = _wait_for_task(api_client, resp.json()["task_id"])
        assert result["status"] == "completed"

    def test_upload_csv_file(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = b"Name,Age,City\nAlice,30,NYC\nBob,25,LA"
        resp = api_client.post("/upload", files={"file": ("data.csv", BytesIO(content), "text/csv")})
        assert resp.status_code == 202
        result = _wait_for_task(api_client, resp.json()["task_id"])
        assert result["status"] == "completed"
        assert result["result"]["chunks"] > 0

    def test_upload_html_file(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = b"<html><body><h1>Title</h1><p>Some meaningful content here.</p></body></html>"
        resp = api_client.post("/upload", files={"file": ("page.html", BytesIO(content), "text/html")})
        assert resp.status_code == 202
        result = _wait_for_task(api_client, resp.json()["task_id"])
        assert result["status"] == "completed"

    def test_upload_json_file(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = json.dumps({"title": "Test", "content": "Some data"}).encode()
        resp = api_client.post("/upload", files={"file": ("data.json", BytesIO(content), "application/json")})
        assert resp.status_code == 202
        result = _wait_for_task(api_client, resp.json()["task_id"])
        assert result["status"] == "completed"

    def test_upload_docx_file(self, api_client, mock_qdrant):
        import io

        mock_qdrant.collection_exists.return_value = True
        from docx import Document

        doc = Document()
        doc.add_paragraph("Test paragraph with enough content to be processed.")
        buf = io.BytesIO()
        doc.save(buf)
        resp = api_client.post(
            "/upload", files={"file": ("test.docx", BytesIO(buf.getvalue()), "application/octet-stream")}
        )
        assert resp.status_code == 202
        result = _wait_for_task(api_client, resp.json()["task_id"])
        assert result["status"] == "completed"
        assert result["result"]["chunks"] > 0

    def test_upload_unsupported_format(self, api_client):
        resp = api_client.post("/upload", files={"file": ("data.exe", BytesIO(b"binary"), "application/octet-stream")})
        assert resp.status_code == 400
        assert "Unsupported" in resp.json()["detail"]

    def test_upload_empty_file(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        resp = api_client.post("/upload", files={"file": ("empty.txt", BytesIO(b""), "text/plain")})
        assert resp.status_code == 400
        assert "Empty" in resp.json()["detail"]


class TestAsk:
    def test_ask_returns_answer_and_sources(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        resp = api_client.post("/ask", json={"question": "What is this about?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "sources" in data

    def test_ask_returns_pipeline_info(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        resp = api_client.post("/ask", json={"question": "What is this about?"})
        data = resp.json()
        assert "pipeline" in data
        pipeline = data["pipeline"]
        assert pipeline["chunks_used"] > 0
        assert pipeline["context_tokens"] > 0

    def test_ask_with_custom_top_k(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        resp = api_client.post("/ask", json={"question": "Tell me more", "top_k": 3})
        assert resp.status_code == 200

    def test_ask_empty_question_rejected(self, api_client):
        resp = api_client.post("/ask", json={"question": ""})
        assert resp.status_code == 422

    def test_ask_no_results(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        mock_qdrant.query_points.return_value = MagicMock(points=[])
        resp = api_client.post("/ask", json={"question": "Random question"})
        assert resp.status_code == 200
        assert "No relevant documents" in resp.json()["answer"]

    def test_source_info_structure(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        resp = api_client.post("/ask", json={"question": "What is the topic?"})
        data = resp.json()
        if data["sources"]:
            source = data["sources"][0]
            assert "document" in source
            assert "excerpt" in source
            assert "score" in source


class TestAskStream:
    def test_stream_returns_sse_events(self, api_client, mock_qdrant, mock_ollama):
        mock_qdrant.collection_exists.return_value = True
        chunk1 = MagicMock()
        chunk1.choices = [MagicMock()]
        chunk1.choices[0].delta.content = "Streamed"
        chunk2 = MagicMock()
        chunk2.choices = [MagicMock()]
        chunk2.choices[0].delta.content = " answer"
        mock_ollama.chat.completions.create.return_value = iter([chunk1, chunk2])

        with api_client.stream("POST", "/ask/stream", json={"question": "Test question"}) as resp:
            lines = list(resp.iter_lines())

        data_lines = [line for line in lines if line.startswith("data: ")]
        assert len(data_lines) >= 2

        first_event = json.loads(data_lines[0][6:])
        assert first_event["type"] == "sources"

    def test_stream_ends_with_done(self, api_client, mock_qdrant, mock_ollama):
        mock_qdrant.collection_exists.return_value = True
        mock_ollama.chat.completions.create.return_value = iter([])

        with api_client.stream("POST", "/ask/stream", json={"question": "Test"}) as resp:
            lines = list(resp.iter_lines())

        assert any("[DONE]" in line for line in lines)

    def test_stream_no_results(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        mock_qdrant.query_points.return_value = MagicMock(points=[])

        with api_client.stream("POST", "/ask/stream", json={"question": "Nothing"}) as resp:
            lines = list(resp.iter_lines())

        data_lines = [line for line in lines if line.startswith("data: ")]
        assert any("No relevant documents" in line for line in data_lines)


class TestUploadStatus:
    def test_poll_returns_task_status(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = b"Test content. " * 20
        resp = api_client.post("/upload", files={"file": ("test.txt", BytesIO(content), "text/plain")})
        task_id = resp.json()["task_id"]

        poll = api_client.get(f"/upload/status/{task_id}/poll")
        assert poll.status_code == 200
        data = poll.json()
        assert data["task_id"] == task_id
        assert data["filename"] == "test.txt"

    def test_poll_not_found(self, api_client):
        resp = api_client.get("/upload/status/nonexistent-id/poll")
        assert resp.status_code == 404

    def test_sse_not_found(self, api_client):
        resp = api_client.get("/upload/status/nonexistent-id")
        assert resp.status_code == 404

    def test_sse_streams_events(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = b"Test content for SSE. " * 20
        resp = api_client.post("/upload", files={"file": ("sse.txt", BytesIO(content), "text/plain")})
        task_id = resp.json()["task_id"]

        _wait_for_task(api_client, task_id)

        with api_client.stream("GET", f"/upload/status/{task_id}") as sse_resp:
            lines = list(sse_resp.iter_lines())

        data_lines = [line for line in lines if line.startswith("data: ")]
        assert len(data_lines) >= 1
        last_event = json.loads(data_lines[-1][6:])
        assert last_event["status"] in ("completed", "failed")

    def test_completed_task_has_result(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = b"Test content for completion check. " * 20
        resp = api_client.post("/upload", files={"file": ("check.txt", BytesIO(content), "text/plain")})
        task_id = resp.json()["task_id"]

        result = _wait_for_task(api_client, task_id)
        assert result["status"] == "completed"
        assert result["result"] is not None
        assert result["result"]["filename"] == "check.txt"
        assert result["error"] is None


class TestDocuments:
    def test_list_documents_empty(self, api_client):
        resp = api_client.get("/documents")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_list_documents_after_upload(self, api_client, mock_qdrant):
        mock_qdrant.collection_exists.return_value = True
        content = b"Test document content for listing. " * 10
        resp = api_client.post("/upload", files={"file": ("test.txt", BytesIO(content), "text/plain")})
        assert resp.status_code == 202
        _wait_for_task(api_client, resp.json()["task_id"])

        resp = api_client.get("/documents")
        assert resp.status_code == 200
        docs = resp.json()
        assert len(docs) == 1
        assert docs[0]["filename"] == "test.txt"


class TestConversationMemory:
    def test_ask_with_session_id_saves_messages(self, api_client, mock_qdrant, mock_memory):
        mock_qdrant.collection_exists.return_value = True
        resp = api_client.post("/ask", json={"question": "What is this?", "session_id": "sess-1"})
        assert resp.status_code == 200
        assert mock_memory.add_message.call_count == 2
        calls = mock_memory.add_message.call_args_list
        assert calls[0].args == ("sess-1", "user", "What is this?")
        assert calls[1].args[0] == "sess-1"
        assert calls[1].args[1] == "assistant"

    def test_ask_without_session_id_skips_memory(self, api_client, mock_qdrant, mock_memory):
        mock_qdrant.collection_exists.return_value = True
        resp = api_client.post("/ask", json={"question": "What is this?"})
        assert resp.status_code == 200
        mock_memory.add_message.assert_not_called()

    def test_ask_with_history_passes_to_pipeline(self, api_client, mock_qdrant, mock_memory):
        mock_qdrant.collection_exists.return_value = True
        mock_memory.get_history.return_value = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"},
        ]
        resp = api_client.post("/ask", json={"question": "follow-up?", "session_id": "sess-2"})
        assert resp.status_code == 200
        mock_memory.get_history.assert_called_once_with("sess-2")

    def test_clear_session(self, api_client, mock_memory):
        resp = api_client.delete("/sessions/sess-1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == "sess-1"
        assert data["status"] == "cleared"
        mock_memory.clear.assert_called_once_with("sess-1")

    def test_stream_with_session_id_saves_answer(self, api_client, mock_qdrant, mock_ollama, mock_memory):
        mock_qdrant.collection_exists.return_value = True
        chunk1 = MagicMock()
        chunk1.choices = [MagicMock()]
        chunk1.choices[0].delta.content = "Streamed answer"
        mock_ollama.chat.completions.create.return_value = iter([chunk1])

        with api_client.stream(
            "POST", "/ask/stream", json={"question": "Test?", "session_id": "sess-3"}
        ) as resp:
            list(resp.iter_lines())

        calls = mock_memory.add_message.call_args_list
        user_calls = [c for c in calls if c.args[1] == "user"]
        assistant_calls = [c for c in calls if c.args[1] == "assistant"]
        assert len(user_calls) >= 1
        assert len(assistant_calls) >= 1


class TestErrorHandling:
    def test_llm_unavailable_returns_503(self, api_client, mock_qdrant, mock_ollama):
        mock_qdrant.collection_exists.return_value = True
        mock_ollama.embeddings.create.side_effect = APIConnectionError(request=MagicMock())
        resp = api_client.post("/ask", json={"question": "What is AI?"})
        assert resp.status_code == 502
        data = resp.json()
        assert "error" in data
        assert "stack" not in str(data).lower()

    def test_llm_timeout_returns_504(self, api_client, mock_qdrant, mock_ollama):
        mock_qdrant.collection_exists.return_value = True
        embed_resp = MagicMock()
        embed_resp.data = [MagicMock(embedding=[0.1] * 768)]
        mock_ollama.embeddings.create.return_value = embed_resp
        mock_ollama.chat.completions.create.side_effect = APITimeoutError(request=MagicMock())
        resp = api_client.post("/ask", json={"question": "What is AI?"})
        assert resp.status_code == 504
        data = resp.json()
        assert "error" in data
        assert "timed out" in data["error"].lower() or "timeout" in data["error"].lower()

    def test_qdrant_unavailable_returns_503(self, api_client, mock_qdrant, mock_ollama):
        mock_qdrant.collection_exists.return_value = True
        embed_resp = MagicMock()
        embed_resp.data = [MagicMock(embedding=[0.1] * 768)]
        mock_ollama.embeddings.create.return_value = embed_resp
        mock_qdrant.query_points.side_effect = ConnectionError("connection refused")
        resp = api_client.post("/ask", json={"question": "What is AI?"})
        assert resp.status_code == 503
        data = resp.json()
        assert "error" in data
        assert "unavailable" in data["error"].lower() or "retry" in data["error"].lower()

    def test_error_response_is_valid_json(self, api_client, mock_qdrant, mock_ollama):
        mock_qdrant.collection_exists.return_value = True
        mock_ollama.embeddings.create.side_effect = APIConnectionError(request=MagicMock())
        resp = api_client.post("/ask", json={"question": "test"})
        data = resp.json()
        assert isinstance(data, dict)
        assert "error" in data
        assert isinstance(data["error"], str)
        assert len(data["error"]) > 0
