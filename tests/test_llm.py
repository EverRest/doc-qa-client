"""Tests for the LLM service: embeddings, answers, retry, timeout, and logging."""

from unittest.mock import MagicMock, patch

import pytest
from openai import APIConnectionError, APITimeoutError

from api.exceptions import EmbeddingError, LLMTimeoutError, LLMUnavailableError
from api.services.llm_service import RAG_SYSTEM_PROMPT, LLMService, _estimate_tokens, _prompt_hash

pytestmark = pytest.mark.unit


@pytest.fixture
def mock_client():
    client = MagicMock()

    embed_resp = MagicMock()
    item = MagicMock()
    item.embedding = [0.5] * 768
    embed_resp.data = [item]
    client.embeddings.create.return_value = embed_resp

    chat_resp = MagicMock()
    chat_resp.choices = [MagicMock()]
    chat_resp.choices[0].message.content = "Mocked LLM answer"
    client.chat.completions.create.return_value = chat_resp

    return client


@pytest.fixture
def llm(mock_client):
    return LLMService(client=mock_client, embed_model="nomic-embed-text", llm_model="llama3.2")


class TestHelpers:
    def test_prompt_hash_deterministic(self):
        assert _prompt_hash("hello") == _prompt_hash("hello")
        assert _prompt_hash("hello") != _prompt_hash("world")

    def test_prompt_hash_length(self):
        assert len(_prompt_hash("test")) == 12

    def test_estimate_tokens(self):
        assert _estimate_tokens("hello world") >= 1
        assert _estimate_tokens("a " * 100) > _estimate_tokens("a")


class TestEmbed:
    def test_single_embedding(self, llm, mock_client):
        result = llm.embed_single("hello")
        assert len(result) == 768

    def test_batch_embedding(self, llm, mock_client):
        texts = [f"text {i}" for i in range(5)]

        def side_effect(**kwargs):
            resp = MagicMock()
            resp.data = [MagicMock(embedding=[0.5] * 768) for _ in kwargs["input"]]
            return resp

        mock_client.embeddings.create.side_effect = side_effect

        results = llm.embed(texts, batch_size=32)
        assert len(results) == 5

    def test_batch_splitting(self, llm, mock_client):
        texts = [f"text {i}" for i in range(70)]

        def side_effect(**kwargs):
            resp = MagicMock()
            resp.data = [MagicMock(embedding=[0.5] * 768) for _ in kwargs["input"]]
            return resp

        mock_client.embeddings.create.side_effect = side_effect

        results = llm.embed(texts, batch_size=32)
        assert len(results) == 70
        assert mock_client.embeddings.create.call_count == 3

    def test_get_vector_size(self, llm):
        assert llm.get_vector_size() == 768


class TestEmbedErrorHandling:
    @patch("api.services.llm_service.time.sleep")
    def test_embed_single_connection_error_raises(self, mock_sleep, llm, mock_client):
        mock_client.embeddings.create.side_effect = APIConnectionError(request=MagicMock())
        with pytest.raises(EmbeddingError):
            llm.embed_single("test")

    @patch("api.services.llm_service.time.sleep")
    def test_embed_single_timeout_raises(self, mock_sleep, llm, mock_client):
        mock_client.embeddings.create.side_effect = APITimeoutError(request=MagicMock())
        with pytest.raises(EmbeddingError):
            llm.embed_single("test")

    @patch("api.services.llm_service.time.sleep")
    def test_embed_retries_on_transient_error(self, mock_sleep, llm, mock_client):
        embed_resp = MagicMock()
        embed_resp.data = [MagicMock(embedding=[0.5] * 768)]

        mock_client.embeddings.create.side_effect = [
            APIConnectionError(request=MagicMock()),
            embed_resp,
        ]

        result = llm.embed_single("test")
        assert len(result) == 768
        assert mock_client.embeddings.create.call_count == 2

    @patch("api.services.llm_service.time.sleep")
    def test_embed_batch_connection_error_raises(self, mock_sleep, llm, mock_client):
        mock_client.embeddings.create.side_effect = APIConnectionError(request=MagicMock())
        with pytest.raises(EmbeddingError):
            llm.embed(["text1", "text2"])


class TestAnswer:
    def test_returns_answer_string(self, llm):
        assert llm.answer("question", "context") == "Mocked LLM answer"

    def test_passes_correct_messages(self, llm, mock_client):
        llm.answer("My question", "My context")
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert RAG_SYSTEM_PROMPT in messages[0]["content"]
        assert "My question" in messages[-1]["content"]
        assert "My context" in messages[-1]["content"]

    def test_uses_low_temperature(self, llm, mock_client):
        llm.answer("question", "context")
        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs["temperature"] == 0.1

    def test_sets_timeout(self, llm, mock_client):
        llm.answer("question", "context")
        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs["timeout"] == 30.0

    def test_with_history_includes_messages(self, llm, mock_client):
        history = [
            {"role": "user", "content": "previous question"},
            {"role": "assistant", "content": "previous answer"},
        ]
        llm.answer("new question", "context", history=history)
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert len(messages) == 4
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "previous question"
        assert messages[2]["role"] == "assistant"
        assert messages[2]["content"] == "previous answer"
        assert "new question" in messages[3]["content"]

    def test_without_history_only_system_and_user(self, llm, mock_client):
        llm.answer("question", "context")
        messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
        assert len(messages) == 2


class TestAnswerErrorHandling:
    @patch("api.services.llm_service.time.sleep")
    def test_connection_error_raises_unavailable(self, mock_sleep, llm, mock_client):
        mock_client.chat.completions.create.side_effect = APIConnectionError(request=MagicMock())
        with pytest.raises(LLMUnavailableError):
            llm.answer("question", "context")

    @patch("api.services.llm_service.time.sleep")
    def test_timeout_raises_timeout_error(self, mock_sleep, llm, mock_client):
        mock_client.chat.completions.create.side_effect = APITimeoutError(request=MagicMock())
        with pytest.raises(LLMTimeoutError):
            llm.answer("question", "context")

    @patch("api.services.llm_service.time.sleep")
    def test_answer_retries_then_succeeds(self, mock_sleep, llm, mock_client):
        chat_resp = MagicMock()
        chat_resp.choices = [MagicMock()]
        chat_resp.choices[0].message.content = "Recovered answer"

        mock_client.chat.completions.create.side_effect = [
            APIConnectionError(request=MagicMock()),
            chat_resp,
        ]
        result = llm.answer("question", "context")
        assert result == "Recovered answer"
        assert mock_client.chat.completions.create.call_count == 2


class TestGenerate:
    def test_returns_text(self, llm):
        result = llm.generate("You are a helper.", "Generate something")
        assert result == "Mocked LLM answer"

    def test_passes_system_and_user_prompts(self, llm, mock_client):
        llm.generate("System prompt here", "User prompt here")
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert len(messages) == 2
        assert messages[0] == {"role": "system", "content": "System prompt here"}
        assert messages[1] == {"role": "user", "content": "User prompt here"}

    def test_uses_higher_temperature(self, llm, mock_client):
        llm.generate("sys", "user", temperature=0.7)
        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs["temperature"] == 0.7

    def test_custom_temperature(self, llm, mock_client):
        llm.generate("sys", "user", temperature=0.3)
        call_args = mock_client.chat.completions.create.call_args
        assert call_args.kwargs["temperature"] == 0.3

    @patch("api.services.llm_service.time.sleep")
    def test_timeout_raises(self, mock_sleep, llm, mock_client):
        mock_client.chat.completions.create.side_effect = APITimeoutError(request=MagicMock())
        with pytest.raises(LLMTimeoutError):
            llm.generate("sys", "user")

    @patch("api.services.llm_service.time.sleep")
    def test_connection_error_raises(self, mock_sleep, llm, mock_client):
        mock_client.chat.completions.create.side_effect = APIConnectionError(request=MagicMock())
        with pytest.raises(LLMUnavailableError):
            llm.generate("sys", "user")

    @patch("api.services.llm_service.time.sleep")
    def test_retries_then_succeeds(self, mock_sleep, llm, mock_client):
        chat_resp = MagicMock()
        chat_resp.choices = [MagicMock()]
        chat_resp.choices[0].message.content = "Recovered"

        mock_client.chat.completions.create.side_effect = [
            APIConnectionError(request=MagicMock()),
            chat_resp,
        ]
        result = llm.generate("sys", "user")
        assert result == "Recovered"
        assert mock_client.chat.completions.create.call_count == 2


class TestAnswerStream:
    def test_yields_tokens(self, llm, mock_client):
        chunk1 = MagicMock()
        chunk1.choices = [MagicMock()]
        chunk1.choices[0].delta.content = "Hello"

        chunk2 = MagicMock()
        chunk2.choices = [MagicMock()]
        chunk2.choices[0].delta.content = " world"

        chunk3 = MagicMock()
        chunk3.choices = [MagicMock()]
        chunk3.choices[0].delta.content = None

        mock_client.chat.completions.create.return_value = iter([chunk1, chunk2, chunk3])
        tokens = list(llm.answer_stream("question", "context"))
        assert tokens == ["Hello", " world"]

    def test_handles_empty_stream(self, llm, mock_client):
        mock_client.chat.completions.create.return_value = iter([])
        tokens = list(llm.answer_stream("question", "context"))
        assert tokens == []

    @patch("api.services.llm_service.time.sleep")
    def test_stream_connection_error_raises(self, mock_sleep, llm, mock_client):
        mock_client.chat.completions.create.side_effect = APIConnectionError(request=MagicMock())
        with pytest.raises(LLMUnavailableError):
            list(llm.answer_stream("question", "context"))
