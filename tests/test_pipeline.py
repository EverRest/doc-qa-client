"""Tests for the RAG pipeline: prompt building, ranking, budgeting, and end-to-end."""

from unittest.mock import MagicMock, patch

import pytest

from api.repositories.qdrant_repository import VectorStore
from api.services.llm_service import LLMService
from api.services.rag_service import (
    PipelineResult,
    build_rag_context,
    rank_and_filter,
    run,
    run_stream,
    select_within_budget,
)

pytestmark = pytest.mark.unit


def _make_hit(text: str, source: str = "doc.pdf", page: int | None = 1, score: float = 0.9) -> dict:
    return {"text": text, "source": source, "page": page, "document_id": "abc", "score": score}


class TestBuildRagContext:
    def test_single_chunk_with_page(self):
        chunks = [_make_hit("Return policy is 30 days.", source="policy.pdf", page=3)]
        result = build_rag_context(chunks)
        assert "[policy.pdf (page 3)]" in result
        assert "Return policy is 30 days." in result

    def test_single_chunk_without_page(self):
        chunks = [_make_hit("Important info.", source="notes.txt", page=None)]
        result = build_rag_context(chunks)
        assert "[notes.txt]" in result
        assert "(page" not in result

    def test_multiple_chunks_separated(self):
        chunks = [
            _make_hit("First chunk.", source="a.pdf", page=1),
            _make_hit("Second chunk.", source="b.pdf", page=2),
        ]
        result = build_rag_context(chunks)
        assert "[a.pdf (page 1)]" in result
        assert "[b.pdf (page 2)]" in result

    def test_empty_chunks_returns_empty(self):
        assert build_rag_context([]) == ""


class TestRankAndFilter:
    def test_filters_below_min_score(self):
        hits = [_make_hit("high", score=0.9), _make_hit("low", score=0.1), _make_hit("medium", score=0.5)]
        result = rank_and_filter(hits, min_score=0.4)
        assert len(result) == 2
        assert result[0]["score"] == 0.9
        assert result[1]["score"] == 0.5

    def test_all_filtered_returns_empty(self):
        hits = [_make_hit("low", score=0.1), _make_hit("very low", score=0.05)]
        result = rank_and_filter(hits, min_score=0.5)
        assert result == []

    def test_zero_min_score_keeps_all(self):
        hits = [_make_hit("a", score=0.01), _make_hit("b", score=0.99)]
        result = rank_and_filter(hits, min_score=0.0)
        assert len(result) == 2

    def test_sorts_by_score_descending(self):
        hits = [_make_hit("low", score=0.3), _make_hit("high", score=0.95), _make_hit("mid", score=0.6)]
        result = rank_and_filter(hits, min_score=0.0)
        scores = [r["score"] for r in result]
        assert scores == [0.95, 0.6, 0.3]


class TestSelectWithinBudget:
    def test_all_fit_within_budget(self):
        chunks = [_make_hit("short text", score=0.9), _make_hit("also short", score=0.8)]
        selected, tokens = select_within_budget(chunks, budget_tokens=1000)
        assert len(selected) == 2
        assert tokens > 0

    def test_budget_trims_chunks(self):
        long_text = "word " * 50
        chunks = [
            _make_hit(long_text, score=0.9),
            _make_hit(long_text, score=0.8),
            _make_hit(long_text, score=0.7),
            _make_hit(long_text, score=0.6),
        ]
        selected, tokens = select_within_budget(chunks, budget_tokens=100)
        assert len(selected) < 4
        assert tokens <= 100 or len(selected) == 1

    def test_at_least_one_chunk_included(self):
        big_text = "word " * 500
        chunks = [_make_hit(big_text, score=0.9)]
        selected, tokens = select_within_budget(chunks, budget_tokens=10)
        assert len(selected) == 1

    def test_empty_chunks_returns_empty(self):
        selected, tokens = select_within_budget([], budget_tokens=1000)
        assert selected == []
        assert tokens == 0

    def test_preserves_order(self):
        chunks = [_make_hit("first", score=0.9), _make_hit("second", score=0.8), _make_hit("third", score=0.7)]
        selected, _ = select_within_budget(chunks, budget_tokens=10000)
        assert [c["text"] for c in selected] == ["first", "second", "third"]


@pytest.fixture
def mock_llm():
    client = MagicMock()
    embed_resp = MagicMock()
    embed_resp.data = [MagicMock(embedding=[0.1] * 768)]
    client.embeddings.create.return_value = embed_resp
    chat_resp = MagicMock()
    chat_resp.choices = [MagicMock()]
    chat_resp.choices[0].message.content = "Based on [policy.pdf (page 3)], the return policy is 30 days."
    client.chat.completions.create.return_value = chat_resp
    return LLMService(client=client, embed_model="nomic-embed-text", llm_model="llama3.2")


@pytest.fixture
def mock_vs():
    client = MagicMock()
    client.collection_exists.return_value = True
    hit = MagicMock()
    hit.payload = {
        "text": "Our return policy allows returns within 30 days of purchase.",
        "source": "policy.pdf",
        "page": 3,
        "document_id": "doc-1",
    }
    hit.score = 0.92
    client.query_points.return_value = MagicMock(points=[hit])
    return VectorStore(client=client, collection_name="test_col")


class TestRunPipeline:
    def test_returns_pipeline_result(self, mock_llm, mock_vs):
        result = run("What is the return policy?", mock_llm, mock_vs, top_k=5, context_budget=3500)
        assert isinstance(result, PipelineResult)
        assert len(result.sources) == 1
        assert result.sources[0]["document"] == "policy.pdf"
        assert result.chunks_retrieved == 1
        assert result.chunks_used == 1
        assert result.context_tokens > 0

    def test_no_results_returns_message(self, mock_llm, mock_vs):
        mock_vs._client.query_points.return_value = MagicMock(points=[])
        result = run("Random question", mock_llm, mock_vs)
        assert "No relevant documents" in result.answer
        assert result.sources == []

    def test_min_score_filters_all(self, mock_llm, mock_vs):
        hit = MagicMock()
        hit.payload = {"text": "low relevance", "source": "x.pdf", "page": None, "document_id": "d1"}
        hit.score = 0.1
        mock_vs._client.query_points.return_value = MagicMock(points=[hit])
        result = run("question", mock_llm, mock_vs, min_score=0.5)
        assert "not relevant enough" in result.answer.lower()
        assert result.chunks_used == 0

    def test_context_budget_respected(self, mock_llm, mock_vs):
        long_text = "word " * 200
        hits = []
        for i in range(5):
            h = MagicMock()
            h.payload = {"text": long_text, "source": "big.pdf", "page": i + 1, "document_id": "d1"}
            h.score = 0.9 - i * 0.05
            hits.append(h)
        mock_vs._client.query_points.return_value = MagicMock(points=hits)
        result = run("question", mock_llm, mock_vs, context_budget=300)
        assert result.chunks_used <= 5
        assert result.context_tokens <= 400

    def test_with_history_passes_to_llm(self, mock_llm, mock_vs):
        history = [{"role": "user", "content": "old question"}, {"role": "assistant", "content": "old answer"}]
        result = run("new question", mock_llm, mock_vs, history=history)
        assert isinstance(result, PipelineResult)
        call_args = mock_llm._client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert len(messages) == 4

    def test_without_history_no_extra_messages(self, mock_llm, mock_vs):
        result = run("question", mock_llm, mock_vs)
        assert isinstance(result, PipelineResult)
        call_args = mock_llm._client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert len(messages) == 2

    def test_single_query_returns_queries_used(self, mock_llm, mock_vs):
        result = run("What is X?", mock_llm, mock_vs, multi_query=False)
        assert result.queries_used == ["What is X?"]

    def test_multi_query_uses_expanded_queries(self, mock_llm, mock_vs):
        expanded_hits = [_make_hit("chunk from expanded query", source="doc.pdf", page=1, score=0.92)]
        expanded_queries = ["What is X?", "Explain concept X", "How does X work?"]

        with patch(
            "api.services.rag_service.multi_query_search",
            return_value=(expanded_hits, expanded_queries),
        ) as mock_mqs:
            result = run("What is X?", mock_llm, mock_vs, multi_query=True, num_queries=2)

        mock_mqs.assert_called_once_with("What is X?", mock_llm, mock_vs, 5, 2)
        assert isinstance(result, PipelineResult)
        assert result.queries_used == expanded_queries

    def test_multi_query_no_results(self, mock_llm, mock_vs):
        with patch("api.services.rag_service.multi_query_search", return_value=([], ["q"])):
            result = run("nothing?", mock_llm, mock_vs, multi_query=True)
        assert "No relevant documents" in result.answer

    def test_multi_query_stream_returns_queries(self, mock_llm, mock_vs):
        hits = [_make_hit("chunk", score=0.88)]
        queries = ["original", "alt1", "alt2"]
        mock_llm._client.chat.completions.create.return_value = iter([])

        with patch("api.services.rag_service.multi_query_search", return_value=(hits, queries)):
            sources, chunks_used, ctx_tokens, stream, q_used = run_stream(
                "original", mock_llm, mock_vs, multi_query=True, num_queries=2
            )
        assert q_used == queries
        assert chunks_used == 1
        assert stream is not None


class TestRunStreamPipeline:
    def test_returns_sources_and_stream(self, mock_llm, mock_vs):
        mock_llm._client.chat.completions.create.return_value = iter([])
        sources, chunks_used, ctx_tokens, stream, queries = run_stream(
            "What is the return policy?", mock_llm, mock_vs
        )
        assert len(sources) == 1
        assert chunks_used == 1
        assert ctx_tokens > 0
        assert stream is not None

    def test_no_results_returns_none_stream(self, mock_llm, mock_vs):
        mock_vs._client.query_points.return_value = MagicMock(points=[])
        sources, chunks_used, ctx_tokens, stream, queries = run_stream("nothing", mock_llm, mock_vs)
        assert sources == []
        assert stream is None

    def test_min_score_filters_to_none(self, mock_llm, mock_vs):
        hit = MagicMock()
        hit.payload = {"text": "low", "source": "x.pdf", "page": None, "document_id": "d1"}
        hit.score = 0.1
        mock_vs._client.query_points.return_value = MagicMock(points=[hit])
        sources, chunks_used, ctx_tokens, stream, queries = run_stream(
            "question", mock_llm, mock_vs, min_score=0.5
        )
        assert stream is None

    def test_stream_with_history(self, mock_llm, mock_vs):
        mock_llm._client.chat.completions.create.return_value = iter([])
        history = [{"role": "user", "content": "prev"}, {"role": "assistant", "content": "ans"}]
        sources, chunks_used, ctx_tokens, stream, queries = run_stream(
            "follow-up?", mock_llm, mock_vs, history=history
        )
        assert stream is not None
        list(stream)
        call_args = mock_llm._client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert len(messages) == 4
