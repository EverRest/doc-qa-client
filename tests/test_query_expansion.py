"""Tests for multi-query retrieval: query expansion, parsing, search, and merging."""

from unittest.mock import MagicMock

import pytest

from api.repositories.qdrant_repository import VectorStore
from api.services.llm_service import LLMService
from api.services.query_expansion import (
    _parse_queries,
    expand_query,
    merge_results,
    multi_query_search,
)

pytestmark = pytest.mark.unit


class TestParseQueries:
    def test_numbered_dot(self):
        raw = "1. What is X?\n2. How does Y work?\n3. Why is Z important?"
        result = _parse_queries(raw, max_queries=5)
        assert len(result) == 3
        assert result[0] == "What is X?"

    def test_numbered_paren(self):
        raw = "1) First query\n2) Second query"
        result = _parse_queries(raw, max_queries=5)
        assert len(result) == 2
        assert result[0] == "First query"

    def test_numbered_colon(self):
        raw = "1: Query alpha\n2: Query beta"
        result = _parse_queries(raw, max_queries=5)
        assert result[0] == "Query alpha"

    def test_numbered_dash(self):
        raw = "1- First\n2- Second"
        result = _parse_queries(raw, max_queries=5)
        assert result[0] == "First"

    def test_skips_empty_lines(self):
        raw = "1. Query one\n\n\n2. Query two\n\n"
        result = _parse_queries(raw, max_queries=5)
        assert len(result) == 2

    def test_skips_short_lines(self):
        raw = "1. OK\n2. ab\n3. Good question about topic"
        result = _parse_queries(raw, max_queries=5)
        assert len(result) == 1
        assert result[0] == "Good question about topic"

    def test_respects_max_queries(self):
        raw = "\n".join(f"{i}. Query number {i}" for i in range(1, 11))
        result = _parse_queries(raw, max_queries=3)
        assert len(result) == 3

    def test_empty_input(self):
        assert _parse_queries("", max_queries=5) == []

    def test_no_numbered_format(self):
        raw = "What is the return policy?\nHow long do refunds take?"
        result = _parse_queries(raw, max_queries=5)
        assert len(result) == 2

    def test_handles_extra_whitespace(self):
        raw = "  1.   Query with spaces   \n  2.  Another one  "
        result = _parse_queries(raw, max_queries=5)
        assert result[0] == "Query with spaces"
        assert result[1] == "Another one"


class TestExpandQuery:
    def _mock_llm(self, generate_return: str) -> LLMService:
        client = MagicMock()
        llm = LLMService(client=client, embed_model="nomic-embed-text", llm_model="llama3.2")
        llm.generate = MagicMock(return_value=generate_return)
        return llm

    def test_returns_original_plus_alternatives(self):
        llm = self._mock_llm(
            "1. What is the refund timeline?\n2. How do returns work?\n3. What are the exchange options?"
        )
        result = expand_query("return policy?", llm, num_queries=3)
        assert result[0] == "return policy?"
        assert len(result) == 4

    def test_original_always_first(self):
        llm = self._mock_llm("1. Alt query one\n2. Alt query two")
        result = expand_query("my question", llm, num_queries=2)
        assert result[0] == "my question"

    def test_graceful_degradation_on_llm_failure(self):
        llm = self._mock_llm("")
        llm.generate = MagicMock(side_effect=RuntimeError("LLM down"))
        result = expand_query("some question", llm, num_queries=5)
        assert result == ["some question"]

    def test_passes_correct_num_to_prompt(self):
        llm = self._mock_llm("1. Q1\n2. Q2\n3. Q3")
        expand_query("test", llm, num_queries=3)
        call_args = llm.generate.call_args
        assert "{n}" not in call_args[0][0]
        assert "3" in call_args[0][0]


def _hit(text: str, source: str = "doc.pdf", page: int = 1, score: float = 0.9) -> dict:
    return {"text": text, "source": source, "page": page, "document_id": "abc", "score": score}


class TestMergeResults:
    def test_deduplicates_by_text(self):
        hits = [_hit("same text", score=0.8), _hit("same text", score=0.9), _hit("different text", score=0.7)]
        merged = merge_results(hits)
        assert len(merged) == 2

    def test_keeps_highest_score(self):
        hits = [_hit("chunk A", score=0.6), _hit("chunk A", score=0.95), _hit("chunk A", score=0.3)]
        merged = merge_results(hits)
        assert len(merged) == 1
        assert merged[0]["score"] == 0.95

    def test_sorted_by_score_descending(self):
        hits = [_hit("low", score=0.3), _hit("high", score=0.9), _hit("mid", score=0.6)]
        merged = merge_results(hits)
        scores = [h["score"] for h in merged]
        assert scores == [0.9, 0.6, 0.3]

    def test_empty_input(self):
        assert merge_results([]) == []

    def test_preserves_metadata(self):
        hits = [_hit("text", source="report.pdf", page=5, score=0.85)]
        merged = merge_results(hits)
        assert merged[0]["source"] == "report.pdf"
        assert merged[0]["page"] == 5

    def test_large_merge_with_many_duplicates(self):
        hits = []
        for i in range(5):
            for j in range(10):
                hits.append(_hit(f"chunk {j}", score=0.5 + i * 0.05 + j * 0.01))
        merged = merge_results(hits)
        assert len(merged) == 10
        for item in merged:
            assert item["score"] >= 0.7


class TestMultiQuerySearch:
    def _build_mocks(self, llm_response: str, search_hits_per_query: list[list[dict]]):
        client = MagicMock()
        llm = LLMService(client=client, embed_model="nomic-embed-text", llm_model="llama3.2")
        llm.generate = MagicMock(return_value=llm_response)
        llm.embed_single = MagicMock(return_value=[0.1] * 768)
        qdrant = MagicMock()
        vs = VectorStore(client=qdrant, collection_name="test")
        call_count = 0

        def _side_effect(query_vec, top_k=5):
            nonlocal call_count
            result = search_hits_per_query[call_count] if call_count < len(search_hits_per_query) else []
            call_count += 1
            return result

        vs.search = MagicMock(side_effect=_side_effect)
        return llm, vs

    def test_returns_merged_hits_and_queries(self):
        llm, vs = self._build_mocks(
            "1. Alt query one\n2. Alt query two",
            [[_hit("chunk A", score=0.9)], [_hit("chunk B", score=0.8)], [_hit("chunk A", score=0.85)]],
        )
        merged, queries = multi_query_search("original?", llm, vs, top_k=5, num_queries=2)
        assert len(queries) == 3
        assert queries[0] == "original?"
        assert len(merged) == 2
        assert merged[0]["score"] == 0.9

    def test_calls_embed_for_each_query(self):
        llm, vs = self._build_mocks("1. Q1\n2. Q2", [[], [], []])
        multi_query_search("q", llm, vs, top_k=3, num_queries=2)
        assert llm.embed_single.call_count == 3

    def test_calls_search_for_each_query(self):
        llm, vs = self._build_mocks("1. Q1\n2. Q2\n3. Q3", [[], [], [], []])
        multi_query_search("q", llm, vs, top_k=3, num_queries=3)
        assert vs.search.call_count == 4

    def test_handles_empty_search_results(self):
        llm, vs = self._build_mocks("1. Q1\n2. Q2", [[], [], []])
        merged, queries = multi_query_search("q", llm, vs, top_k=5, num_queries=2)
        assert merged == []
        assert len(queries) == 3

    def test_llm_failure_falls_back_to_single_query(self):
        client = MagicMock()
        llm = LLMService(client=client, embed_model="nomic-embed-text", llm_model="llama3.2")
        llm.generate = MagicMock(side_effect=RuntimeError("down"))
        llm.embed_single = MagicMock(return_value=[0.1] * 768)
        qdrant = MagicMock()
        vs = VectorStore(client=qdrant, collection_name="test")
        vs.search = MagicMock(return_value=[_hit("fallback chunk", score=0.88)])
        merged, queries = multi_query_search("q", llm, vs, top_k=5, num_queries=5)
        assert len(queries) == 1
        assert llm.embed_single.call_count == 1
        assert vs.search.call_count == 1
        assert merged[0]["text"] == "fallback chunk"
