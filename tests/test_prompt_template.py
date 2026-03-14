"""Snapshot tests for RAG prompt templates."""

import pytest

from api.services.llm_service import RAG_SYSTEM_PROMPT, LLMService, _estimate_tokens
from api.services.rag_service import build_rag_context

pytestmark = pytest.mark.unit

EXPECTED_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
    "If the context doesn't contain enough information, say so clearly. "
    "Cite sources using [Source N] notation."
)


class TestSystemPromptSnapshot:
    def test_system_prompt_exact_match(self):
        assert RAG_SYSTEM_PROMPT == EXPECTED_SYSTEM_PROMPT

    def test_system_prompt_contains_key_instructions(self):
        assert "ONLY" in RAG_SYSTEM_PROMPT
        assert "context" in RAG_SYSTEM_PROMPT.lower()
        assert "source" in RAG_SYSTEM_PROMPT.lower()

    def test_system_prompt_token_budget(self):
        tokens = _estimate_tokens(RAG_SYSTEM_PROMPT)
        assert tokens < 100


class TestPromptRendering:
    @pytest.fixture
    def llm(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        return LLMService(client=client, embed_model="nomic-embed-text", llm_model="llama3.2")

    def test_message_structure_no_history(self, llm):
        messages = llm._build_messages(context="doc context", question="What is X?")
        assert len(messages) == 2
        assert messages[0] == {"role": "system", "content": RAG_SYSTEM_PROMPT}
        assert messages[1]["role"] == "user"
        assert "Context:" in messages[1]["content"]
        assert "doc context" in messages[1]["content"]
        assert "Question: What is X?" in messages[1]["content"]

    def test_message_structure_with_history(self, llm):
        history = [
            {"role": "user", "content": "prev question"},
            {"role": "assistant", "content": "prev answer"},
        ]
        messages = llm._build_messages(context="doc context", question="follow-up?", history=history)
        assert len(messages) == 4
        assert messages[1] == {"role": "user", "content": "prev question"}
        assert messages[2] == {"role": "assistant", "content": "prev answer"}

    def test_user_prompt_format_snapshot(self, llm):
        messages = llm._build_messages(context="THE_CONTEXT", question="THE_QUESTION")
        user_msg = messages[-1]["content"]
        assert user_msg == "Context:\nTHE_CONTEXT\n\nQuestion: THE_QUESTION"

    def test_context_block_format(self):
        chunks = [{"text": "chunk content", "source": "doc.pdf", "page": 5, "score": 0.9}]
        context = build_rag_context(chunks)
        assert context == "[doc.pdf (page 5)] chunk content"

    def test_context_block_no_page(self):
        chunks = [{"text": "text here", "source": "notes.txt", "page": None, "score": 0.8}]
        context = build_rag_context(chunks)
        assert context == "[notes.txt] text here"

    def test_multi_chunk_context_separator(self):
        chunks = [
            {"text": "first", "source": "a.pdf", "page": 1, "score": 0.9},
            {"text": "second", "source": "b.pdf", "page": 2, "score": 0.8},
        ]
        context = build_rag_context(chunks)
        assert "\n\n" in context
        parts = context.split("\n\n")
        assert len(parts) == 2
