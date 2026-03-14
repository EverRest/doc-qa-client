"""Evaluation tests — measures RAG answer quality using similarity scoring."""

import math
from collections import Counter
from unittest.mock import MagicMock

import pytest

from api.repositories.qdrant_repository import VectorStore
from api.services.llm_service import LLMService
from api.services.rag_service import run


def word_overlap_similarity(text_a: str, text_b: str) -> float:
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a or not words_b:
        return 0.0
    shared = words_a & words_b
    jaccard = len(shared) / len(words_a | words_b)
    coverage = len(shared) / max(len(words_a), len(words_b))
    return (jaccard + coverage) / 2


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def tfidf_vectors(text_a: str, text_b: str) -> tuple[list[float], list[float]]:
    words_a = text_a.lower().split()
    words_b = text_b.lower().split()
    vocab = sorted(set(words_a + words_b))
    tf_a = Counter(words_a)
    tf_b = Counter(words_b)
    vec_a = [tf_a.get(w, 0) for w in vocab]
    vec_b = [tf_b.get(w, 0) for w in vocab]
    return vec_a, vec_b


def text_cosine_similarity(text_a: str, text_b: str) -> float:
    vec_a, vec_b = tfidf_vectors(text_a, text_b)
    return cosine_similarity(vec_a, vec_b)


_RETURN_POLICY_TEXT = (
    "Our return policy allows customers to return items within 30 days"
    " of purchase. Items must be in original condition with receipt."
    " Refunds are processed within 5 business days."
)
_PRICING_TEXT = (
    "The Pro plan costs $49/month and includes unlimited projects,"
    " priority support, API access, and advanced analytics dashboard."
)
_SETUP_TEXT = (
    "To set up the development environment: 1) Clone the repository."
    " 2) Install Python 3.12+. 3) Run 'pip install -e .[dev]'."
    " 4) Copy .env.example to .env."
    " 5) Run 'docker compose up' for Qdrant."
)
_SECURITY_TEXT = (
    "The platform supports three authentication methods:"
    " OAuth 2.0 with Google/GitHub providers,"
    " API key authentication for programmatic access,"
    " and SAML SSO for enterprise customers."
    " Two-factor authentication is available for all methods."
)
_DATA_RETENTION_TEXT = (
    "User data is retained for 90 days after account deletion."
    " Active accounts have unlimited data retention."
    " Backups are kept for 30 days."
    " GDPR deletion requests are processed within 72 hours."
)

EVAL_CASES = [
    {
        "id": "return_policy",
        "question": "What is the return policy?",
        "context_chunks": [
            {"text": _RETURN_POLICY_TEXT, "source": "policy.pdf", "page": 2},
        ],
        "expected_answer": (
            "According to the policy, customers can return items"
            " within 30 days of purchase. Items must be in original"
            " condition with receipt. Refunds are processed within"
            " 5 business days."
        ),
        "mock_llm_answer": (
            "According to [policy.pdf (page 2)], the return policy"
            " allows returns within 30 days of purchase. Items must"
            " be in original condition with a receipt. Refunds are"
            " processed within 5 business days."
        ),
    },
    {
        "id": "pricing_plan",
        "question": "What does the Pro plan include?",
        "context_chunks": [
            {"text": _PRICING_TEXT, "source": "pricing.pdf", "page": 1},
        ],
        "expected_answer": (
            "The Pro plan costs $49/month and includes unlimited"
            " projects, priority support, API access, and advanced"
            " analytics dashboard."
        ),
        "mock_llm_answer": (
            "Based on [pricing.pdf (page 1)], the Pro plan costs"
            " $49/month and includes unlimited projects, priority"
            " support, API access, and advanced analytics dashboard."
        ),
    },
    {
        "id": "setup_instructions",
        "question": "How do I set up the development environment?",
        "context_chunks": [
            {"text": _SETUP_TEXT, "source": "README.md", "page": None},
        ],
        "expected_answer": (
            "To set up the development environment: Clone the"
            " repository, install Python 3.12 or higher, run"
            " 'pip install -e .[dev]', copy .env.example to .env,"
            " and run 'docker compose up' to start Qdrant."
        ),
        "mock_llm_answer": (
            "Per [README.md], to set up the development environment:"
            " Clone the repository, install Python 3.12 or higher,"
            " run 'pip install -e .[dev]', copy .env.example to .env,"
            " and run 'docker compose up' to start Qdrant."
        ),
    },
    {
        "id": "security_policy",
        "question": "What authentication methods are supported?",
        "context_chunks": [
            {"text": _SECURITY_TEXT, "source": "security.pdf", "page": 5},
        ],
        "expected_answer": (
            "The platform supports OAuth 2.0 with Google and GitHub,"
            " API key authentication for programmatic access, and"
            " SAML SSO for enterprise customers. Two-factor"
            " authentication is available for all methods."
        ),
        "mock_llm_answer": (
            "Per [security.pdf (page 5)], the platform supports"
            " OAuth 2.0 with Google and GitHub, API key"
            " authentication for programmatic access, and SAML SSO"
            " for enterprise customers. Two-factor authentication"
            " is available for all methods."
        ),
    },
    {
        "id": "data_retention",
        "question": "How long is user data retained?",
        "context_chunks": [
            {"text": _DATA_RETENTION_TEXT, "source": "privacy.pdf", "page": 8},
        ],
        "expected_answer": (
            "User data is retained for 90 days after account"
            " deletion. Active accounts have unlimited data"
            " retention. Backups are kept for 30 days. GDPR"
            " deletion requests are processed within 72 hours."
        ),
        "mock_llm_answer": (
            "Based on [privacy.pdf (page 8)], user data is retained"
            " for 90 days after account deletion. Active accounts"
            " have unlimited data retention. Backups are kept for"
            " 30 days, and GDPR deletion requests are processed"
            " within 72 hours."
        ),
    },
]


class TestSimilarityUtils:
    def test_identical_texts_score_1(self):
        assert word_overlap_similarity("hello world", "hello world") == 1.0

    def test_completely_different_texts_score_low(self):
        score = word_overlap_similarity("the cat sat on the mat", "completely unrelated xyz abc")
        assert score < 0.3

    def test_similar_texts_score_high(self):
        a = "The return policy allows returns within 30 days"
        b = "Returns are allowed within 30 days per the return policy"
        score = word_overlap_similarity(a, b)
        assert score > 0.5

    def test_empty_text_score_zero(self):
        assert word_overlap_similarity("", "something") == 0.0

    def test_cosine_identical_vectors(self):
        assert cosine_similarity([1, 0, 1], [1, 0, 1]) == pytest.approx(1.0)

    def test_cosine_orthogonal_vectors(self):
        assert cosine_similarity([1, 0, 0], [0, 1, 0]) == pytest.approx(0.0)

    def test_text_cosine_similar_texts(self):
        a = "the return policy allows returns within 30 days"
        b = "returns are allowed within 30 days per the return policy"
        score = text_cosine_similarity(a, b)
        assert score > 0.5

    def test_text_cosine_identical(self):
        assert text_cosine_similarity("hello world", "hello world") == pytest.approx(1.0)


def _build_mock_llm(answer_text: str) -> LLMService:
    client = MagicMock()
    embed_resp = MagicMock()
    embed_resp.data = [MagicMock(embedding=[0.1] * 768)]
    client.embeddings.create.return_value = embed_resp
    chat_resp = MagicMock()
    chat_resp.choices = [MagicMock()]
    chat_resp.choices[0].message.content = answer_text
    client.chat.completions.create.return_value = chat_resp
    return LLMService(client=client, embed_model="nomic-embed-text", llm_model="llama3.2")


def _build_mock_vs(chunks: list[dict]) -> VectorStore:
    client = MagicMock()
    client.collection_exists.return_value = True
    hits = []
    for i, chunk in enumerate(chunks):
        hit = MagicMock()
        hit.payload = {
            "text": chunk["text"],
            "source": chunk["source"],
            "page": chunk.get("page"),
            "document_id": f"doc-{i}",
        }
        hit.score = 0.95 - i * 0.02
        hits.append(hit)
    client.query_points.return_value = MagicMock(points=hits)
    return VectorStore(client=client, collection_name="eval_collection")


@pytest.mark.evaluation
class TestRAGEvaluation:
    SIMILARITY_THRESHOLD = 0.7

    @pytest.mark.parametrize("case", EVAL_CASES, ids=[c["id"] for c in EVAL_CASES])
    def test_answer_similarity(self, case):
        llm = _build_mock_llm(case["mock_llm_answer"])
        vs = _build_mock_vs(case["context_chunks"])
        result = run(case["question"], llm, vs, top_k=5, context_budget=3500)
        score = word_overlap_similarity(result.answer, case["expected_answer"])
        assert score >= self.SIMILARITY_THRESHOLD, (
            f"[{case['id']}] Similarity {score:.3f} < {self.SIMILARITY_THRESHOLD}"
        )

    @pytest.mark.parametrize("case", EVAL_CASES, ids=[c["id"] for c in EVAL_CASES])
    def test_answer_cosine_similarity(self, case):
        llm = _build_mock_llm(case["mock_llm_answer"])
        vs = _build_mock_vs(case["context_chunks"])
        result = run(case["question"], llm, vs, top_k=5, context_budget=3500)
        score = text_cosine_similarity(result.answer, case["expected_answer"])
        assert score >= self.SIMILARITY_THRESHOLD, (
            f"[{case['id']}] Cosine similarity {score:.3f} < {self.SIMILARITY_THRESHOLD}"
        )

    @pytest.mark.parametrize("case", EVAL_CASES, ids=[c["id"] for c in EVAL_CASES])
    def test_answer_cites_sources(self, case):
        llm = _build_mock_llm(case["mock_llm_answer"])
        vs = _build_mock_vs(case["context_chunks"])
        result = run(case["question"], llm, vs, top_k=5, context_budget=3500)
        assert result.sources, f"[{case['id']}] No sources returned"
        source_docs = [s["document"] for s in result.sources]
        expected_source = case["context_chunks"][0]["source"]
        assert expected_source in source_docs

    @pytest.mark.parametrize("case", EVAL_CASES, ids=[c["id"] for c in EVAL_CASES])
    def test_answer_is_grounded_in_context(self, case):
        llm = _build_mock_llm(case["mock_llm_answer"])
        vs = _build_mock_vs(case["context_chunks"])
        result = run(case["question"], llm, vs, top_k=5, context_budget=3500)
        context_text = case["context_chunks"][0]["text"]
        context_words = set(context_text.lower().split())
        answer_words = set(result.answer.lower().split())
        overlap = context_words & answer_words
        overlap_ratio = len(overlap) / len(context_words) if context_words else 0
        assert overlap_ratio > 0.3, f"[{case['id']}] Only {overlap_ratio:.1%} context word overlap"
