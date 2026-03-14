"""RAG Pipeline v2: Retrieval + Generation with context budget and source attribution.

Pipeline steps:
  1. Query     — user asks a question
  1b. Expand   — (optional) generate N diverse sub-queries via LLM
  2. Embed     — question text(s) → vector embedding(s)
  3. Search    — find top-k similar chunks in Qdrant
  3b. Merge    — (optional) deduplicate hits across queries, keep best scores
  4. Rank      — filter by min_score, sort by relevance
  5. Budget    — trim chunks to fit context window token limit
  6. Prompt    — build augmented prompt with [Source] attribution
  7. Generate  — LLM produces answer grounded in context
"""

from collections.abc import Iterator
from dataclasses import dataclass, field

from api.logging_config import get_logger
from api.repositories.qdrant_repository import VectorStore
from api.services.llm_service import LLMService, _estimate_tokens
from api.services.query_expansion import multi_query_search

logger = get_logger(__name__)

_PROMPT_OVERHEAD_TOKENS = 200


@dataclass
class PipelineResult:
    """Complete result of a RAG pipeline run."""

    answer: str
    sources: list[dict]
    chunks_retrieved: int
    chunks_used: int
    context_tokens: int
    context_budget: int
    queries_used: list[str] = field(default_factory=list)


def build_rag_context(chunks: list[dict]) -> str:
    """Build the context block with source attribution per chunk."""
    return "\n\n".join(f"[{_source_label(c)}] {c['text']}" for c in chunks)


def _source_label(chunk: dict) -> str:
    label = chunk.get("source", "unknown")
    if chunk.get("page"):
        label += f" (page {chunk['page']})"
    return label


def rank_and_filter(hits: list[dict], min_score: float = 0.0) -> list[dict]:
    """Filter out low-relevance chunks and sort by score descending."""
    filtered = [h for h in hits if h["score"] >= min_score]
    filtered.sort(key=lambda h: h["score"], reverse=True)
    return filtered


def select_within_budget(
    chunks: list[dict],
    budget_tokens: int,
) -> tuple[list[dict], int]:
    """Select chunks that fit within the context window token budget."""
    selected: list[dict] = []
    tokens_used = 0

    for chunk in chunks:
        chunk_tokens = _estimate_tokens(chunk["text"])
        if tokens_used + chunk_tokens > budget_tokens and selected:
            logger.info(
                "context_budget_trimmed",
                budget=budget_tokens,
                tokens_used=tokens_used,
                chunks_dropped=len(chunks) - len(selected),
            )
            break
        selected.append(chunk)
        tokens_used += chunk_tokens

    return selected, tokens_used


def run(
    question: str,
    llm: LLMService,
    vs: VectorStore,
    top_k: int = 5,
    context_budget: int = 3500,
    min_score: float = 0.0,
    history: list[dict[str, str]] | None = None,
    multi_query: bool = False,
    num_queries: int = 5,
) -> PipelineResult:
    """Execute the full RAG pipeline (sync)."""
    queries_used: list[str] = [question]

    if multi_query:
        hits, queries_used = multi_query_search(question, llm, vs, top_k, num_queries)
    else:
        query_vec = llm.embed_single(question)
        hits = vs.search(query_vec, top_k=top_k)

    chunks_retrieved = len(hits)

    if not hits:
        logger.info("pipeline_no_results", question_length=len(question), multi_query=multi_query)
        return PipelineResult(
            answer="No relevant documents found. Please upload a document first.",
            sources=[],
            chunks_retrieved=0,
            chunks_used=0,
            context_tokens=0,
            context_budget=context_budget,
            queries_used=queries_used,
        )

    ranked = rank_and_filter(hits, min_score=min_score)

    if not ranked:
        logger.info(
            "pipeline_all_filtered",
            chunks_retrieved=chunks_retrieved,
            min_score=min_score,
            multi_query=multi_query,
        )
        return PipelineResult(
            answer="Retrieved documents were not relevant enough to answer confidently. Try rephrasing your question.",
            sources=[],
            chunks_retrieved=chunks_retrieved,
            chunks_used=0,
            context_tokens=0,
            context_budget=context_budget,
            queries_used=queries_used,
        )

    selected, context_tokens = select_within_budget(ranked, context_budget)
    context = build_rag_context(selected)
    answer = llm.answer(question, context, history=history)
    sources = _build_sources(selected)

    logger.info(
        "pipeline_complete",
        question_length=len(question),
        chunks_retrieved=chunks_retrieved,
        chunks_used=len(selected),
        context_tokens=context_tokens,
        context_budget=context_budget,
        history_turns=len(history) if history else 0,
        multi_query=multi_query,
        queries_count=len(queries_used),
        budget_used_pct=round(context_tokens / context_budget * 100, 1) if context_budget else 0,
        top_score=round(selected[0]["score"], 4),
    )

    return PipelineResult(
        answer=answer,
        sources=sources,
        chunks_retrieved=chunks_retrieved,
        chunks_used=len(selected),
        context_tokens=context_tokens,
        context_budget=context_budget,
        queries_used=queries_used,
    )


def run_stream(
    question: str,
    llm: LLMService,
    vs: VectorStore,
    top_k: int = 5,
    context_budget: int = 3500,
    min_score: float = 0.0,
    history: list[dict[str, str]] | None = None,
    multi_query: bool = False,
    num_queries: int = 5,
) -> tuple[list[dict], int, int, Iterator[str] | None, list[str]]:
    """Execute the retrieval part and return a token stream.

    Returns (sources, chunks_used, context_tokens, token_iterator, queries_used).
    """
    queries_used: list[str] = [question]

    if multi_query:
        hits, queries_used = multi_query_search(question, llm, vs, top_k, num_queries)
    else:
        query_vec = llm.embed_single(question)
        hits = vs.search(query_vec, top_k=top_k)

    if not hits:
        return [], 0, 0, None, queries_used

    ranked = rank_and_filter(hits, min_score=min_score)

    if not ranked:
        return [], 0, 0, None, queries_used

    selected, context_tokens = select_within_budget(ranked, context_budget)
    context = build_rag_context(selected)
    sources = _build_sources(selected)

    logger.info(
        "pipeline_stream_start",
        question_length=len(question),
        chunks_used=len(selected),
        context_tokens=context_tokens,
        context_budget=context_budget,
        history_turns=len(history) if history else 0,
        multi_query=multi_query,
        queries_count=len(queries_used),
    )

    stream = llm.answer_stream(question, context, history=history)
    return sources, len(selected), context_tokens, stream, queries_used


def _build_sources(chunks: list[dict]) -> list[dict]:
    """Build source attribution list from selected chunks."""
    return [
        {
            "document": c.get("source", "unknown"),
            "page": c.get("page"),
            "excerpt": c["text"][:200],
            "score": round(c["score"], 4),
        }
        for c in chunks
    ]
