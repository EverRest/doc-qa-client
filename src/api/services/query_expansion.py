"""Multi-Query Retrieval: expand user questions into diverse search queries.

Generates N alternative queries from the user's original question, searches with
each, and merges results by keeping the highest score per unique chunk.
"""

import re

from api.logging_config import get_logger
from api.repositories.qdrant_repository import VectorStore
from api.services.llm_service import LLMService

logger = get_logger(__name__)

QUERY_EXPANSION_PROMPT = (
    "You are a search query generator for a document Q&A system. "
    "Given a user question, generate {n} different search queries that would help "
    "find relevant information to answer it. Each query should approach the topic "
    "from a different angle or focus on a different aspect. "
    "Make queries specific and optimized for semantic search.\n\n"
    "Rules:\n"
    "- Output ONLY the queries, one per line, numbered 1 through {n}\n"
    "- No explanations, no preamble, no extra text\n"
    "- Each query should be a single sentence or phrase"
)


def expand_query(question: str, llm: LLMService, num_queries: int = 5) -> list[str]:
    """Use LLM to generate diverse alternative search queries.

    Always returns the original question as the first element, followed by
    up to `num_queries` LLM-generated alternatives.
    """
    system = QUERY_EXPANSION_PROMPT.format(n=num_queries)
    user = f"User question: {question}"

    try:
        raw = llm.generate(system, user)
        alternatives = _parse_queries(raw, num_queries)
    except Exception as exc:
        logger.warning("query_expansion_failed", error=str(exc), question_length=len(question))
        return [question]

    all_queries = [question] + alternatives

    logger.info(
        "query_expansion_complete",
        original=question[:100],
        num_alternatives=len(alternatives),
        total_queries=len(all_queries),
    )
    return all_queries


def _parse_queries(raw_text: str, max_queries: int) -> list[str]:
    """Parse numbered queries from LLM output, stripping numbering and empty lines."""
    lines = raw_text.strip().split("\n")
    queries: list[str] = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        cleaned = re.sub(r"^\d+[\.\)\:\-]?\s*", "", line).strip()
        if cleaned and len(cleaned) > 3:
            queries.append(cleaned)

    return queries[:max_queries]


def multi_query_search(
    question: str,
    llm: LLMService,
    vs: VectorStore,
    top_k: int = 5,
    num_queries: int = 5,
) -> tuple[list[dict], list[str]]:
    """Expand question → embed each query → search each → merge results."""
    queries = expand_query(question, llm, num_queries)

    all_hits: list[dict] = []
    for query in queries:
        vec = llm.embed_single(query)
        hits = vs.search(vec, top_k=top_k)
        all_hits.extend(hits)

    merged = merge_results(all_hits)

    logger.info(
        "multi_query_search_complete",
        queries_count=len(queries),
        raw_hits=len(all_hits),
        merged_hits=len(merged),
        top_score=round(merged[0]["score"], 4) if merged else 0,
    )
    return merged, queries


def merge_results(all_hits: list[dict]) -> list[dict]:
    """Deduplicate hits by text content, keeping the highest score per unique chunk."""
    best: dict[str, dict] = {}
    for hit in all_hits:
        key = hit["text"]
        if key not in best or hit["score"] > best[key]["score"]:
            best[key] = hit

    return sorted(best.values(), key=lambda h: h["score"], reverse=True)
