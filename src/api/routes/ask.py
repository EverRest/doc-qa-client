"""Ask routes: RAG question answering with streaming support."""

import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from api.config import get_settings
from api.dependencies import ensure_collection, get_llm, get_memory, get_trimmed_history, get_vs
from api.exceptions import ServiceError
from api.models.request_models import AskRequest
from api.models.response_models import AskResponse, PipelineInfo, SourceInfo
from api.services.rag_service import run as run_pipeline
from api.services.rag_service import run_stream as run_pipeline_stream

router = APIRouter()


@router.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    """Full RAG pipeline with conversation memory."""
    ensure_collection()
    s = get_settings()
    _memory = get_memory()

    history_messages = get_trimmed_history(req.session_id, s.history_token_budget)
    retrieval_budget = s.context_budget - s.history_token_budget if history_messages else s.context_budget

    result = run_pipeline(
        question=req.question,
        llm=get_llm(),
        vs=get_vs(),
        top_k=req.top_k,
        context_budget=retrieval_budget,
        min_score=s.min_score,
        history=history_messages or None,
        multi_query=s.multi_query_enabled,
        num_queries=s.multi_query_count,
    )

    if req.session_id and _memory:
        _memory.add_message(req.session_id, "user", req.question)
        _memory.add_message(req.session_id, "assistant", result.answer)

    sources = [SourceInfo(**src) for src in result.sources]
    pipeline_info = PipelineInfo(
        chunks_retrieved=result.chunks_retrieved,
        chunks_used=result.chunks_used,
        context_tokens=result.context_tokens,
        context_budget=result.context_budget,
        queries_used=result.queries_used,
    )

    return AskResponse(answer=result.answer, sources=sources, pipeline=pipeline_info)


@router.post("/ask/stream")
async def ask_stream(req: AskRequest):
    """Stream answer tokens via SSE, with conversation memory."""
    ensure_collection()
    s = get_settings()
    _memory = get_memory()

    history_messages = get_trimmed_history(req.session_id, s.history_token_budget)
    retrieval_budget = s.context_budget - s.history_token_budget if history_messages else s.context_budget

    sources, chunks_used, context_tokens, stream, queries_used = run_pipeline_stream(
        question=req.question,
        llm=get_llm(),
        vs=get_vs(),
        top_k=req.top_k,
        context_budget=retrieval_budget,
        min_score=s.min_score,
        history=history_messages or None,
        multi_query=s.multi_query_enabled,
        num_queries=s.multi_query_count,
    )

    if stream is None:
        if req.session_id and _memory:
            no_results_msg = "No relevant documents found." if chunks_used == 0 else "Not relevant enough."
            _memory.add_message(req.session_id, "user", req.question)
            _memory.add_message(req.session_id, "assistant", no_results_msg)

        async def empty():
            yield f"data: {json.dumps({'type': 'sources', 'sources': []})}\n\n"
            no_results_msg = (
                "No relevant documents found."
                if chunks_used == 0
                else "Retrieved documents were not relevant enough."
            )
            yield f"data: {json.dumps({'type': 'token', 'content': no_results_msg})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(empty(), media_type="text/event-stream")

    if req.session_id and _memory:
        _memory.add_message(req.session_id, "user", req.question)

    async def generate():
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        pipeline_meta = {
            "type": "pipeline",
            "chunks_used": chunks_used,
            "context_tokens": context_tokens,
            "context_budget": retrieval_budget,
            "queries_used": queries_used,
        }
        yield f"data: {json.dumps(pipeline_meta)}\n\n"

        full_answer = ""
        try:
            for token in stream:
                full_answer += token
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except ServiceError as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': exc.user_message})}\n\n"

        if req.session_id and _memory and full_answer:
            _memory.add_message(req.session_id, "assistant", full_answer)

        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
