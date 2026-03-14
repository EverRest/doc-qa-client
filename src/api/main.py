"""FastAPI application with structured logging, error handling, and conversation memory."""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import api.dependencies as deps
from api.config import get_settings
from api.exceptions import ServiceError
from api.logging_config import get_logger, setup_logging
from api.models.response_models import ErrorResponse, HealthResponse
from api.routes import ask, documents, sessions, upload
from api.services.memory_service import ConversationMemory

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Initialize logging, services, and conversation memory on startup."""
    s = get_settings()
    setup_logging("DEBUG" if s.debug else "INFO")
    logger.info("app_starting", version="1.1.0", debug=s.debug, llm_model=s.llm_model, embed_model=s.embed_model)

    deps.memory = ConversationMemory(
        redis_url=s.redis_url,
        window_size=s.memory_window,
        ttl_seconds=s.session_ttl,
    )
    logger.info("memory_initialized", redis_available=deps.memory.available, window_size=s.memory_window)

    try:
        deps.ensure_collection()
        logger.info("app_ready", collection=s.collection_name)
    except Exception as exc:
        logger.warning("startup_init_failed", error=str(exc))
    yield
    logger.info("app_shutdown")


app = FastAPI(
    title="Document Q&A API",
    description="RAG-powered question answering over documents with multi-turn conversation memory",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global exception handlers ─────────────────────────────────────────


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError):
    logger.error(
        "service_error",
        status_code=exc.status_code,
        error_type=type(exc).__name__,
        detail=exc.detail,
        path=request.url.path,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(error=exc.user_message).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.error(
        "unhandled_error",
        error_type=type(exc).__name__,
        error=str(exc),
        path=request.url.path,
        exc_info=True,
    )
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(error="An unexpected error occurred. Please try again.").model_dump(),
    )


# ── Request logging middleware ─────────────────────────────────────────


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency = (time.perf_counter() - start) * 1000
    logger.info(
        "http_request",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=round(latency, 1),
    )
    return response


# ── Routes ─────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
async def health():
    vs = deps.get_vs()
    return HealthResponse(
        status="ok",
        documents_count=len(deps.documents),
        collection_ready=vs.collection_exists,
    )


app.include_router(upload.router)
app.include_router(ask.router)
app.include_router(documents.router)
app.include_router(sessions.router)
