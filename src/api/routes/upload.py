"""Upload routes: async file upload with background processing and SSE progress."""

import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from api.config import get_settings
from api.dependencies import (
    documents,
    ensure_collection,
    evict_expired_tasks,
    get_llm,
    get_vs,
    upload_tasks,
)
from api.logging_config import get_logger
from api.models.response_models import DocumentInfo, UploadTaskResponse, UploadTaskStatus
from ingestion.document_parser import SUPPORTED_EXTENSIONS
from ingestion.pipeline import process_document

logger = get_logger(__name__)
router = APIRouter()

_UPLOAD_FILE = File()


def _process_upload(task_id: str, content: bytes, filename: str) -> None:
    """Run the full upload pipeline in a background thread with per-batch progress."""
    import api.dependencies as deps

    task = upload_tasks[task_id]
    s = get_settings()

    try:
        task.status = "extracting"
        task.progress = None
        try:
            chunks = process_document(content, filename, chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)
        except Exception as exc:
            logger.error("document_processing_failed", filename=filename, error=str(exc))
            task.status = "failed"
            task.error = f"Failed to process {filename}: {exc}"
            return

        if not chunks:
            task.status = "failed"
            task.error = "No text could be extracted from the file"
            return

        total = len(chunks)
        task.status = "chunking"
        task.progress = f"{total} chunks"

        texts = [c.text for c in chunks]
        llm = get_llm()

        task.status = "embedding"
        embed_batch = s.embed_batch_size
        all_vectors: list[list[float]] = []
        for batch_start in range(0, total, embed_batch):
            batch_end = min(batch_start + embed_batch, total)
            task.progress = f"{batch_start}/{total} chunks"
            batch_vectors = llm.embed(texts[batch_start:batch_end])
            all_vectors.extend(batch_vectors)
        task.progress = f"{total}/{total} chunks"

        task.status = "indexing"
        upsert_batch = s.upsert_batch_size
        doc_id = str(uuid.uuid4())
        payloads = [
            {"source": filename, "page": c.page, "document_id": doc_id, "chunk_idx": c.chunk_idx}
            for c in chunks
        ]
        vs = get_vs()
        total_batches = max(1, (total - 1) // upsert_batch + 1)
        for batch_idx, batch_start in enumerate(range(0, total, upsert_batch)):
            batch_end = min(batch_start + upsert_batch, total)
            task.progress = f"batch {batch_idx + 1}/{total_batches}"
            deps.next_id = vs.upsert_chunks(
                texts[batch_start:batch_end],
                all_vectors[batch_start:batch_end],
                payloads[batch_start:batch_end],
                start_id=deps.next_id,
            )

        meta = {
            "document_id": doc_id,
            "filename": filename,
            "chunks": total,
            "uploaded_at": datetime.now().isoformat(),
        }
        documents[doc_id] = meta
        task.status = "completed"
        task.progress = None
        task.result = DocumentInfo(**meta)
        logger.info("document_uploaded", filename=filename, chunks=total, document_id=doc_id)

    except Exception as exc:
        logger.error("upload_task_failed", task_id=task_id, filename=filename, error=str(exc))
        task.status = "failed"
        task.error = str(exc)


@router.post("/upload", response_model=UploadTaskResponse, status_code=202)
async def upload_document(file: UploadFile = _UPLOAD_FILE):
    """Accept a document and process it in the background."""
    evict_expired_tasks()

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}. Supported: {supported}")

    ensure_collection()
    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    task_id = str(uuid.uuid4())
    upload_tasks[task_id] = UploadTaskStatus(
        task_id=task_id,
        status="processing",
        filename=file.filename,
    )

    asyncio.get_event_loop().run_in_executor(None, _process_upload, task_id, content, file.filename)

    logger.info("upload_task_started", task_id=task_id, filename=file.filename)
    return UploadTaskResponse(task_id=task_id, status="processing", filename=file.filename)


@router.get("/upload/status/{task_id}")
async def upload_status_sse(task_id: str):
    """Stream upload progress as SSE events until completed or failed."""
    if task_id not in upload_tasks:
        raise HTTPException(status_code=404, detail="Task not found")

    async def event_stream():
        last_status = None
        last_progress = None
        while True:
            task = upload_tasks.get(task_id)
            if not task:
                yield f"data: {json.dumps({'status': 'not_found'})}\n\n"
                break

            if task.status != last_status or task.progress != last_progress:
                last_status = task.status
                last_progress = task.progress
                event = task.model_dump(exclude_none=True)
                yield f"data: {json.dumps(event)}\n\n"

            if task.status in ("completed", "failed"):
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/upload/status/{task_id}/poll", response_model=UploadTaskStatus)
async def upload_status_poll(task_id: str):
    """Single JSON snapshot of upload task status."""
    if task_id not in upload_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    return upload_tasks[task_id]
