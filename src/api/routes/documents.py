"""Document listing route."""

from fastapi import APIRouter

from api.dependencies import documents
from api.models.response_models import DocumentInfo

router = APIRouter()


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    """List all uploaded documents."""
    return [DocumentInfo(**d) for d in documents.values()]
