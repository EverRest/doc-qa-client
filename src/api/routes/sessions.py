"""Session management routes."""

from fastapi import APIRouter

from api.dependencies import get_memory

router = APIRouter()


@router.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear conversation history for a session."""
    _memory = get_memory()
    if _memory:
        _memory.clear(session_id)
    return {"status": "cleared", "session_id": session_id}
