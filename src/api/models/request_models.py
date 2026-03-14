"""Pydantic models for API request validation."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    session_id: str | None = Field(default=None, description="Session ID for multi-turn conversation memory")
