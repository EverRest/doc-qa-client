"""Conversation memory backed by Redis — window memory with token-aware trimming.

Stores the last N messages per session. When building the LLM prompt, trims
oldest messages to fit within the history token budget. Gracefully degrades
to stateless if Redis is unavailable.
"""

import json

import redis

from api.logging_config import get_logger
from api.services.llm_service import _estimate_tokens

logger = get_logger(__name__)

Message = dict[str, str]  # {"role": "user"|"assistant", "content": "..."}


class ConversationMemory:
    """Window-based conversation memory stored in Redis."""

    def __init__(self, redis_url: str, window_size: int = 20, ttl_seconds: int = 3600):
        self._window_size = window_size
        self._ttl = ttl_seconds
        try:
            self._redis: redis.Redis | None = redis.from_url(redis_url, decode_responses=True)
            self._redis.ping()
            logger.info("memory_redis_connected", url=redis_url)
        except Exception as exc:
            logger.warning("memory_redis_unavailable", error=str(exc))
            self._redis = None

    @property
    def available(self) -> bool:
        return self._redis is not None

    def _key(self, session_id: str) -> str:
        return f"session:{session_id}:messages"

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Append a message to the session history."""
        if not self._redis:
            return
        try:
            key = self._key(session_id)
            msg = json.dumps({"role": role, "content": content})
            self._redis.rpush(key, msg)
            self._redis.ltrim(key, -self._window_size, -1)
            self._redis.expire(key, self._ttl)
        except Exception as exc:
            logger.warning("memory_add_failed", session_id=session_id, error=str(exc))

    def get_history(self, session_id: str) -> list[Message]:
        """Retrieve conversation history for a session."""
        if not self._redis:
            return []
        try:
            key = self._key(session_id)
            raw = self._redis.lrange(key, 0, -1)
            return [json.loads(m) for m in raw]
        except Exception as exc:
            logger.warning("memory_get_failed", session_id=session_id, error=str(exc))
            return []

    def clear(self, session_id: str) -> None:
        """Delete all messages for a session."""
        if not self._redis:
            return
        try:
            self._redis.delete(self._key(session_id))
            logger.info("memory_cleared", session_id=session_id)
        except Exception as exc:
            logger.warning("memory_clear_failed", session_id=session_id, error=str(exc))

    def get_session_ids(self) -> list[str]:
        """List all active session IDs."""
        if not self._redis:
            return []
        try:
            keys = self._redis.keys("session:*:messages")
            return [k.split(":")[1] for k in keys]
        except Exception as exc:
            logger.warning("memory_list_failed", error=str(exc))
            return []


def trim_history_to_budget(history: list[Message], token_budget: int) -> list[Message]:
    """Trim conversation history to fit within a token budget.

    Priority: newer messages are more important. Drops oldest messages first.
    """
    if not history or token_budget <= 0:
        return []

    selected: list[Message] = []
    tokens_used = 0

    for msg in reversed(history):
        msg_tokens = _estimate_tokens(msg["content"])
        if tokens_used + msg_tokens > token_budget:
            break
        selected.append(msg)
        tokens_used += msg_tokens

    selected.reverse()

    if len(selected) < len(history):
        logger.info(
            "history_trimmed",
            original_messages=len(history),
            kept_messages=len(selected),
            tokens_used=tokens_used,
            token_budget=token_budget,
        )

    return selected


def history_to_messages(history: list[Message]) -> list[dict[str, str]]:
    """Convert memory history to OpenAI-compatible message dicts."""
    return [{"role": m["role"], "content": m["content"]} for m in history]
