"""Ollama LLM wrapper with structured logging, retry, and timeout.

Every LLM call is logged as JSON with: model, prompt_hash, token_count, latency_ms, cost_estimate.
Transient errors trigger retry with exponential backoff.
"""

import hashlib
import time
from collections.abc import Iterator

from openai import APIConnectionError, APITimeoutError, OpenAI

from api.exceptions import EmbeddingError, LLMTimeoutError, LLMUnavailableError
from api.logging_config import get_logger

logger = get_logger(__name__)

RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
    "If the context doesn't contain enough information, say so clearly. "
    "Cite sources using [Source N] notation."
)

RETRY_BASE_DELAY = 1.0
COST_PER_1K_TOKENS = 0.0001


def _prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~0.75 tokens per word."""
    return max(1, int(len(text.split()) / 0.75))


def _retry_with_backoff(func, retries: int = 3, base_delay: float = RETRY_BASE_DELAY):
    """Execute func with exponential backoff on transient errors."""
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            return func()
        except (APIConnectionError, APITimeoutError, ConnectionError, TimeoutError) as exc:
            last_exc = exc
            if attempt < retries:
                delay = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "llm_retry",
                    attempt=attempt,
                    max_retries=retries,
                    delay_s=delay,
                    error=str(exc),
                )
                time.sleep(delay)
            else:
                logger.error("llm_retries_exhausted", attempts=retries, error=str(exc))
        except Exception as exc:
            raise exc from None
    raise last_exc  # type: ignore[misc]


class LLMService:
    """Handles all Ollama API interactions with logging, retry, and timeout."""

    def __init__(
        self,
        client: OpenAI,
        embed_model: str,
        llm_model: str,
        llm_timeout: float = 30.0,
        embed_timeout: float = 30.0,
        max_retries: int = 3,
    ):
        self._client = client
        self._embed_model = embed_model
        self._llm_model = llm_model
        self._llm_timeout = llm_timeout
        self._embed_timeout = embed_timeout
        self._max_retries = max_retries

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Generate embeddings with batching, retry, and structured logging."""
        all_embeddings: list[list[float]] = []
        total_tokens = sum(_estimate_tokens(t) for t in texts)
        start = time.perf_counter()

        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]

                def _call(b=batch):
                    return self._client.embeddings.create(
                        model=self._embed_model, input=b, timeout=self._embed_timeout
                    )

                response = _retry_with_backoff(_call, retries=self._max_retries)
                all_embeddings.extend(item.embedding for item in response.data)

        except (APITimeoutError, TimeoutError) as exc:
            logger.error("embedding_timeout", model=self._embed_model, error=str(exc))
            raise EmbeddingError(f"Embedding request timed out: {exc}") from exc
        except (APIConnectionError, ConnectionError) as exc:
            logger.error("embedding_failed", model=self._embed_model, error=str(exc), texts_count=len(texts))
            raise EmbeddingError(f"Embedding service unreachable: {exc}") from exc

        latency = (time.perf_counter() - start) * 1000
        logger.info(
            "embedding_generated",
            model=self._embed_model,
            texts_count=len(texts),
            embeddings_count=len(all_embeddings),
            total_tokens=total_tokens,
            latency_ms=round(latency, 1),
            cost_estimate=round(total_tokens / 1000 * COST_PER_1K_TOKENS, 6),
        )
        return all_embeddings

    def embed_single(self, text: str) -> list[float]:
        """Generate embedding for a single text with retry and logging."""
        start = time.perf_counter()
        token_count = _estimate_tokens(text)

        try:
            def _call():
                return self._client.embeddings.create(
                    model=self._embed_model, input=[text], timeout=self._embed_timeout
                )

            response = _retry_with_backoff(_call, retries=self._max_retries)
        except (APITimeoutError, TimeoutError) as exc:
            logger.error("embed_single_timeout", model=self._embed_model, error=str(exc))
            raise EmbeddingError(f"Embedding request timed out: {exc}") from exc
        except (APIConnectionError, ConnectionError) as exc:
            logger.error("embed_single_failed", model=self._embed_model, error=str(exc))
            raise EmbeddingError(f"Embedding service unreachable: {exc}") from exc

        latency = (time.perf_counter() - start) * 1000
        logger.info(
            "embed_single",
            model=self._embed_model,
            prompt_hash=_prompt_hash(text),
            token_count=token_count,
            latency_ms=round(latency, 1),
        )
        return response.data[0].embedding

    def get_vector_size(self) -> int:
        """Detect embedding dimension by running a test query."""
        test_embedding = self.embed_single("dimension probe")
        return len(test_embedding)

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
        """General-purpose text generation (non-RAG) with retry, timeout, and logging."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        token_count = sum(_estimate_tokens(m["content"]) for m in messages)
        start = time.perf_counter()

        try:
            def _call():
                return self._client.chat.completions.create(
                    model=self._llm_model,
                    messages=messages,
                    temperature=temperature,
                    timeout=self._llm_timeout,
                )

            response = _retry_with_backoff(_call, retries=self._max_retries)
        except (APITimeoutError, TimeoutError) as exc:
            latency = round((time.perf_counter() - start) * 1000, 1)
            logger.error("llm_generate_timeout", model=self._llm_model, latency_ms=latency)
            raise LLMTimeoutError(f"LLM timed out after {self._llm_timeout}s") from exc
        except (APIConnectionError, ConnectionError) as exc:
            logger.error("llm_generate_failed", model=self._llm_model, error=str(exc))
            raise LLMUnavailableError(f"LLM unreachable: {exc}") from exc

        result = response.choices[0].message.content
        answer_tokens = _estimate_tokens(result)
        total_tokens = token_count + answer_tokens
        latency = (time.perf_counter() - start) * 1000

        logger.info(
            "llm_generate",
            model=self._llm_model,
            prompt_hash=_prompt_hash(user_prompt),
            prompt_tokens=token_count,
            answer_tokens=answer_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency, 1),
            cost_estimate=round(total_tokens / 1000 * COST_PER_1K_TOKENS, 6),
        )
        return result

    def _build_messages(
        self, context: str, question: str, history: list[dict[str, str]] | None = None
    ) -> list[dict[str, str]]:
        """Build the OpenAI messages array: system + history + current (context+question)."""
        messages: list[dict[str, str]] = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        full_prompt = f"Context:\n{context}\n\nQuestion: {question}"
        messages.append({"role": "user", "content": full_prompt})
        return messages

    def answer(
        self, question: str, context: str, history: list[dict[str, str]] | None = None
    ) -> str:
        """Generate a non-streaming answer with retry, timeout, and structured logging."""
        messages = self._build_messages(context, question, history)
        token_count = sum(_estimate_tokens(m["content"]) for m in messages)
        start = time.perf_counter()

        try:
            def _call():
                return self._client.chat.completions.create(
                    model=self._llm_model,
                    messages=messages,
                    temperature=0.1,
                    timeout=self._llm_timeout,
                )

            response = _retry_with_backoff(_call, retries=self._max_retries)
        except (APITimeoutError, TimeoutError) as exc:
            latency = round((time.perf_counter() - start) * 1000, 1)
            logger.error("llm_answer_timeout", model=self._llm_model, latency_ms=latency)
            raise LLMTimeoutError(f"LLM timed out after {self._llm_timeout}s") from exc
        except (APIConnectionError, ConnectionError) as exc:
            logger.error("llm_answer_failed", model=self._llm_model, error=str(exc))
            raise LLMUnavailableError(f"LLM unreachable: {exc}") from exc

        answer = response.choices[0].message.content
        answer_tokens = _estimate_tokens(answer)
        total_tokens = token_count + answer_tokens
        latency = (time.perf_counter() - start) * 1000

        logger.info(
            "llm_answer",
            model=self._llm_model,
            prompt_hash=_prompt_hash(messages[-1]["content"]),
            prompt_tokens=token_count,
            answer_tokens=answer_tokens,
            total_tokens=total_tokens,
            history_turns=len(history) if history else 0,
            latency_ms=round(latency, 1),
            cost_estimate=round(total_tokens / 1000 * COST_PER_1K_TOKENS, 6),
        )
        return answer

    def answer_stream(
        self, question: str, context: str, history: list[dict[str, str]] | None = None
    ) -> Iterator[str]:
        """Generate a streaming answer with retry, timeout, and structured logging."""
        messages = self._build_messages(context, question, history)
        prompt_tokens = sum(_estimate_tokens(m["content"]) for m in messages)
        start = time.perf_counter()
        p_hash = _prompt_hash(messages[-1]["content"])

        try:
            def _call():
                return self._client.chat.completions.create(
                    model=self._llm_model,
                    messages=messages,
                    temperature=0.1,
                    stream=True,
                    timeout=self._llm_timeout,
                )

            stream = _retry_with_backoff(_call, retries=self._max_retries)
        except (APITimeoutError, TimeoutError) as exc:
            logger.error("llm_stream_timeout", model=self._llm_model)
            raise LLMTimeoutError(f"LLM timed out after {self._llm_timeout}s") from exc
        except (APIConnectionError, ConnectionError) as exc:
            logger.error("llm_stream_failed", model=self._llm_model, error=str(exc))
            raise LLMUnavailableError(f"LLM unreachable: {exc}") from exc

        token_count = 0
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token_count += 1
                yield chunk.choices[0].delta.content

        latency = (time.perf_counter() - start) * 1000
        total_tokens = prompt_tokens + token_count
        logger.info(
            "llm_stream_complete",
            model=self._llm_model,
            prompt_hash=p_hash,
            prompt_tokens=prompt_tokens,
            streamed_tokens=token_count,
            total_tokens=total_tokens,
            history_turns=len(history) if history else 0,
            latency_ms=round(latency, 1),
            cost_estimate=round(total_tokens / 1000 * COST_PER_1K_TOKENS, 6),
        )
