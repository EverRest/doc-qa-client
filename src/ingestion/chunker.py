"""Text cleaning and recursive chunking for the RAG pipeline."""

import re


def clean_text(text: str) -> str:
    """Remove common document artifacts: page numbers, headers/footers, excessive whitespace."""
    text = re.sub(r"Page \d+ of \d+", "", text)
    text = re.sub(r"(?i)^(header|footer|confidential|draft).*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into chunks using recursive separator strategy.

    Tries splitting on paragraph breaks first, then sentences, then words.
    Applies overlap so context is not lost at chunk boundaries.
    """
    return _chunk_recursive(text, size, overlap, separators=["\n\n", "\n", ". ", " "])


def _chunk_recursive(text: str, size: int, overlap: int, separators: list[str]) -> list[str]:
    if len(text) <= size:
        return [text] if text.strip() else []

    sep = separators[0]
    parts = text.split(sep)
    chunks: list[str] = []
    current = ""

    for part in parts:
        candidate = (current + sep + part) if current else part
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) <= size:
                current = part
            else:
                current = ""
                if len(separators) > 1:
                    chunks.extend(_chunk_recursive(part, size, overlap, separators[1:]))
                else:
                    for i in range(0, len(part), size):
                        chunks.append(part[i : i + size])

    if current.strip():
        chunks.append(current)

    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prefix = chunks[i - 1][-overlap:]
            overlapped.append(prefix + chunks[i])
        chunks = overlapped

    return chunks
