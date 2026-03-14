"""Document ingestion pipeline: extract → clean → chunk.

Single entry point for all file formats.
"""

from dataclasses import dataclass

from ingestion.chunker import chunk_text, clean_text
from ingestion.document_parser import extract_document


@dataclass
class TextChunk:
    """A chunk of text with metadata about its origin."""

    text: str
    page: int | None = None
    chunk_idx: int = 0


def process_document(
    content: bytes,
    filename: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[TextChunk]:
    """Full pipeline: extract text → clean → chunk, preserving page/section metadata."""
    pages = extract_document(content, filename)
    all_chunks: list[TextChunk] = []
    idx = 0

    for page_num, raw_text in pages:
        cleaned = clean_text(raw_text)
        if not cleaned:
            continue
        text_chunks = chunk_text(cleaned, size=chunk_size, overlap=chunk_overlap)
        for text in text_chunks:
            all_chunks.append(TextChunk(text=text, page=page_num, chunk_idx=idx))
            idx += 1

    return all_chunks
