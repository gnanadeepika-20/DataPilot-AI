
"""Split extracted document text into overlapping chunks."""

from typing import Any


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict[str, Any]]:
    """
    Split text into smaller overlapping chunks.

    Args:
        text: Extracted document text.
        chunk_size: Maximum characters in each chunk.
        overlap: Number of characters shared between chunks.

    Returns:
        List of chunks with IDs and metadata.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0:
        raise ValueError("Overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0
    chunk_id = 1

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Avoid cutting a word when possible.
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        content = text[start:end].strip()

        if content:
            chunks.append({
                "chunk_id": chunk_id,
                "text": content,
                "start_index": start,
                "end_index": end,
            })
            chunk_id += 1

        if end >= len(text):
            break

        start = end - overlap

    return chunks
