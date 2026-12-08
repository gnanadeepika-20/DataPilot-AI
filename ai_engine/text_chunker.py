
"""Split extracted documents into overlapping searchable chunks."""

from ai_engine.document_loader import DocumentData


def chunk_document(
    document: DocumentData,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict[str, object]]:
    """
    Split document pages into overlapping chunks.

    Each chunk retains its source filename and page number.
    """

    if not isinstance(document, DocumentData):
        raise TypeError("Expected a DocumentData object.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []
    chunk_id = 1

    for page in document.pages:
        text = str(page["text"]).strip()
        page_number = page["page_number"]

        if not text:
            continue

        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Prefer ending at a word boundary.
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start:
                    end = boundary

            content = text[start:end].strip()

            if content:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": content,
                    "source": document.file_name,
                    "page_number": page_number,
                })
                chunk_id += 1

            if end >= len(text):
                break

            start = end - overlap

    return chunks
