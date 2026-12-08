
"""Index PDF and TXT documents for semantic search."""

from pathlib import Path
from typing import Any

from ai_engine.document_loader import load_document
from ai_engine.text_chunker import chunk_document
from ai_engine.embedding_service import generate_embeddings
from ai_engine.vector_store import store_chunks


def index_document(
    file_path: str | Path,
    db_path: str | Path = "chroma_db",
    chunk_size: int = 500,
    overlap: int = 100,
) -> dict[str, Any]:
    """Load, split, embed, and store a document."""

    # 1. Extract text from the PDF or TXT file.
    document = load_document(file_path)

    # 2. Split extracted text into searchable chunks.
    chunks = chunk_document(
        document,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    if not chunks:
        raise ValueError("The document contains no indexable text.")

    # 3. Generate embeddings for every chunk.
    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(
        texts,
        task_type="RETRIEVAL_DOCUMENT",
    )

    if len(embeddings) != len(chunks):
        raise RuntimeError(
            "Embedding count does not match chunk count."
        )

    # 4. Save chunks and embeddings in ChromaDB.
    stored_count = store_chunks(
        chunks=chunks,
        embeddings=embeddings,
        db_path=db_path,
    )

    return {
        "status": "success",
        "file_name": document.file_name,
        "page_count": document.page_count,
        "chunks_created": len(chunks),
        "chunks_stored": stored_count,
    }
