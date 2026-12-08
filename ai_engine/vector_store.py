
"""Store and search document embeddings using ChromaDB."""

from pathlib import Path
from typing import Any

import chromadb


DEFAULT_COLLECTION = "datapilot_documents"


def get_collection(
    db_path: str | Path = "chroma_db",
    collection_name: str = DEFAULT_COLLECTION,
):
    """Create or retrieve a persistent ChromaDB collection."""

    if not collection_name.strip():
        raise ValueError("Collection name cannot be empty.")

    client = chromadb.PersistentClient(path=str(db_path))

    return client.get_or_create_collection(
        name=collection_name,
        metadata={"description": "DataPilot AI document embeddings"},
    )


def store_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    db_path: str | Path = "chroma_db",
    collection_name: str = DEFAULT_COLLECTION,
) -> int:
    """Store document chunks, embeddings, and source metadata."""

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must have equal lengths.")

    if not chunks:
        return 0

    for chunk, embedding in zip(chunks, embeddings):
        if not chunk.get("text"):
            raise ValueError("Every chunk must contain text.")

        if not chunk.get("source"):
            raise ValueError("Every chunk must contain a source.")

        if not embedding:
            raise ValueError("Embedding vectors cannot be empty.")

        if not all(isinstance(value, (int, float)) for value in embedding):
            raise ValueError("Embedding vectors must contain numbers.")

    dimensions = {len(vector) for vector in embeddings}

    if len(dimensions) != 1:
        raise ValueError("All embedding vectors must have equal dimensions.")

    collection = get_collection(db_path, collection_name)

    ids = [
        f"{chunk['source']}_{chunk.get('page_number', 1)}_"
        f"{chunk.get('chunk_id', index)}"
        for index, chunk in enumerate(chunks)
    ]

    metadatas = [
        {
            "source": str(chunk["source"]),
            "page_number": int(chunk.get("page_number", 1)),
            "chunk_id": int(chunk.get("chunk_id", index)),
        }
        for index, chunk in enumerate(chunks)
    ]

    collection.upsert(
        ids=ids,
        documents=[chunk["text"] for chunk in chunks],
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunks)


def search_chunks(
    query_embedding: list[float],
    db_path: str | Path = "chroma_db",
    collection_name: str = DEFAULT_COLLECTION,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve the most relevant document chunks."""

    if not query_embedding:
        raise ValueError("Query embedding cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not all(
        isinstance(value, (int, float))
        for value in query_embedding
    ):
        raise ValueError("Query embedding must contain numbers.")

    collection = get_collection(db_path, collection_name)

    if collection.count() == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []

    for index, document in enumerate(results["documents"][0]):
        retrieved.append({
            "text": document,
            "source": results["metadatas"][0][index]["source"],
            "page_number": results["metadatas"][0][index]["page_number"],
            "distance": results["distances"][0][index],
        })

    return retrieved
