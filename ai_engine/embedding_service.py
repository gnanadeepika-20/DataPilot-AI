
"""Local embedding service for DataPilot AI."""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None


def get_model():
    """Load the embedding model once and reuse it."""
    global _model

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    return _model



def generate_embeddings(
    texts: list[str],
    task_type: str | None = None,
) -> list[list[float]]:
    """Generate local vector embeddings for text."""

    if not isinstance(texts, list):
        raise TypeError("Texts must be a list.")

    if not texts:
        return []

    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every text must be a non-empty string.")

    valid_task_types = {
        None,
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_QUERY",
        "SEMANTIC_SIMILARITY",
    }

    if task_type not in valid_task_types:
        raise ValueError("Invalid task type.")

    model = get_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embeddings.tolist()
