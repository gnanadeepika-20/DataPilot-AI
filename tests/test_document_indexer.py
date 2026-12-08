
from ai_engine import document_indexer


def test_index_document_successfully(monkeypatch, tmp_path):
    class FakeDocument:
        file_name = "policy.txt"
        page_count = 1

    monkeypatch.setattr(
        document_indexer,
        "load_document",
        lambda path: FakeDocument(),
    )

    monkeypatch.setattr(
        document_indexer,
        "chunk_document",
        lambda document, **kwargs: [
            {
                "chunk_id": 1,
                "text": "Refunds are allowed within 30 days.",
                "source": "policy.txt",
                "page_number": 1,
            }
        ],
    )

    monkeypatch.setattr(
        document_indexer,
        "generate_embeddings",
        lambda texts, **kwargs: [[0.1, 0.2, 0.3]],
    )

    monkeypatch.setattr(
        document_indexer,
        "store_chunks",
        lambda **kwargs: 1,
    )

    result = document_indexer.index_document(
        "policy.txt",
        db_path=tmp_path,
    )

    assert result["status"] == "success"
    assert result["chunks_created"] == 1
    assert result["chunks_stored"] == 1


def test_reject_document_without_chunks(monkeypatch):
    class FakeDocument:
        file_name = "empty.txt"
        page_count = 1

    monkeypatch.setattr(
        document_indexer,
        "load_document",
        lambda path: FakeDocument(),
    )

    monkeypatch.setattr(
        document_indexer,
        "chunk_document",
        lambda *args, **kwargs: [],
    )

    import pytest

    with pytest.raises(ValueError):
        document_indexer.index_document("empty.txt")


def test_reject_embedding_count_mismatch(monkeypatch):
    class FakeDocument:
        file_name = "policy.txt"
        page_count = 1

    monkeypatch.setattr(
        document_indexer,
        "load_document",
        lambda path: FakeDocument(),
    )

    monkeypatch.setattr(
        document_indexer,
        "chunk_document",
        lambda *args, **kwargs: [
            {
                "chunk_id": 1,
                "text": "Refund policy",
                "source": "policy.txt",
                "page_number": 1,
            }
        ],
    )

    monkeypatch.setattr(
        document_indexer,
        "generate_embeddings",
        lambda *args, **kwargs: [],
    )

    import pytest

    with pytest.raises(RuntimeError):
        document_indexer.index_document("policy.txt")
