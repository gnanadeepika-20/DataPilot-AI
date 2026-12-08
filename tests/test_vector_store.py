
import pytest

from ai_engine.vector_store import store_chunks, search_chunks


def test_store_and_search_chunks(tmp_path):
    chunks = [
        {
            "chunk_id": 1,
            "text": "Refunds are allowed within 30 days.",
            "source": "policy.txt",
            "page_number": 1,
        },
        {
            "chunk_id": 2,
            "text": "Customers can exchange damaged products.",
            "source": "policy.txt",
            "page_number": 2,
        },
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.8, 0.7, 0.6],
    ]

    count = store_chunks(
        chunks,
        embeddings,
        db_path=tmp_path,
    )

    assert count == 2

    results = search_chunks(
        query_embedding=[0.1, 0.2, 0.3],
        db_path=tmp_path,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["source"] == "policy.txt"
    assert results[0]["page_number"] == 1


def test_reject_mismatched_lengths(tmp_path):
    with pytest.raises(ValueError):
        store_chunks(
            [{"text": "Hello", "source": "test.txt"}],
            [],
            db_path=tmp_path,
        )


def test_empty_chunks_return_zero(tmp_path):
    assert store_chunks([], [], db_path=tmp_path) == 0


def test_reject_empty_query_embedding(tmp_path):
    with pytest.raises(ValueError):
        search_chunks([], db_path=tmp_path)


def test_reject_invalid_top_k(tmp_path):
    with pytest.raises(ValueError):
        search_chunks([0.1, 0.2], db_path=tmp_path, top_k=0)
