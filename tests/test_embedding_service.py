
import pytest

from ai_engine.embedding_service import generate_embeddings


def test_empty_text_list():
    assert generate_embeddings([]) == []


def test_reject_non_list_input():
    with pytest.raises(TypeError):
        generate_embeddings("Hello")


def test_reject_empty_text():
    with pytest.raises(ValueError):
        generate_embeddings(["Hello", " "])


def test_reject_invalid_task_type():
    with pytest.raises(ValueError):
        generate_embeddings(
            ["Hello"],
            task_type="INVALID_TASK",
        )
