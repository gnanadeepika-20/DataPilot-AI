
import pytest

from data_pipeline.text_chunker import chunk_text


def test_chunk_text_returns_multiple_chunks():
    text = "This is a sample sentence. " * 50

    chunks = chunk_text(text, chunk_size=100, overlap=20)

    assert len(chunks) > 1


def test_chunk_text_has_required_fields():
    chunks = chunk_text("This is a test document.")

    assert chunks[0]["chunk_id"] == 1
    assert "text" in chunks[0]
    assert "start_index" in chunks[0]
    assert "end_index" in chunks[0]


def test_empty_text_returns_empty_list():
    assert chunk_text("   ") == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=0)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=100, overlap=100)


def test_non_string_input():
    with pytest.raises(TypeError):
        chunk_text(None)
