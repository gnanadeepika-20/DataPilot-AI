
import pytest

from ai_engine.document_loader import (
    DocumentLoadError,
    load_document,
)
from ai_engine.text_chunker import chunk_document


def test_load_txt_document(tmp_path):
    file_path = tmp_path / "policy.txt"
    file_path.write_text(
        "Refunds are allowed within 30 days.",
        encoding="utf-8",
    )

    document = load_document(file_path)

    assert document.file_name == "policy.txt"
    assert document.page_count == 1
    assert "30 days" in document.full_text


def test_reject_unsupported_file(tmp_path):
    file_path = tmp_path / "notes.docx"
    file_path.write_text("Sample", encoding="utf-8")

    with pytest.raises(DocumentLoadError):
        load_document(file_path)


def test_reject_missing_file(tmp_path):
    with pytest.raises(DocumentLoadError):
        load_document(tmp_path / "missing.txt")


def test_chunk_document_with_overlap(tmp_path):
    file_path = tmp_path / "policy.txt"
    file_path.write_text(
        "A" * 1000,
        encoding="utf-8",
    )

    document = load_document(file_path)

    chunks = chunk_document(
        document,
        chunk_size=400,
        overlap=100,
    )

    assert len(chunks) == 3
    assert len(chunks[0]["text"]) == 400
    assert len(chunks[1]["text"]) == 400
    assert chunks[0]["source"] == "policy.txt"
    assert chunks[0]["page_number"] == 1


def test_reject_invalid_chunk_settings(tmp_path):
    file_path = tmp_path / "policy.txt"
    file_path.write_text("Sample document", encoding="utf-8")

    document = load_document(file_path)

    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=100, overlap=100)
