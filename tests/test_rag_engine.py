
import pytest

from ai_engine import rag_engine


def test_reject_empty_question():
    with pytest.raises(ValueError):
        rag_engine.answer_question("")


def test_reject_non_string_question():
    with pytest.raises(TypeError):
        rag_engine.answer_question(None)


def test_reject_invalid_top_k():
    with pytest.raises(ValueError):
        rag_engine.answer_question(
            "What is the refund policy?",
            top_k=0,
        )


def test_returns_message_when_no_chunks_found(monkeypatch):
    monkeypatch.setattr(
        rag_engine,
        "generate_embeddings",
        lambda *args, **kwargs: [[0.1] * 384],
    )

    monkeypatch.setattr(
        rag_engine,
        "search_chunks",
        lambda **kwargs: [],
    )

    result = rag_engine.answer_question(
        "What is the refund policy?"
    )

    assert "could not find" in result["answer"].lower()
    assert result["sources"] == []


def test_generates_answer_with_source_references(monkeypatch):
    monkeypatch.setattr(
        rag_engine,
        "generate_embeddings",
        lambda *args, **kwargs: [[0.1] * 384],
    )

    monkeypatch.setattr(
        rag_engine,
        "search_chunks",
        lambda **kwargs: [
            {
                "text": "Refunds are allowed within 30 days.",
                "source": "policy.pdf",
                "page_number": 2,
                "distance": 0.1,
            }
        ],
    )

    class FakeMessage:
        content = "Customers can request a refund within 30 days."

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = FakeChat()

    monkeypatch.setattr(
        rag_engine,
        "Groq",
        FakeClient,
    )

    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    result = rag_engine.answer_question(
        "When can I request a refund?"
    )

    assert "30 days" in result["answer"]

    assert result["sources"] == [
        {
            "source": "policy.pdf",
            "page_number": 2,
        }
    ]


def test_rejects_missing_groq_api_key(monkeypatch):
    monkeypatch.setattr(
        rag_engine,
        "generate_embeddings",
        lambda *args, **kwargs: [[0.1] * 384],
    )

    monkeypatch.setattr(
        rag_engine,
        "search_chunks",
        lambda **kwargs: [
            {
                "text": "Refunds are allowed within 30 days.",
                "source": "policy.pdf",
                "page_number": 1,
                "distance": 0.1,
            }
        ],
    )

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(EnvironmentError, match="GROQ_API_KEY"):
        rag_engine.answer_question(
            "When can I request a refund?"
        )
