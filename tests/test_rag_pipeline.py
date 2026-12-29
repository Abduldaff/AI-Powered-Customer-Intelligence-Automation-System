from types import SimpleNamespace

from app.rag import pipeline


class StubCollection:
    def count(self):
        return 1

    def query(self, **kwargs):
        assert kwargs["n_results"] > 0
        return {
            "documents": [["Standard delivery takes 3 to 5 business days after dispatch."]],
            "metadatas": [[{"source": "delivery_policy.pdf", "chunk": 0}]],
            "distances": [[0.1]],
        }


class StubEmbedder:
    def encode(self, questions, *, normalize_embeddings):
        assert questions
        assert normalize_embeddings is True
        return SimpleNamespace(tolist=lambda: [[0.1, 0.2]])


def _use_ollama_settings(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "get_settings",
        lambda: SimpleNamespace(llm_provider="ollama", openai_api_key=""),
    )
    monkeypatch.setattr(pipeline, "get_collection", lambda: StubCollection())
    monkeypatch.setattr(pipeline, "embedder", lambda: StubEmbedder())


def test_rag_returns_static_and_dynamic_answers(monkeypatch):
    _use_ollama_settings(monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "generate_ollama_text",
        lambda system, user: (
            "Dynamic delivery answer with a policy citation." if system and user else ""
        ),
    )

    result = pipeline.query_rag("What is the standard delivery time?")

    assert "delivery_policy.pdf" in result["static_answer"]
    assert result["dynamic_answer"] == "Dynamic delivery answer with a policy citation."
    assert result["answer"] == result["dynamic_answer"]
    assert result["provider"] == "ollama"


def test_rag_keeps_static_answer_when_ollama_fails(monkeypatch):
    _use_ollama_settings(monkeypatch)

    def unavailable(system, user):
        assert system and user
        raise RuntimeError("local model is unavailable")

    monkeypatch.setattr(pipeline, "generate_ollama_text", unavailable)

    result = pipeline.query_rag("What is the standard delivery time?")

    assert result["answer"] == result["static_answer"]
    assert result["dynamic_answer"] is None
    assert "local model is unavailable" in result["dynamic_error"]
