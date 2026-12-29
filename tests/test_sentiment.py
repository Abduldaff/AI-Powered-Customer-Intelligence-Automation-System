from types import SimpleNamespace

import numpy as np

from app.nlp import sentiment


def test_sklearn_backend_does_not_load_transformer(monkeypatch):
    class Model:
        def predict_proba(self, texts):
            assert texts
            return np.array([[0.8, 0.1, 0.1]])

    monkeypatch.setattr(
        sentiment,
        "get_settings",
        lambda: SimpleNamespace(
            sentiment_backend="sklearn",
            sentiment_model="unused-transformer",
        ),
    )
    monkeypatch.setattr(
        sentiment,
        "_transformer_pipeline",
        lambda: (_ for _ in ()).throw(AssertionError("transformer must stay unloaded")),
    )
    monkeypatch.setattr(
        sentiment,
        "_sklearn_sentiment",
        lambda: {"model": Model(), "classes": ["negative", "neutral", "positive"]},
    )

    result = sentiment.analyze_sentiment("This is not acceptable.")

    assert result["label"] == "negative"
    assert result["source"] == "sklearn"
    assert result["model"] == "sklearn_tfidf"
