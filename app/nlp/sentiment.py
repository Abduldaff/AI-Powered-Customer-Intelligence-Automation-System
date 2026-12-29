from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib

from app.config import get_settings
from app.nlp.preprocess import normalize_text
from app.utils.logging import get_logger

logger = get_logger(__name__)

LABEL_NORMALIZE = {
    "positive": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "label_0": "negative",
    "label_1": "neutral",
    "label_2": "positive",
    "neg": "negative",
    "neu": "neutral",
    "pos": "positive",
}


@lru_cache(maxsize=1)
def _transformer_pipeline():
    settings = get_settings()
    logger.info("Loading transformer sentiment model: %s", settings.sentiment_model)
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model=settings.sentiment_model,
        truncation=True,
        top_k=None,
    )


@lru_cache(maxsize=1)
def _sklearn_sentiment():
    settings = get_settings()
    path = settings.sentiment_sklearn_path
    if not path.exists():
        return None
    return joblib.load(path)


def _normalize_label(label: str) -> str:
    return LABEL_NORMALIZE.get(label.lower(), label.lower())


def analyze_sentiment(text: str) -> dict[str, Any]:
    cleaned = normalize_text(text, strip_handles=True)
    scores = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
    backend = get_settings().sentiment_backend.lower()
    if backend not in {"sklearn", "transformer"}:
        raise ValueError(f"Unsupported SENTIMENT_BACKEND: {backend}")

    if backend == "transformer":
        try:
            outputs = _transformer_pipeline()(cleaned[:512])
            rows = outputs[0] if outputs and isinstance(outputs[0], list) else outputs
            best_label = "neutral"
            best_score = 0.0
            for item in rows:
                label = _normalize_label(item["label"])
                score = float(item["score"])
                if label in scores:
                    scores[label] = score
                if score > best_score:
                    best_label, best_score = label, score
            if best_label not in scores:
                best_label = "neutral"
            return {
                "label": best_label,
                "score": float(best_score),
                "scores": scores,
                "model": get_settings().sentiment_model,
                "source": "transformer",
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Transformer sentiment failed (%s); using sklearn fallback if available.",
                exc,
            )

    source = "sklearn" if backend == "sklearn" else "sklearn_fallback"
    bundle = _sklearn_sentiment()
    if bundle is None:
        return {
            "label": "neutral",
            "score": 0.33,
            "scores": scores,
            "model": "unavailable",
            "source": "default_neutral",
        }
    model = bundle["model"]
    proba = model.predict_proba([cleaned])[0]
    classes = list(bundle["classes"])
    for cls, p in zip(classes, proba):
        scores[_normalize_label(str(cls))] = float(p)
    best_idx = int(proba.argmax())
    best_label = _normalize_label(str(classes[best_idx]))
    best_score = float(proba[best_idx])

    return {
        "label": best_label,
        "score": float(best_score),
        "scores": scores,
        "model": "sklearn_tfidf",
        "source": source,
    }
