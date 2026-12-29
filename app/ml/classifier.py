from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib

from app.config import get_settings
from app.ml.label_maps import TARGET_CATEGORIES
from app.nlp.preprocess import normalize_text
from app.utils.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def load_classifier() -> dict[str, Any]:
    path = get_settings().classifier_path
    if not path.exists():
        raise FileNotFoundError(
            f"Classifier not found at {path}. Run scripts/train_classifier.py first."
        )
    return joblib.load(path)


def classify_message(text: str) -> dict[str, Any]:
    bundle = load_classifier()
    model = bundle["model"]
    classes = list(bundle["classes"])
    cleaned = normalize_text(text)
    proba = model.predict_proba([cleaned])[0]
    best_idx = int(proba.argmax())
    label = str(classes[best_idx])
    if label not in TARGET_CATEGORIES:
        logger.warning("Unexpected class %s; defaulting to General Enquiry", label)
        label = "General Enquiry"
    return {
        "category": label,
        "confidence": float(proba[best_idx]),
        "probabilities": {str(cls): float(p) for cls, p in zip(classes, proba)},
        "model_name": bundle.get("model_name", "unknown"),
    }
