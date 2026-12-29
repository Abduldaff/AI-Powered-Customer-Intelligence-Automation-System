"""Sklearn TF-IDF sentiment baseline on airline tweets (train split only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "sentiment_data.csv")
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)),
        ]
    )
    model.fit(train["text"].astype(str), train["sentiment"].astype(str))
    pred = model.predict(test["text"].astype(str))
    y_true = test["sentiment"].astype(str)
    labels = ["negative", "neutral", "positive"]
    report = classification_report(y_true, pred, labels=labels, output_dict=True, zero_division=0)
    metrics = {
        "model": "tfidf_logistic_regression",
        "accuracy": report["accuracy"],
        "macro_f1": float(f1_score(y_true, pred, average="macro", labels=labels, zero_division=0)),
        "classification_report": report,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "note": "Baseline only. Production sentiment uses a pretrained transformer.",
    }
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "classes": list(model.classes_)}, ROOT / "models" / "sentiment_sklearn.joblib")
    (ROOT / "evaluation").mkdir(exist_ok=True)
    (ROOT / "evaluation" / "sentiment_sklearn_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro_f1", "train_rows", "test_rows")}, indent=2))


if __name__ == "__main__":
    main()
