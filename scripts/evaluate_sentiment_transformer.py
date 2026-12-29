"""Evaluate the production transformer on the airline sentiment TEST split only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.nlp.sentiment import analyze_sentiment


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "sentiment_data.csv")
    test = df[df["split"] == "test"].copy()
    # Full test is ~3k tweets; keep it, but skip empty text.
    y_true = []
    y_pred = []
    for text, label in zip(test["text"].astype(str), test["sentiment"].astype(str)):
        result = analyze_sentiment(text)
        y_true.append(label)
        y_pred.append(result["label"])
    labels = ["negative", "neutral", "positive"]
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    payload = {
        "model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "dataset": "twitter_us_airline_sentiment_test_split",
        "accuracy": report["accuracy"],
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "classification_report": report,
        "test_rows": int(len(y_true)),
    }
    out = ROOT / "evaluation" / "sentiment_transformer_metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("accuracy", "macro_f1", "test_rows")}, indent=2))


if __name__ == "__main__":
    main()
