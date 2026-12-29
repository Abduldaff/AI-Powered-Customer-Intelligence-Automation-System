"""Inspect, clean, map, and split datasets. Never uses test rows for training files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ml.label_maps import map_banking77_label, map_bitext_label
from app.nlp.preprocess import normalize_text

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"


def _inspect(df: pd.DataFrame, name: str) -> dict:
    return {
        "name": name,
        "rows": int(len(df)),
        "columns": list(map(str, df.columns)),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing": {str(k): int(v) for k, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
    }


def process_bitext() -> tuple[pd.DataFrame, dict]:
    path = RAW / "customer_support.csv"
    df = pd.read_csv(path)
    report = _inspect(df, "bitext_raw")
    keep = [c for c in ["instruction", "category", "intent", "response", "flags"] if c in df.columns]
    df = df[keep].copy()
    df = df.dropna(subset=["instruction"])
    df["instruction"] = df["instruction"].astype(str)
    df = df[df["instruction"].str.strip().ne("")]
    df = df.drop_duplicates(subset=["instruction", "intent"])
    df["text"] = df["instruction"].map(lambda x: normalize_text(x, keep_placeholders=False))
    df = df[df["text"].str.len() >= 3]
    df["original_label"] = df["intent"].astype(str)
    df["original_category"] = df["category"].astype(str)
    df["mapped_category"] = [
        map_bitext_label(cat, intent) for cat, intent in zip(df["original_category"], df["original_label"])
    ]
    df["source_dataset"] = "bitext_customer_support"
    df["data_origin"] = "public_synthetic_customer_service"
    report["after_clean"] = int(len(df))
    report["mapped_category_counts"] = df["mapped_category"].value_counts().to_dict()
    return df, report


def process_airline() -> tuple[pd.DataFrame, dict]:
    path = RAW / "airline_sentiment.csv"
    df = pd.read_csv(path)
    report = _inspect(df, "airline_raw")
    text_col = "text" if "text" in df.columns else df.columns[-1]
    label_col = "airline_sentiment" if "airline_sentiment" in df.columns else "label"
    keep = [text_col, label_col]
    if "airline" in df.columns:
        keep.append("airline")
    if "airline_sentiment_confidence" in df.columns:
        keep.append("airline_sentiment_confidence")
    df = df[keep].copy()
    df = df.dropna(subset=[text_col, label_col])
    df = df.drop_duplicates(subset=[text_col])
    df["text_raw"] = df[text_col].astype(str)
    df["text"] = df["text_raw"].map(lambda x: normalize_text(x, strip_handles=True))
    df = df[df["text"].str.len() >= 3]
    df["sentiment"] = df[label_col].astype(str).str.lower()
    df = df[df["sentiment"].isin(["positive", "negative", "neutral"])]
    df["source_dataset"] = "twitter_us_airline_sentiment"
    df["data_origin"] = "public_social_media_tweets_not_support_tickets"
    report["after_clean"] = int(len(df))
    report["sentiment_counts"] = df["sentiment"].value_counts().to_dict()
    return df, report


def process_banking77() -> tuple[pd.DataFrame, dict]:
    train = pd.read_csv(RAW / "banking77" / "train.csv")
    test = pd.read_csv(RAW / "banking77" / "test.csv")
    report = {
        "name": "banking77_raw",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "columns": list(map(str, train.columns)),
    }
    frames = []
    for split_name, part in (("train", train), ("test", test)):
        part = part.dropna(subset=["text"]).copy()
        part["text_raw"] = part["text"].astype(str)
        part["text"] = part["text_raw"].map(lambda x: normalize_text(x))
        part = part[part["text"].str.len() >= 3]
        if "label" in part.columns and part["label"].dtype != object:
            # datasets export may store class names in a separate column
            intent_col = "label"
            if set(part["label"].astype(str).str.isnumeric()) == {True} or pd.api.types.is_numeric_dtype(
                part["label"]
            ):
                # Hugging Face to_pandas often already stores class names as strings.
                pass
        part["original_label"] = part["label"].astype(str)
        part["mapped_category"] = part["original_label"].map(map_banking77_label)
        part["source_dataset"] = "banking77"
        part["data_origin"] = "public_banking_intent_queries"
        part["official_split"] = split_name
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    report["after_clean"] = int(len(df))
    report["mapped_category_counts"] = df["mapped_category"].value_counts().to_dict()
    return df, report


def stratified_split(df: pd.DataFrame, label_col: str, seed: int = 42):
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=seed,
        stratify=df[label_col],
    )
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    test_df["split"] = "test"
    return train_df, test_df


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    reports = []

    bitext, bitext_report = process_bitext()
    airline, airline_report = process_airline()
    banking, banking_report = process_banking77()
    reports.extend([bitext_report, airline_report, banking_report])

    # Classification: combine mapped labels but keep source and original labels.
    # BANKING77 official test rows stay in split=test and are excluded from training.
    bitext_train, bitext_test = stratified_split(bitext, "mapped_category")
    banking_train = banking[banking["official_split"] == "train"].copy()
    banking_test = banking[banking["official_split"] == "test"].copy()
    banking_train["split"] = "train"
    banking_test["split"] = "test"

    classification = pd.concat(
        [
            bitext_train.assign(used_for_training=True),
            bitext_test.assign(used_for_training=False),
            banking_train.assign(used_for_training=True),
            banking_test.assign(used_for_training=False),
        ],
        ignore_index=True,
    )
    classification_out = classification[
        [
            "text",
            "mapped_category",
            "original_label",
            "source_dataset",
            "data_origin",
            "split",
            "used_for_training",
        ]
    ]
    classification_out.to_csv(PROCESSED / "classification_data.csv", index=False)

    customer_messages = pd.concat(
        [
            bitext.assign(domain="customer_support_synthetic"),
            banking.assign(domain="banking_intents"),
        ],
        ignore_index=True,
    )[["text", "mapped_category", "original_label", "source_dataset", "data_origin"]]
    customer_messages.to_csv(PROCESSED / "customer_messages.csv", index=False)

    sent_train, sent_test = stratified_split(airline, "sentiment")
    sentiment = pd.concat([sent_train, sent_test], ignore_index=True)
    sentiment[
        ["text", "sentiment", "source_dataset", "data_origin", "split"]
    ].to_csv(PROCESSED / "sentiment_data.csv", index=False)

    summary = {
        "classification_rows": int(len(classification_out)),
        "classification_train": int(classification_out["used_for_training"].sum()),
        "classification_test": int((~classification_out["used_for_training"]).sum()),
        "customer_messages_rows": int(len(customer_messages)),
        "sentiment_rows": int(len(sentiment)),
        "sentiment_train": int((sentiment["split"] == "train").sum()),
        "sentiment_test": int((sentiment["split"] == "test").sum()),
        "bitext_after_clean": int(len(bitext)),
        "banking77_after_clean": int(len(banking)),
        "airline_after_clean": int(len(airline)),
        "notes": [
            "Airline tweets are not treated as support tickets.",
            "Priority labels were not fabricated; a rule engine is used at inference.",
            "Original labels are preserved in original_label.",
            "BANKING77 official test split is never used for training.",
        ],
        "inspections": reports,
    }
    (DOCS / "preprocessing_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "inspections"}, indent=2))


if __name__ == "__main__":
    main()
