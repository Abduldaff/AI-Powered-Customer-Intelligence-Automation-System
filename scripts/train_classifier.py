"""Train TF-IDF + LR / NB / LinearSVM, compare, persist the winner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ml.label_maps import TARGET_CATEGORIES


def build_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000)),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1),
                ),
            ]
        ),
        "naive_bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000)),
                ("clf", MultinomialNB()),
            ]
        ),
        "linear_svm": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000)),
                (
                    "clf",
                    CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3),
                ),
            ]
        ),
    }


def main() -> None:
    data_path = ROOT / "data" / "processed" / "classification_data.csv"
    df = pd.read_csv(data_path)
    train = df[df["used_for_training"] == True]  # noqa: E712
    test = df[df["used_for_training"] == False]  # noqa: E712
    x_train, y_train = train["text"].astype(str), train["mapped_category"].astype(str)
    x_test, y_test = test["text"].astype(str), test["mapped_category"].astype(str)

    results = []
    best_name, best_f1, best_model = None, -1.0, None
    for name, model in build_models().items():
        print(f"Training {name}...")
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        report = classification_report(
            y_test, pred, labels=TARGET_CATEGORIES, output_dict=True, zero_division=0
        )
        macro_f1 = float(f1_score(y_test, pred, average="macro", labels=TARGET_CATEGORIES, zero_division=0))
        cm = confusion_matrix(y_test, pred, labels=TARGET_CATEGORIES).tolist()
        results.append(
            {
                "model": name,
                "accuracy": report["accuracy"],
                "macro_f1": macro_f1,
                "weighted_f1": report["weighted avg"]["f1-score"],
                "classification_report": report,
                "confusion_matrix": cm,
                "labels": TARGET_CATEGORIES,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
            }
        )
        print(f"{name}: accuracy={report['accuracy']:.4f} macro_f1={macro_f1:.4f}")
        if macro_f1 > best_f1:
            best_name, best_f1, best_model = name, macro_f1, model

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "classes": list(best_model.classes_),
            "target_categories": TARGET_CATEGORIES,
        },
        models_dir / "classifier.joblib",
    )
    eval_dir = ROOT / "evaluation"
    eval_dir.mkdir(exist_ok=True)
    payload = {"best_model": best_name, "best_macro_f1": best_f1, "results": results}
    (eval_dir / "classification_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved best model: {best_name} macro_f1={best_f1:.4f}")


if __name__ == "__main__":
    main()
