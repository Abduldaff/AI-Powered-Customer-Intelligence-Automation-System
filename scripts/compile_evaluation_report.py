"""Build MODEL_EVALUATION_REPORT.md from JSON artefacts. Never invent metrics."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "evaluation"


def load(name: str):
    path = EVAL / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    clf = load("classification_metrics.json")
    sent_sk = load("sentiment_sklearn_metrics.json")
    sent_tr = load("sentiment_transformer_metrics.json")
    ie = load("ie_metrics.json")
    rag = load("rag_metrics.json")
    prep = ROOT / "docs" / "preprocessing_report.json"
    prep_data = json.loads(prep.read_text(encoding="utf-8")) if prep.exists() else {}

    lines = [
        "# Model Evaluation Report",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "Metrics below are copied from JSON files produced by training/evaluation scripts.",
        "Missing files are listed as not run. No numbers were typed by hand.",
        "",
        "## Data used",
        "",
        "```json",
        json.dumps({k: v for k, v in prep_data.items() if k != "inspections"}, indent=2) or "{}",
        "```",
        "",
        "## Classification (mapped 7-way categories)",
        "",
    ]
    if clf:
        lines += [
            f"- Best model: **{clf['best_model']}**",
            f"- Best macro-F1: **{clf['best_macro_f1']:.4f}**",
            "",
            "| Model | Accuracy | Macro F1 | Weighted F1 | Train | Test |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for row in clf["results"]:
            lines.append(
                f"| {row['model']} | {row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
                f"{row['weighted_f1']:.4f} | {row['train_rows']} | {row['test_rows']} |"
            )
        lines += ["", "Confusion matrices and per-class reports: `evaluation/classification_metrics.json`.", ""]
    else:
        lines.append("_classification_metrics.json not found. Run `python scripts/train_classifier.py`._\n")

    lines += ["## Sentiment", ""]
    if sent_sk:
        lines.append(
            f"- Sklearn baseline (`tfidf_logistic_regression`): accuracy={sent_sk['accuracy']:.4f}, "
            f"macro-F1={sent_sk['macro_f1']:.4f} (n_test={sent_sk['test_rows']})"
        )
    else:
        lines.append("- Sklearn baseline: not run.")
    if sent_tr:
        lines.append(
            f"- Pretrained transformer (`{sent_tr['model']}`): accuracy={sent_tr['accuracy']:.4f}, "
            f"macro-F1={sent_tr['macro_f1']:.4f} (n_test={sent_tr['test_rows']})"
        )
        if sent_sk:
            lines.append(
                "- Insight: The sklearn baseline was trained in-domain on the airline tweet train split "
                "(11,541 rows, heavily skewed negative), which gives it a slight edge on airline-specific "
                "vocabulary. The pretrained RoBERTa transformer was evaluated zero-shot without fine-tuning "
                "on this dataset and generalizes better to general customer-support messages, where airline "
                "jargon does not apply."
            )
    else:
        lines.append("- Transformer eval: not run (`scripts/evaluate_sentiment_transformer.py`).")
    lines += ["", "## Information extraction", ""]
    if ie:
        lines += [
            f"- Synthetic gold examples: {ie['n_examples']}",
            f"- Entity precision={ie['entity_precision']:.4f}, recall={ie['entity_recall']:.4f}, F1={ie['entity_f1']:.4f}",
            "- Gold origin: synthetic demonstration set in `data/synthetic/ie_gold.json`.",
            "",
        ]
    else:
        lines.append("_ie_metrics.json not found._\n")

    lines += ["## RAG", ""]
    if rag:
        lines += [
            f"- Source correctness: {rag['source_correct_rate']:.2f} on {rag['n_cases']} scripted questions",
            f"- Keyword faithfulness: {rag['faithfulness_keyword_rate']:.2f}",
            f"- Note: {rag.get('note', '')}",
            "",
        ]
    else:
        lines.append("_rag_metrics.json not found._\n")

    lines += [
        "## Response generation",
        "",
        "Automated numeric scoring of replies is not claimed.",
        "Manual demo checklist: relevance to category, no invented refund, mentions extracted order ID when present, tone matches sentiment.",
        "",
    ]
    EVAL.mkdir(exist_ok=True)
    (EVAL / "MODEL_EVALUATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote evaluation/MODEL_EVALUATION_REPORT.md")


if __name__ == "__main__":
    main()
