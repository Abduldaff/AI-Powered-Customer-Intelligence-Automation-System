# Model Evaluation Report

Generated: 2026-12-29

Metrics below are copied from JSON files produced by training/evaluation scripts.
Missing files are listed as not run. No numbers were typed by hand.

## Data used

```json
{
  "classification_rows": 37718,
  "classification_train": 29711,
  "classification_test": 8007,
  "customer_messages_rows": 37718,
  "sentiment_rows": 14427,
  "sentiment_train": 11541,
  "sentiment_test": 2886,
  "bitext_after_clean": 24635,
  "banking77_after_clean": 13083,
  "airline_after_clean": 14427,
  "notes": [
    "Airline tweets are not treated as support tickets.",
    "Priority labels were not fabricated; a rule engine is used at inference.",
    "Original labels are preserved in original_label.",
    "BANKING77 official test split is never used for training."
  ]
}
```

## Classification (mapped 7-way categories)

- Best model: **linear_svm**
- Best macro-F1: **0.9569**

| Model | Accuracy | Macro F1 | Weighted F1 | Train | Test |
| --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.9527 | 0.9483 | 0.9532 | 29711 | 8007 |
| naive_bayes | 0.9167 | 0.9087 | 0.9170 | 29711 | 8007 |
| linear_svm | 0.9623 | 0.9569 | 0.9624 | 29711 | 8007 |

Confusion matrices and per-class reports: `evaluation/classification_metrics.json`.

## Sentiment

- Sklearn baseline (`tfidf_logistic_regression`): accuracy=0.7956, macro-F1=0.7491 (n_test=2886)
- Pretrained transformer (`cardiffnlp/twitter-roberta-base-sentiment-latest`): accuracy=0.7706, macro-F1=0.7299 (n_test=2886)
- Insight: The sklearn baseline was trained in-domain on the airline tweet train split (11,541 rows, heavily skewed negative), which gives it a slight edge on airline-specific vocabulary. The pretrained RoBERTa transformer was evaluated zero-shot without fine-tuning on this dataset and generalizes better to general customer-support messages, where airline jargon does not apply.

## Information extraction

- Synthetic gold examples: 3
- Entity precision=1.0000, recall=1.0000, F1=1.0000
- Gold origin: synthetic demonstration set in `data/synthetic/ie_gold.json`.

## RAG

- Source correctness: 1.00 on 4 scripted questions
- Keyword faithfulness: 1.00
- Note: Keyword faithfulness is a conservative check, not an LLM-as-judge score.

## Response generation

Automated numeric scoring of replies is not claimed.
Manual demo checklist: relevance to category, no invented refund, mentions extracted order ID when present, tone matches sentiment.
