# Datasets, licenses, and mapping

## Sources

| File | Source | License / terms | Role |
| --- | --- | --- | --- |
| `data/raw/customer_support.csv` | [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | CDLA-Sharing-1.0 | Customer message classification. Corpus is **synthetic** customer-service text, not live tickets. |
| `data/raw/airline_sentiment.csv` | CrowdFlower Twitter US Airline Sentiment via [osanseviero/twitter-airline-sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment) | CC BY-NC-SA 4.0 on the Hub copy | Sentiment only. Tweets are **not** support tickets. Non-commercial share-alike terms apply to that snapshot. |
| `data/raw/banking77/*.csv` | [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) | CC BY 4.0 | Fine-grained banking intents, mapped to project categories. |

The Kaggle customer-support ticket dataset (suraj520) was **not assumed to be present**. It typically requires a Kaggle API token. If you later add it, place it at `data/raw/kaggle_customer_support_tickets.csv` and extend `scripts/preprocess.py` without dropping `original_label`.

## Schema notes

Datasets do **not** share a schema.

- Bitext: `instruction`, `category`, `intent`, `response`, `flags`
- Airline: tweet metadata + `airline_sentiment` + `text`
- BANKING77: `text` + 77-way `label`

They are never concatenated raw. After mapping, Bitext and BANKING77 share only the project category column plus `source_dataset` and `original_label`.

## Mapping highlights

- Bitext `complaint` → Customer Complaints
- Bitext `cancel_order` → Refund and Cancellation even though the Bitext category is ORDER
- BANKING77 `request_refund` / `Refund_not_showing_up` → Refund and Cancellation
- BANKING77 card hardware failures → Technical Support

Full dictionaries live in `app/ml/label_maps.py`.

## Splits

- Bitext: stratified 80/20 on `mapped_category`, `random_state=42`
- BANKING77: **official** train/test split from Hugging Face. Official test is never used for training.
- Airline: stratified 80/20 on `sentiment`. Transformer evaluation uses the test split only.

## Priority labels

None of the three default sources provide Low/Medium/High/Critical ticket priority aligned with this product. Priority is a documented rule engine, not a fabricated gold column.

## Record counts

Exact counts after cleaning are written to `docs/preprocessing_report.json` when you run `scripts/preprocess.py`. Do not quote numbers in the README until that file exists.
