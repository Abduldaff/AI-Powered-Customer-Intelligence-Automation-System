"""Download public datasets used by this project.

Kaggle's suraj520 customer-support-ticket-dataset requires a Kaggle API token.
The assignment explicitly allows the Bitext Hugging Face corpus as the
customer-support alternative; that is the default source here.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datasets import load_dataset

RAW = ROOT / "data" / "raw"
BANKING_DIR = RAW / "banking77"


def download_bitext() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / "customer_support.csv"
    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")
    ds.to_pandas().to_csv(out, index=False)
    print(f"Bitext saved: {out} rows={len(ds)}")
    return out


def download_airline() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / "airline_sentiment.csv"
    ds = load_dataset("osanseviero/twitter-airline-sentiment", split="train")
    ds.to_pandas().to_csv(out, index=False)
    print(f"Airline saved: {out} rows={len(ds)}")
    return out


def download_banking77() -> Path:
    BANKING_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("PolyAI/banking77")
    for split in ds:
        names = ds[split].features["label"].names
        df = ds[split].to_pandas()
        df["label_id"] = df["label"]
        df["label"] = df["label"].map(lambda i: names[int(i)])
        path = BANKING_DIR / f"{split}.csv"
        df.to_csv(path, index=False)
        print(f"BANKING77 {split}: {path} rows={len(df)}")
    return BANKING_DIR


def main() -> None:
    download_bitext()
    download_airline()
    download_banking77()
    print("Download complete.")


if __name__ == "__main__":
    main()
