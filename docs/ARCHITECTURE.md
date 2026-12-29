# Architecture

## What this system does

A customer message is turned into five structured outputs, then optionally a reply:

1. Category (classical ML)
2. Sentiment (pretrained transformer)
3. Priority (transparent rules)
4. Entities (regex + spaCy)
5. Knowledge answer (RAG) when the question is about policy

SQLite stores every `/analyze` and `/rag/query` call so the React dashboard KPIs are real.

## Why classical ML is still here

An LLM can guess a category, but that is not a measurable classifier. TF-IDF plus Logistic Regression / Naive Bayes / Linear SVM gives:

- a trained artefact in `models/classifier.joblib`
- precision, recall, F1, and a confusion matrix on a held-out test set
- a confidence score from `predict_proba`

That is the classification story you should defend in an interview.

## Component diagram

```mermaid
flowchart LR
    subgraph ingest [Data]
      Bitext[Bitext customer support]
      B77[BANKING77]
      Air[Airline tweets]
    end
    subgraph train [Training]
      Prep[Preprocess and map labels]
      Clf[TF-IDF + LR/NB/SVM]
      SentBase[Sklearn sentiment baseline]
    end
    subgraph runtime [Runtime]
      API[FastAPI]
      TF[Transformer sentiment]
      Prio[Priority rules]
      IE[Regex + spaCy]
      LLM[LangChain response]
      RAG[ChromaDB + embeddings]
      DB[(SQLite)]
    end
    UI[React + Vite dashboard]
    Bitext --> Prep
    B77 --> Prep
    Air --> SentBase
    Prep --> Clf
    API --> Clf
    API --> TF
    API --> Prio
    API --> IE
    API --> LLM
    API --> RAG
    API --> DB
    UI --> API
```

## Request path for POST /analyze

1. Validate JSON with Pydantic.
2. Normalize text.
3. Vectorize with the saved TF-IDF vocabulary and predict category + probabilities.
4. Run sklearn sentiment by default; transformer sentiment is optional via `SENTIMENT_BACKEND=transformer`.
5. Apply priority rules. Negative sentiment is not Critical by itself.
6. Extract entities; missing fields are `null`.
7. Generate both a grounded static reply and a dynamic reply from the configured provider. The default is local Ollama; if it is unavailable, the static reply is returned and the dynamic failure is reported.
8. Write a row to SQLite and return JSON.

## Dataset boundaries

| Dataset | Used for | Not used for |
| --- | --- | --- |
| Bitext customer support | Category training | Sentiment gold, priority gold |
| BANKING77 | Category training after intent mapping; official test stays test | Treating banking queries as e-commerce tickets without `source_dataset` |
| Twitter US Airline Sentiment | Sentiment experiments only | Support tickets, category model |

Kaggle `suraj520/customer-support-ticket-dataset` is the preferred ticket corpus when a Kaggle token exists. This repository defaults to the assignment's Hugging Face alternative so the pipeline is reproducible without Kaggle credentials.

## Priority design

Public corpora here do not provide a trustworthy 4-level ticket priority aligned with Low/Medium/High/Critical. The system therefore **does not invent priority labels**. Inference uses `app/nlp/priority.py`, which logs the keywords and sentiment signals that fired.
