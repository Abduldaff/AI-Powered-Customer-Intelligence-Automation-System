# AI-Powered Customer Intelligence & Automation System

> A production-style, end-to-end Customer Intelligence platform combining **classical Machine Learning**, **pretrained Transformer NLP**, **rule-based priority detection**, **structured information extraction**, **policy-grounded response generation**, **Retrieval-Augmented Generation (RAG)**, **FastAPI REST API**, **SQLite persistence**, and a **Streamlit operations dashboard**.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Why This Is Not Just an LLM Wrapper](#2-why-this-is-not-just-an-llm-wrapper)
3. [System Architecture & Request Flow](#3-system-architecture--request-flow)
4. [The Six Mandatory Modules (+ Unified Assistant)](#4-the-six-mandatory-modules--unified-assistant)
5. [Datasets, Schemas, Licenses & Preprocessing](#5-datasets-schemas-licenses--preprocessing)
6. [Third-Party APIs, Pretrained Models & External Services](#6-third-party-apis-pretrained-models--external-services)
7. [Model Evaluation Results](#7-model-evaluation-results)
8. [Project Folder Structure](#8-project-folder-structure)
9. [Setup & Installation (Windows PowerShell)](#9-setup--installation-windows-powershell)
10. [Configuration (`.env`)](#10-configuration-env)
11. [Reproducing the Data, Training & Evaluation Pipeline](#11-reproducing-the-data-training--evaluation-pipeline)
12. [Running the Application](#12-running-the-application)
13. [REST API Reference](#13-rest-api-reference)
14. [Streamlit Dashboard Guide](#14-streamlit-dashboard-guide)
15. [Testing](#15-testing)
16. [Troubleshooting](#16-troubleshooting)
17. [Demo Script & Interview Talking Points](#17-demo-script--interview-talking-points)
18. [Submission Checklist](#18-submission-checklist)

---

## 1. Project Overview

Customer support teams receive thousands of unstructured messages across billing, refunds, technical faults, delivery delays, and account access. Manually reading, routing, prioritizing, extracting order details, checking company policy, and drafting safe replies does not scale.

This system automates that entire triage-to-reply workflow:

```text
Customer Message
   ├──► 1. Category Classification     (Trained TF-IDF + Linear SVM model)
   ├──► 2. Sentiment Analysis          (Pretrained RoBERTa Transformer + sklearn fallback)
   ├──► 3. Priority Detection          (Transparent 4-level rule engine with explanation)
   ├──► 4. Information Extraction      (Regex + spaCy NER → validated JSON, null if missing)
   ├──► 5. Policy Retrieval (RAG)      (Sentence Transformers + ChromaDB + source citations)
   ├──► 6. Grounded Reply Generation   (LangChain prompt + Ollama/OpenAI + static fallback)
   └──► 7. Persistence & Analytics     (SQLite via SQLAlchemy → live Streamlit KPIs)
```

Everything is exposed through a modular **FastAPI** backend with interactive Swagger docs and consumed by a multi-page **Streamlit** dashboard.

---

## 2. Why This Is Not Just an LLM Wrapper

A core requirement of the ImpactVibes assignment is demonstrating *actual* AI/ML engineering rather than calling a single LLM API:

| Capability | Actual Implementation | Why It Matters |
| --- | --- | --- |
| **Message Classification** | Trained `TfidfVectorizer` + `LogisticRegression` / `MultinomialNB` / `LinearSVC` (calibrated) compared on 8,007 held-out test rows; winner saved in `models/classifier.joblib` | Real feature engineering, model comparison, confusion matrix, macro-F1, and deterministic `predict_proba` confidence |
| **Sentiment Analysis** | Pretrained `cardiffnlp/twitter-roberta-base-sentiment-latest` evaluated zero-shot against a trained in-domain TF-IDF + Logistic Regression baseline on 2,886 held-out airline tweets | Honest comparison of domain-trained classical ML vs. general pretrained transformer |
| **Priority Detection** | Explicit, auditable rule engine (`app/nlp/priority.py`) producing `Low`, `Medium`, `High`, or `Critical` plus the exact signals that fired | Public datasets lack aligned 4-level priority labels; rules avoid fabricating gold labels and ensure negative sentiment ≠ Critical |
| **Information Extraction** | Hybrid regex + spaCy (`en_core_web_sm`) pipeline validated with Pydantic (`ExtractOut`) | Fast, explainable, zero hallucination; missing fields strictly return `null` |
| **RAG Knowledge Assistant** | PyPDF text extraction → word-chunking with overlap → `all-MiniLM-L6-v2` embeddings → persistent `ChromaDB` cosine index → cited retrieval | Policy answers stay traceable to exact source filenames and excerpts |
| **Response Generation** | LangChain `ChatPromptTemplate` injecting classification, sentiment, priority, entities, and RAG context into Ollama (default) or OpenAI, **always** paired with a grounded static template alternative | Never fabricates refunds/dates/policies; app remains 100% functional even if the LLM server is offline |

---

## 3. System Architecture & Request Flow

```mermaid
flowchart LR
    subgraph data ["Data Sources"]
      Bitext["Bitext Customer Support (synthetic)"]
      B77["BANKING77 (official train/test)"]
      Air["Twitter US Airline Sentiment"]
      KB["6 Demo Policy PDFs"]
    end

    subgraph train ["Offline Pipeline (scripts/)"]
      Prep["preprocess.py\nclean + map labels + split"]
      ClfTrain["train_classifier.py\nTF-IDF + LR / NB / Linear SVM"]
      SentTrain["train_sentiment_baseline.py\nTF-IDF + Logistic Regression"]
      Ingest["RAG Ingestion\nPyPDF + chunk + MiniLM"]
    end

    subgraph runtime ["FastAPI Backend (app/)"]
      API["REST Endpoints\n/analyze /classify /sentiment\n/extract /generate-response\n/rag/query /rag/upload\n/history /health /assistant"]
      Clf["models/classifier.joblib"]
      RoBERTa["RoBERTa Sentiment\n(+ sklearn fallback)"]
      Prio["Rule-Based Priority Engine"]
      IE["Regex + spaCy Extractor"]
      LLM["LangChain + Ollama / OpenAI\n(+ grounded template fallback)"]
      Chroma[("ChromaDB\nPersistent Vector Store")]
      DB[("SQLite\nanalysis_history")]
    end

    UI["Streamlit Dashboard\n(frontend/dashboard.py)"]

    Bitext --> Prep
    B77 --> Prep
    Prep --> ClfTrain --> Clf
    Air --> SentTrain --> RoBERTa
    KB --> Ingest --> Chroma

    UI --> API
    API --> Clf
    API --> RoBERTa
    API --> Prio
    API --> IE
    API --> Chroma
    API --> LLM
    API --> DB
```

### Step-by-Step Request Path for `POST /analyze`

1. **Validate** request body (`message`, `generate_response`) with Pydantic (`AnalyzeIn`).
2. **Classify** normalized text using the saved `models/classifier.joblib` pipeline to obtain category, confidence, and all 7 class probabilities.
3. **Analyze sentiment** with `cardiffnlp/twitter-roberta-base-sentiment-latest` (falling back to `models/sentiment_sklearn.joblib` if the transformer cannot load).
4. **Detect priority** via `detect_priority(text, sentiment, score, category)` returning level, score, human-readable explanation, and triggered signals.
5. **Extract entities** via hybrid regex + spaCy NER (`customer_name`, `customer_id`, `order_id`, `product_name`, `payment_amount`, `purchase_date`, `issue_description`, `requested_action`, `contact_email`, `contact_phone`), returning `null` for anything absent.
6. **Enrich demo profile** (optional): `app/customer_profiles.py` checks if the message matches one of 3 sample demonstration profiles (`CUST-1001`, `CUST-4421`, `CUST-5502`) to demonstrate CRM lookup. Unknown customers return `null`.
7. **Retrieve policy context (RAG)**: If the message mentions policy-sensitive terms (`refund`, `return`, `cancel`, `deliver`, `late`, `payment`, `charged`, `deduct`, `card`, `warranty`), top-3 chunks are queried from ChromaDB.
8. **Generate response**: LangChain formats the system + human prompt with all upstream signals and calls the configured LLM (`ollama` by default, or `openai`). Both `static_response` (policy-grounded template) and `dynamic_response` (LLM output, or `null` + `dynamic_error` if unavailable) are returned alongside metadata (`missing_information`, `action_plan`, `policy_points`, `human_review_required`).
9. **Persist** the analyzed record to SQLite (`analysis_history`) so Streamlit KPIs and charts reflect real database data.

---

## 4. The Six Mandatory Modules (+ Unified Assistant)

### Module 1 — Intelligent Customer Message Classification (`app/ml/`)
- **Files**: `app/ml/classifier.py`, `app/ml/label_maps.py`, `scripts/train_classifier.py`
- **Target Categories (7)**: `Technical Support`, `Billing and Payments`, `Order and Delivery`, `Refund and Cancellation`, `Account Management`, `General Enquiry`, `Customer Complaints`
- **Pipeline**: Text normalization (`app/nlp/preprocess.py`) → `TfidfVectorizer` (unigrams/bigrams, sublinear TF) → model comparison (`LogisticRegression`, `MultinomialNB`, calibrated `LinearSVC`).
- **Model Selection**: Chosen strictly by held-out **macro-F1** (not accuracy alone, to guard against class imbalance). Winner: **`linear_svm`** (`macro_f1 = 0.9569`, `accuracy = 0.9623`), saved with Joblib to `models/classifier.joblib`.

### Module 2 — Sentiment Analysis & Priority Detection (`app/nlp/sentiment.py`, `app/nlp/priority.py`)
- **Sentiment**: Uses Hugging Face `cardiffnlp/twitter-roberta-base-sentiment-latest` outputting `positive`, `neutral`, `negative` plus per-class probabilities. If offline/unavailable, seamlessly falls back to `models/sentiment_sklearn.joblib`.
- **Priority**: Transparent 4-tier rule engine (`Low`, `Medium`, `High`, `Critical`):
  - **Critical**: Safety, fraud, legal-risk markers (`fraud`, `stolen`, `unauthorized`, `data breach`, `hacked`, `lawsuit`, `attorney`, `police`, etc.)
  - **High**: Urgency/service-failure markers (`urgent`, `asap`, `immediately`, `not received`, `double charged`, `locked out`, etc.), boosted when paired with negative sentiment
  - **Medium**: Operational issue keywords (`refund`, `cancel`, `delay`, `late`, `not working`, `missing`, etc.) or `Customer Complaints` with negative sentiment
  - **Low**: Positive or neutral messages with no risk/urgency signals
  - **Key Principle**: *Negative sentiment alone does NOT trigger Critical priority.*

### Module 3 — AI-Based Information Extraction (`app/nlp/extractor.py`)
- Extracts 10 structured fields validated by Pydantic (`ExtractOut`):
  `customer_name`, `customer_id`, `order_id`, `product_name`, `payment_amount`, `purchase_date`, `issue_description`, `requested_action`, `contact_email`, `contact_phone`
- Uses precision regexes for IDs/emails/phones/amounts/dates/actions and spaCy `en_core_web_sm` NER for fallback `PERSON`, `PRODUCT`/`ORG`, `MONEY`, and `DATE` entities.
- Includes explicit guardrails so generic words (`yesterday`, `today`) and numeric IDs (like `Account 8812`) are **not** misclassified as `purchase_date`. Missing values always return `null`.

### Module 4 — Context-Aware AI Response Generation (`app/llm/response_generator.py`)
- Built with `langchain_core.prompts.ChatPromptTemplate`.
- Combines category, confidence, sentiment, priority, priority explanation, extracted entities, and retrieved RAG policy chunks.
- Returns **both**:
  - `dynamic_response`: Generated via local open-source **Ollama** (`glm-5.3-flash:cloud` by default) or optional **OpenAI** (`gpt-4o-mini`).
  - `static_response`: Always-available, policy-grounded template reply that cites retrieved policy filenames and asks for missing order/payment details.
- Also returns structured triage metadata: `summary`, `model_confidence`, `missing_information`, `action_plan`, `policy_points`, `grounding_status`, and `human_review_required`.

### Module 5 — Knowledge-Based AI Assistant Using RAG (`app/rag/pipeline.py`)
- **Knowledge Base (`data/knowledge_base/`)**: 6 sample demonstration policy PDFs generated by `scripts/generate_knowledge_base.py` (clearly marked as demo policies, not real company policies):
  - `refund_policy.pdf`
  - `delivery_policy.pdf`
  - `payment_policy.pdf`
  - `cancellation_policy.pdf`
  - `product_information.pdf`
  - `customer_faq.pdf`
- **Ingestion**: `PyPDF` (`PdfReader`) extraction (plus `.txt` support) → word-based chunking (`chunk_size=700`, `overlap=120`) → normalized `all-MiniLM-L6-v2` embeddings → persistent `ChromaDB` collection (`customer_kb`, cosine space).
- **Retrieval & Answering**: Embeds user query → retrieves `top_k` similar chunks with cosine similarity scores → answers strictly from retrieved excerpts with filename citations. Uploads via `POST /rag/upload` immediately index new PDF/TXT files into ChromaDB.

### Module 6 — Backend REST API & Database (`app/main.py`, `app/api/`, `app/database/`)
- Modular FastAPI routers (`health`, `intelligence`, `rag`, `history`), strict Pydantic schemas, CORS middleware, global exception handler, and automatic SQLite table creation on startup.
- Bonus endpoint `POST /assistant`: Unified conversational router that directs analytics queries to live SQLite summaries, policy questions to RAG, and ticket text to the full `/analyze` pipeline.

---

## 5. Datasets, Schemas, Licenses & Preprocessing

All datasets have **different schemas** and are **never concatenated raw**. Full mapping dictionaries live in `app/ml/label_maps.py`, and exact counts are recorded in `docs/preprocessing_report.json`.

| Dataset | Local Path | Source & License | Raw Rows | After Cleaning | Used For | NOT Used For |
| --- | --- | --- | --- | --- | --- | --- |
| **Bitext Customer Support** *(assignment's allowed Hugging Face alternative)* | `data/raw/customer_support.csv` | [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) — CDLA-Sharing-1.0 *(synthetic customer-service text)* | 26,872 | 24,635 | Category classification (stratified 80/20 split) | Sentiment gold, Priority gold |
| **BANKING77** | `data/raw/banking77/{train,test}.csv` | [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77) — CC BY 4.0 | 10,003 train + 3,080 test | 13,083 | Category classification after mapping 77 intents → 7 categories (**official test split never used for training**) | Unmapped e-commerce tickets without `source_dataset` |
| **Twitter US Airline Sentiment** | `data/raw/airline_sentiment.csv` | CrowdFlower via [`osanseviero/twitter-airline-sentiment`](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment) — CC BY-NC-SA 4.0 | 14,640 *(36 duplicates removed)* | 14,427 *(neg: 9,080 / neu: 3,057 / pos: 2,290)* | Sentiment evaluation & sklearn baseline (stratified 80/20 split) | Support tickets, Category model |

> **Data Integrity Rules Enforced**
> - Kaggle `suraj520/customer-support-ticket-dataset` requires a Kaggle API token and is therefore **not assumed to be present**; Bitext (the assignment's permitted alternative) ensures zero-credential reproducibility.
> - Original labels are preserved in the `original_label` column in processed CSVs.
> - BANKING77's official `test.csv` is strictly held out from training (`classification_train = 29,711`, `classification_test = 8,007`).
> - Airline tweets are **never** treated as support tickets.
> - Priority labels are **never** fabricated; a transparent rule engine runs at inference.
> - Synthetic IE gold examples live separately in `data/synthetic/ie_gold.json`.

Processed outputs saved under `data/processed/`:
- `classification_data.csv` — 37,718 rows (Bitext + BANKING77 mapped to 7 categories)
- `customer_messages.csv` — 37,718 rows
- `sentiment_data.csv` — 14,427 rows (Airline tweets, 3 sentiment classes)

---

## 6. Third-Party APIs, Pretrained Models & External Services

Per the assignment instructions, all external models, APIs, and services used by this project are listed below:

| Component | Name / Identifier | Type | Required? | Purpose |
| --- | --- | --- | --- | --- |
| **Sentiment Transformer** | `cardiffnlp/twitter-roberta-base-sentiment-latest` | Hugging Face Pretrained Model | Auto-downloaded on first use (has local sklearn fallback) | 3-class sentiment prediction with confidence scores |
| **RAG Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face Pretrained Model | Auto-downloaded on first use | Dense vector embeddings for knowledge-base chunks & queries |
| **spaCy NLP Model** | `en_core_web_sm` | spaCy Pretrained Pipeline | Optional (falls back to regex-only if missing) | NER fallback for `PERSON`, `PRODUCT`/`ORG`, `MONEY`, `DATE` |
| **Local LLM (Default)** | Ollama (`glm-5.3-flash:cloud` at `http://127.0.0.1:11434`) | Local Open-Source LLM Server | Optional (grounded static fallback always works) | Dynamic response generation, RAG synthesis, analytics phrasing |
| **Cloud LLM (Optional)** | OpenAI API (`gpt-4o-mini`) | Paid External API | Optional (disabled unless `LLM_PROVIDER=openai` and key set) | Alternative dynamic LLM provider |
| **Vector Database** | ChromaDB (`./data/chroma`) | Local Embedded Library | Local (no external service) | Persistent cosine similarity search over policy PDFs |
| **Relational Database** | SQLite (`./data/app.db`) | Local Embedded Database | Local (no external service) | Stores analysis and RAG query history for dashboard KPIs |

---

## 7. Model Evaluation Results

All numbers below are generated automatically by scripts in `scripts/` and compiled into `evaluation/MODEL_EVALUATION_REPORT.md`. **No metrics are typed by hand.**

### 7.1 Message Classification (7 Categories — 29,711 train / 8,007 test)

| Model | Accuracy | Macro F1 | Weighted F1 | Selected |
| --- | :---: | :---: | :---: | :---: |
| `logistic_regression` | 0.9527 | 0.9483 | 0.9532 | — |
| `naive_bayes` | 0.9167 | 0.9087 | 0.9170 | — |
| **`linear_svm`** | **0.9623** | **0.9569** | **0.9624** | **✅ Best (Macro F1)** |

Per-class F1 for the winning **`linear_svm`** model (`evaluation/classification_metrics.json`):
- `Refund and Cancellation`: **0.9791** (n=823)
- `Account Management`: **0.9766** (n=1,448)
- `General Enquiry`: **0.9714** (n=1,783)
- `Order and Delivery`: **0.9710** (n=1,067)
- `Billing and Payments`: **0.9568** (n=1,726)
- `Customer Complaints`: **0.9412** (n=520)
- `Technical Support`: **0.9023** (n=640)

### 7.2 Sentiment Analysis (Airline Tweets Test Split — n = 2,886)

| Model | Mode | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | :---: | :---: | :---: |
| `tfidf_logistic_regression` | Trained in-domain (11,541 train rows) | 0.7956 | 0.7491 | 0.7989 |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Pretrained zero-shot (no fine-tuning) | 0.7706 | 0.7299 | 0.7803 |

> **Engineering Insight**: The sklearn baseline edges out zero-shot RoBERTa on this test split because it was trained directly on the heavily skewed airline corpus (62.9% negative) and memorizes airline-specific cues. In production, the pretrained RoBERTa model is used as the default because it generalizes better to unseen general customer-support messages, while the sklearn model provides a fast offline fallback.

### 7.3 Information Extraction (`data/synthetic/ie_gold.json`)

- **Synthetic gold examples**: 3 (clearly marked as synthetic demonstration data, not public gold labels)
- **Entity Precision**: `1.0000` | **Entity Recall**: `1.0000` | **Entity F1**: `1.0000`
- *(Note: Earlier spaCy DATE fallback produced 2 false positives on `"Account 8812"` and `"yesterday"`. Filtering out numeric IDs and generic relative words resolved both issues.)*

### 7.4 RAG Knowledge Assistant (`evaluation/rag_metrics.json`)

- **Scripted demonstration policy questions**: 4
- **Source correctness rate**: `1.00` (4/4 retrieved the expected policy PDF)
- **Keyword faithfulness rate**: `1.00` (4/4 answers contained the verified policy fact)
- *(Conservative automated check — not an LLM-as-judge score.)*

### 7.5 Response Generation

Automated numeric scoring of free-text replies is **not** claimed. Responses are verified via a manual checklist: category relevance, no invented refunds/dates, includes extracted order ID when present, tone matches sentiment & priority, and cites retrieved policy files.

---

## 8. Project Folder Structure

```text
AI-Powered Customer Intelligence & Automation System/
├── app/
│   ├── main.py                      # FastAPI entry point, CORS, lifespan DB init, error handler
│   ├── config.py                    # Pydantic Settings loaded from .env / environment
│   ├── schemas.py                   # Pydantic request/response contracts for all endpoints
│   ├── services.py                  # Orchestrates the full POST /analyze pipeline
│   ├── customer_profiles.py         # 3 demo CRM profiles for contextual enrichment
│   ├── api/
│   │   ├── deps.py                  # SQLAlchemy DB session dependency
│   │   └── routes/
│   │       ├── health.py            # GET /health
│   │       ├── intelligence.py      # /classify, /sentiment, /extract, /generate-response, /analyze, /assistant
│   │       ├── rag.py               # POST /rag/query, POST /rag/upload
│   │       └── history.py           # GET /history (records + live KPI aggregations)
│   ├── ml/
│   │   ├── classifier.py            # Load models/classifier.joblib & predict category + probabilities
│   │   └── label_maps.py            # Explicit Bitext & BANKING77 → 7-category mapping dicts
│   ├── nlp/
│   │   ├── preprocess.py            # Text cleaning & normalization (URLs, handles, whitespace)
│   │   ├── sentiment.py             # RoBERTa transformer + sklearn fallback
│   │   ├── priority.py              # Transparent 4-level rule engine with explanations
│   │   └── extractor.py             # Hybrid Regex + spaCy NER entity extractor
│   ├── llm/
│   │   └── response_generator.py    # LangChain prompts, Ollama/OpenAI calls, grounded template fallback
│   ├── rag/
│   │   └── pipeline.py              # PyPDF loader, chunking, MiniLM embeddings, ChromaDB query/ingest
│   ├── database/
│   │   ├── session.py               # SQLAlchemy engine, SessionLocal, init_db()
│   │   ├── models.py                # AnalysisRecord ORM table (analysis_history)
│   │   └── crud.py                  # save_record(), list_history(), analytics_summary()
│   └── utils/
│       └── logging.py               # Structured logger configuration
├── frontend/
│   └── dashboard.py                 # 8-page Streamlit dashboard + floating support assistant
├── scripts/
│   ├── download_datasets.py         # Downloads Bitext, BANKING77, and Airline Sentiment
│   ├── preprocess.py                # Cleans, maps labels, splits, writes docs/preprocessing_report.json
│   ├── train_classifier.py          # Trains & compares LR, NB, Linear SVM; saves best model
│   ├── train_sentiment_baseline.py  # Trains TF-IDF + LR baseline on Airline tweets
│   ├── evaluate_sentiment_transformer.py  # Evaluates RoBERTa zero-shot on Airline test split
│   ├── generate_knowledge_base.py   # Generates 6 demonstration policy PDFs
│   ├── evaluate_ie.py               # Evaluates entity extraction on synthetic gold set
│   ├── evaluate_rag.py              # Evaluates RAG source correctness & keyword faithfulness
│   └── compile_evaluation_report.py # Aggregates JSON metrics → evaluation/MODEL_EVALUATION_REPORT.md
├── data/
│   ├── raw/                         # Downloaded public datasets (gitignored)
│   ├── processed/                   # Cleaned CSV datasets (gitignored)
│   ├── knowledge_base/              # 6 sample policy PDFs (and user uploads)
│   ├── synthetic/ie_gold.json       # Small synthetic IE gold evaluation set
│   ├── chroma/                      # Persistent ChromaDB vector store (gitignored)
│   └── app.db                       # SQLite database (gitignored)
├── models/                          # Saved .joblib artifacts (gitignored)
├── evaluation/                      # Metric JSONs & compiled MODEL_EVALUATION_REPORT.md
├── docs/                            # ARCHITECTURE.md, DATASETS.md, SAMPLE_API.md, TESTING.md, preprocessing_report.json
├── tests/                           # Pytest unit & API integration tests (21 tests)
├── .streamlit/config.toml           # Dark navy & indigo dashboard theme configuration
├── .env.example                     # Safe environment variable template
├── pytest.ini                       # Pytest configuration
├── requirements.txt                 # Python 3.11+ dependencies
└── README.md                        # This documentation
```

---

## 9. Setup & Installation (Windows PowerShell)

**Python 3.11+** is required (verified with **Python 3.11.9**).

```powershell
# 1. Navigate to the project folder
cd "C:\Users\abdul\OneDrive\Desktop\AI-Powered Customer Intelligence & Automation System"

# 2. Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Download NLP resources
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt stopwords wordnet

# 5. Create local environment file
copy .env.example .env
```

*(Optional) Enable local open-source LLM generation with Ollama:*
```powershell
ollama pull glm-5.3-flash:cloud
```
If Ollama is not installed or stopped, the API and dashboard still work completely — `static_response` / `static_answer` is always returned and `dynamic_error` explains why dynamic LLM synthesis was skipped.

---

## 10. Configuration (`.env`)

Copy `.env.example` to `.env`. Defaults work out of the box with no API keys required:

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `ollama` (local open-source), `openai`, or `static` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama server URL |
| `OLLAMA_MODEL` | `glm-5.3-flash:cloud` | Ollama model tag |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Request timeout for Ollama chat generation |
| `OPENAI_API_KEY` | *(empty)* | Required only if `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model name |
| `DATABASE_URL` | `sqlite:///./data/app.db` | SQLAlchemy database connection string |
| `CHROMA_PATH` | `./data/chroma` | Persistent ChromaDB directory |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers embedding model |
| `SENTIMENT_MODEL` | `cardiffnlp/twitter-roberta-base-sentiment-latest` | Hugging Face sentiment model |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | FastAPI host and port |
| `LOG_LEVEL` | `INFO` | Application logging level |

---

## 11. Reproducing the Data, Training & Evaluation Pipeline

Run these scripts from the project root with `.venv` activated:

```powershell
# Download raw datasets (Bitext, BANKING77, Airline Sentiment)
python scripts\download_datasets.py

# Inspect, clean, map labels, and perform stratified splits
python scripts\preprocess.py

# Train and compare Logistic Regression, Naive Bayes, and Linear SVM
python scripts\train_classifier.py

# Train TF-IDF + Logistic Regression sentiment baseline
python scripts\train_sentiment_baseline.py

# Generate the 6 demonstration policy PDFs
python scripts\generate_knowledge_base.py

# Run Information Extraction & RAG evaluations
python scripts\evaluate_ie.py
python scripts\evaluate_rag.py

# Evaluate pretrained RoBERTa sentiment (downloads weights; slower)
python scripts\evaluate_sentiment_transformer.py

# Compile evaluation/MODEL_EVALUATION_REPORT.md from all JSON outputs
python scripts\compile_evaluation_report.py
```

---

## 12. Running the Application

Start both services in separate terminals with `.venv` activated:

**Terminal 1 — FastAPI Backend**
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit Dashboard**
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend\dashboard.py
```

| Service | URL |
| --- | --- |
| **Streamlit Dashboard** | http://127.0.0.1:8501 |
| **Interactive API Docs (Swagger)** | http://127.0.0.1:8000/docs |
| **Alternative API Docs (ReDoc)** | http://127.0.0.1:8000/redoc |
| **Health Check** | http://127.0.0.1:8000/health |

---

## 13. REST API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status and classifier model availability |
| `POST` | `/analyze` | Full end-to-end pipeline + SQLite persistence |
| `POST` | `/classify` | Category prediction, confidence, and all 7 class probabilities |
| `POST` | `/sentiment` | Sentiment label, score, per-class scores, and model source |
| `POST` | `/extract` | Structured entity extraction (`null` for missing fields) |
| `POST` | `/generate-response` | Grounded response generation with triage metadata |
| `POST` | `/rag/query` | Semantic policy retrieval + grounded answer + source citations |
| `POST` | `/rag/upload` | Upload and immediately ingest a `.pdf` or `.txt` policy file |
| `GET` | `/history` | Stored SQLite analysis records and live KPI aggregations |
| `POST` | `/assistant` | Unified assistant routing analytics, policy RAG, or message analysis |

Full real sample **requests and responses** captured directly from the live application are documented in [`docs/SAMPLE_API.md`](docs/SAMPLE_API.md).

---

## 14. Streamlit Dashboard Guide

The dashboard (`frontend/dashboard.py`) uses a dark navy and indigo theme (`.streamlit/config.toml`) and displays **live** metrics fetched from FastAPI + SQLite (no hardcoded statistics):

1. **Overview** — Real-time KPI cards (analysed messages, negative %, high+critical count, top category), category/sentiment/priority charts, and model confidence view.
2. **Message Analysis** — Paste any customer message to inspect classification probabilities, sentiment scores, priority explanation + fired signals, extracted entities JSON, and demo CRM profile match.
3. **AI Response Generator** — View dynamic LLM response side-by-side with the grounded static template, missing info alerts, recommended action plan, and policy evidence.
4. **Knowledge Assistant** — Interactive RAG Q&A over the policy PDFs with cited sources and chunk similarity scores.
5. **Document Library** — Upload new `.pdf` or `.txt` documents directly to `POST /rag/upload` to index them live into ChromaDB.
6. **History & Analytics** — Browse persisted SQLite records and filterable distributions.
7. **Settings** — Displays active LLM provider, Ollama endpoint/model, database/vector paths, and active model stack.
8. **API Documentation** — Endpoint table, link to Swagger UI, and an interactive `/analyze` tester.
- **Floating Support Bot** — Accessible on every page, backed by `POST /assistant`.

---

## 15. Testing

Run the full automated test suite (21 unit & API integration tests):

```powershell
pytest -v
```

Test coverage includes:
- `tests/test_api.py` — `/health`, `/extract`, and `/assistant` (both dynamic success and graceful Ollama-failure fallback)
- `tests/test_preprocess.py` — URL/handle stripping and normalization
- `tests/test_label_maps.py` — Bitext and BANKING77 label-mapping correctness
- `tests/test_priority.py` — Fraud → Critical, urgent negative → High, negative alone ≠ Critical
- `tests/test_extractor.py` — Regex + spaCy extraction
- `tests/test_customer_profiles.py` — Known demo profile matching vs unknown customer returning `None`
- `tests/test_rag_pipeline.py` — Static + dynamic RAG responses and fallback behavior
- `tests/test_response_generator.py` — Policy-grounded replies, locked-account flow, Ollama chat endpoint mocking

---

## 16. Troubleshooting

| Issue | Solution |
| --- | --- |
| `Classifier not found at models/classifier.joblib` | Run `python scripts\train_classifier.py` to train and save the model. |
| `Ollama generation failed: [WinError 10061]` | Ollama is not running. Either start Ollama and run `ollama pull glm-5.3-flash:cloud`, or rely on the grounded static fallback (always returned). |
| `spaCy model unavailable` | Run `python -m spacy download en_core_web_sm`. Extractor falls back to regex-only until installed. |
| First `/sentiment` or `/rag/query` call is slow | First call downloads Hugging Face weights (`twitter-roberta-base-sentiment-latest` / `all-MiniLM-L6-v2`) into the local cache. Subsequent calls are fast. |
| Streamlit shows `API offline` | Ensure FastAPI (`uvicorn app.main:app --port 8000`) is running in Terminal 1. |
| PowerShell blocks `.venv\Scripts\Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.venv\Scripts\python.exe` directly. |

---

## 17. Demo Script & Interview Talking Points

### 5–10 Minute Demo Video Flow
1. **(0:00–1:30)** Overview & Architecture — Show `README.md` Mermaid diagram and explain why this is a true ML + NLP + RAG system, not an LLM wrapper.
2. **(1:30–3:00)** Data & Evaluation — Show `docs/preprocessing_report.json` and `evaluation/MODEL_EVALUATION_REPORT.md` (Linear SVM 96.23% accuracy / 0.9569 macro-F1; sentiment baseline vs zero-shot RoBERTa insight).
3. **(3:00–5:30)** Live API & Swagger — Open `/docs`, run `/health`, `/classify`, `/extract`, and `/analyze` with a refund + order ID message.
4. **(5:30–7:00)** RAG Knowledge Assistant — Ask *"How many days do I have to request a refund?"* and show `refund_policy.pdf` citation + excerpt. Upload a sample `.txt` policy file live.
5. **(7:00–9:00)** Streamlit Dashboard — Walk through Overview KPIs updating from SQLite, Message Analysis, AI Response Generator, History & Analytics, and the floating assistant.

### Key Interview Talking Points
1. **Why TF-IDF + linear models for classification?** Strong, fast, interpretable n-gram baseline with real confusion matrices and `predict_proba` confidence.
2. **Why choose `linear_svm` by macro-F1 instead of accuracy?** Macro-F1 weights minority classes like `Customer Complaints` (n=520) equally with `General Enquiry` (n=1,783).
3. **Why not merge datasets raw?** Different schemas and label ontologies. `app/ml/label_maps.py` makes every mapping explicit and traceable via `original_label`.
4. **Why a rule engine for priority?** Public datasets lack aligned 4-level priority labels; auditable rules prevent fabricated ground truth and prevent negative tone alone from causing false Critical alerts.
5. **Why pair every LLM call with a grounded static fallback?** Production resilience — no fake policy hallucinations and zero downtime when an external/local LLM is unavailable.

---

## 18. Submission Checklist

Mapped directly to the ImpactVibes Pvt. Ltd. assessment email:

- [x] Complete modular source code (6 mandatory modules + unified assistant)
- [x] Functional FastAPI backend with working endpoints and Swagger docs
- [x] Streamlit dashboard reading live SQLite & model outputs
- [x] Trained ML models (`models/classifier.joblib`, `models/sentiment_sklearn.joblib`)
- [x] ChromaDB RAG pipeline with 6 demo policy PDFs + live upload
- [x] Comprehensive `README.md` with setup, architecture, execution, and third-party disclosure
- [x] Model evaluation report (`evaluation/MODEL_EVALUATION_REPORT.md`) with real script-generated metrics
- [x] System architecture diagram (`README.md` + `docs/ARCHITECTURE.md`)
- [x] Sample API requests and real responses (`docs/SAMPLE_API.md`)
- [x] Automated test suite (`pytest -v` — 21 passing tests)
- [ ] Initialize Git repo, push to GitHub (keeping `.env` gitignored), and share link
- [ ] Record 5–10 minute demonstration video following Section 17

---

*Built for the **ImpactVibes Pvt. Ltd.** AI/ML Engineer Technical Assessment.*
