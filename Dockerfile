FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LLM_PROVIDER=static \
    SENTIMENT_BACKEND=sklearn \
    RAG_BACKEND=tfidf \
    CORS_ALLOWED_ORIGINS=* \
    DATABASE_URL=sqlite:///./data/app.db

WORKDIR /app

COPY requirements-hf.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-hf.txt \
    && python -m spacy download en_core_web_sm

COPY app ./app
COPY models ./models
COPY data/knowledge_base ./data/knowledge_base

RUN mkdir -p /app/data

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
