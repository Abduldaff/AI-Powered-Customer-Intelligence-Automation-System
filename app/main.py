import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import health, history, intelligence, rag
from app.config import get_settings
from app.database.session import init_db
from app.utils.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    # Pre-warm lightweight ML models so the first API request is fast.
    try:
        from app.ml.classifier import load_classifier

        load_classifier()
        logger.info("Classifier pre-warmed.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Classifier pre-warm skipped: %s", exc)
    try:
        from app.nlp.sentiment import _sklearn_sentiment

        _sklearn_sentiment()
        logger.info("Sklearn sentiment pre-warmed.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Sentiment pre-warm skipped: %s", exc)

    # Pre-warm lightweight TF-IDF RAG index (< 5 MB RAM) so policy queries are instant.
    # Heavy spaCy / ChromaDB stay off on low-RAM hosts unless explicitly enabled.
    def _background_warm() -> None:
        if settings.use_spacy:
            try:
                from app.nlp.extractor import _load_spacy

                _load_spacy()
                logger.info("spaCy pre-warmed.")
            except Exception as exc:  # noqa: BLE001
                logger.warning("spaCy pre-warm skipped: %s", exc)
        if settings.rag_backend.lower() == "tfidf":
            try:
                from app.rag.pipeline import query_rag

                query_rag("refund policy", top_k=2)
                logger.info("TF-IDF RAG index pre-warmed.")
            except Exception as exc:  # noqa: BLE001
                logger.warning("RAG pre-warm skipped: %s", exc)

    threading.Thread(target=_background_warm, daemon=True).start()
    logger.info("API started.")
    yield


app = FastAPI(
    title="AI-Powered Customer Intelligence & Automation System",
    description=(
        "Production-style demo API combining classical ML classification, "
        "sklearn sentiment (optional transformer), rule-based priority, information extraction, "
        "grounded response generation, and RAG."
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in settings.cors_allowed_origins.split(",")
        if origin.strip()
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_response_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response


app.include_router(health.router, tags=["health"])
app.include_router(intelligence.router, tags=["intelligence"])
app.include_router(rag.router, tags=["rag"])
app.include_router(history.router, tags=["history"])


@app.exception_handler(Exception)
def unhandled_exception(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
