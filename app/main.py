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

app.include_router(health.router, tags=["health"])
app.include_router(intelligence.router, tags=["intelligence"])
app.include_router(rag.router, tags=["rag"])
app.include_router(history.router, tags=["history"])


@app.exception_handler(Exception)
def unhandled_exception(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
