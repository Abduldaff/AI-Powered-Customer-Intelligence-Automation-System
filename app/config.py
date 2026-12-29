from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_provider: str = "static"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""
    ollama_timeout_seconds: float = 120.0

    cors_allowed_origins: str = "*"
    database_url: str = f"sqlite:///{(ROOT_DIR / 'data' / 'app.db').as_posix()}"
    chroma_path: str = str(ROOT_DIR / "data" / "chroma")
    rag_backend: str = "tfidf"
    use_spacy: bool = False
    embedding_model: str = "all-MiniLM-L6-v2"
    sentiment_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    sentiment_backend: str = "sklearn"

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"

    classifier_path: Path = ROOT_DIR / "models" / "classifier.joblib"
    sentiment_sklearn_path: Path = ROOT_DIR / "models" / "sentiment_sklearn.joblib"


@lru_cache
def get_settings() -> Settings:
    return Settings()
