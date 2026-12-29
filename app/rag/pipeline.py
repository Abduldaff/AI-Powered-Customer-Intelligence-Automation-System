from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from pypdf import PdfReader

from app.config import ROOT_DIR, get_settings
from app.llm.response_generator import generate_ollama_text
from app.utils.logging import get_logger

logger = get_logger(__name__)

RAG_SYSTEM_PROMPT = (
    "Answer using only the provided knowledge-base excerpts. "
    "If the excerpts do not contain the answer, say you do not have that policy "
    "in the knowledge base. Never invent policy. Cite source filenames."
)
RAG_USER_TEMPLATE = "Question: {question}\n\nExcerpts:\n{context}\n\nAnswer:"

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", RAG_USER_TEMPLATE),
    ]
)


_chroma_client_instance: Any | None = None
_collection_instance: Any | None = None
_kb_checked: bool = False
_rag_cache: dict[tuple[str, int], dict[str, Any]] = {}


def _chroma_client():
    global _chroma_client_instance
    if _chroma_client_instance is None:
        import chromadb

        settings = get_settings()
        Path(settings.chroma_path).mkdir(parents=True, exist_ok=True)
        _chroma_client_instance = chromadb.PersistentClient(path=settings.chroma_path)
    return _chroma_client_instance


def get_collection():
    global _collection_instance
    if _collection_instance is None:
        client = _chroma_client()
        _collection_instance = client.get_or_create_collection(
            name="customer_kb",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection_instance


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return [c for c in chunks if c.strip()]


def load_document_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


_embedder: Any | None = None


def embedder() -> Any:
    global _embedder
    if _embedder is None:
        settings = get_settings()
        if settings.embedding_model == "all-MiniLM-L6-v2":
            from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import (
                ONNXMiniLM_L6_V2,
            )

            _embedder = ONNXMiniLM_L6_V2()
        else:
            from sentence_transformers import SentenceTransformer

            _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def _encode(texts: list[str]) -> list[list[float]]:
    model = embedder()
    if hasattr(model, "encode"):
        return model.encode(texts, normalize_embeddings=True).tolist()
    return model(texts)


def ingest_path(path: Path) -> int:
    text = load_document_text(path)
    chunks = chunk_text(text)
    if not chunks:
        return 0
    vectors = _encode(chunks)
    collection = get_collection()
    ids = [f"{path.name}-{i}" for i in range(len(chunks))]
    metadatas = [{"source": path.name, "chunk": i} for i in range(len(chunks))]
    existing = collection.get(ids=ids)
    if existing and existing.get("ids"):
        collection.delete(ids=existing["ids"])
    collection.add(ids=ids, documents=chunks, embeddings=vectors, metadatas=metadatas)
    _rag_cache.clear()
    logger.info("Ingested %s chunks from %s", len(chunks), path.name)
    return len(chunks)


def ingest_knowledge_base() -> dict[str, int]:
    kb_dir = ROOT_DIR / "data" / "knowledge_base"
    counts: dict[str, int] = {}
    for path in sorted(kb_dir.glob("*")):
        if path.suffix.lower() in {".pdf", ".txt"}:
            counts[path.name] = ingest_path(path)
    return counts


def query_rag(question: str, top_k: int = 4) -> dict[str, Any]:
    global _kb_checked
    cache_key = (" ".join((question or "").lower().split()), int(top_k))
    cached = _rag_cache.get(cache_key)
    if cached is not None:
        return dict(cached)

    collection = get_collection()
    if not _kb_checked:
        if collection.count() == 0:
            ingest_knowledge_base()
        _kb_checked = True
    q_vec = _encode([question])
    result = collection.query(query_embeddings=q_vec, n_results=top_k)
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    contexts = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        similarity = 1.0 - float(dist) if dist is not None else 0.0
        contexts.append(
            {
                "text": doc,
                "source": (meta or {}).get("source"),
                "chunk": (meta or {}).get("chunk"),
                "similarity": similarity,
            }
        )

    context_block = "\n\n".join(
        f"[{c['source']} #{c['chunk']}]\n{c['text']}" for c in contexts
    ) or "NO_CONTEXT"
    settings = get_settings()
    static_answer = None
    if not contexts:
        static_answer = "I do not have matching policy documents in the knowledge base for that question."
    else:
        top = contexts[0]
        static_answer = (
            f"Based on {top['source']}: {top['text'][:700]}\n\n"
            "This answer is extracted from the knowledge base. "
            "I will not add policy terms that are not in the retrieved text."
        )

    dynamic_answer = None
    dynamic_error = None
    provider = "extractive"
    if contexts and settings.llm_provider.lower() == "ollama":
        try:
            dynamic_answer = generate_ollama_text(
                RAG_SYSTEM_PROMPT,
                RAG_USER_TEMPLATE.format(question=question, context=context_block),
            )
            provider = "ollama"
        except Exception as exc:
            dynamic_error = f"Ollama generation failed: {exc}"
            logger.warning("Ollama RAG generation failed; using extracted policy text: %s", exc)
    elif contexts and settings.llm_provider.lower() == "openai" and settings.openai_api_key:
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                api_key=settings.openai_api_key,
                model=settings.openai_model,
                temperature=0,
            )
            msg = llm.invoke(
                RAG_PROMPT.format_messages(question=question, context=context_block)
            )
            dynamic_answer = msg.content.strip()
            provider = "openai"
        except Exception as exc:
            dynamic_error = f"OpenAI generation failed: {exc}"
            logger.warning("OpenAI RAG generation failed; using extracted policy text: %s", exc)
    elif contexts and settings.llm_provider.lower() == "openai":
        dynamic_error = "OpenAI is selected but OPENAI_API_KEY is not configured."

    response_payload = {
        "answer": dynamic_answer or static_answer,
        "contexts": contexts,
        "sources": sorted({c["source"] for c in contexts if c.get("source")}),
        "provider": provider,
        "static_answer": static_answer,
        "dynamic_answer": dynamic_answer,
        "dynamic_error": dynamic_error,
    }
    if len(_rag_cache) >= 128:
        _rag_cache.clear()
    _rag_cache[cache_key] = response_payload
    return dict(response_payload)
