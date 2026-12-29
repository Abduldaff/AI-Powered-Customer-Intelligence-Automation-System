from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.config import get_settings
from app.database import crud
from app.llm.response_generator import generate_ollama_text, generate_response
from app.ml.classifier import classify_message
from app.nlp.extractor import extract_entities
from app.nlp.priority import detect_priority
from app.nlp.sentiment import analyze_sentiment
from app.schemas import (
    AnalyzeIn,
    AnalyzeOut,
    ClassifyOut,
    ExtractOut,
    GenerateIn,
    GenerateOut,
    MessageIn,
    PriorityOut,
    SentimentOut,
    AssistantIn,
    AssistantOut,
)
from app.services import run_analysis
from app.rag.pipeline import query_rag
from app.utils.logging import get_logger

router = APIRouter()
logger = get_logger(__name__)


@router.post("/classify", response_model=ClassifyOut)
def classify(payload: MessageIn) -> ClassifyOut:
    try:
        return ClassifyOut(**classify_message(payload.message))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/sentiment", response_model=SentimentOut)
def sentiment(payload: MessageIn) -> SentimentOut:
    result = analyze_sentiment(payload.message)
    return SentimentOut(**result)


@router.post("/extract", response_model=ExtractOut)
def extract(payload: MessageIn) -> ExtractOut:
    return ExtractOut(**extract_entities(payload.message).to_public_dict())


@router.post("/generate-response", response_model=GenerateOut)
def generate(payload: GenerateIn) -> GenerateOut:
    classification = classify_message(payload.message) if not payload.category else None
    sentiment = analyze_sentiment(payload.message) if not payload.sentiment else None
    category = payload.category or classification["category"]
    confidence = classification["confidence"] if classification else 0.0
    sent_label = payload.sentiment or sentiment["label"]
    sent_score = sentiment["score"] if sentiment else 0.0
    entities = payload.entities or extract_entities(payload.message).to_public_dict()
    if payload.priority:
        priority = payload.priority
        explanation = "Provided by caller."
    else:
        detected = detect_priority(payload.message, sent_label, sent_score, category)
        priority = detected.priority
        explanation = detected.explanation
    result = generate_response(
        message=payload.message,
        category=category,
        confidence=confidence,
        sentiment=sent_label,
        sentiment_score=sent_score,
        priority=priority,
        priority_explanation=explanation,
        entities=entities,
    )
    return GenerateOut(**result)


@router.post("/analyze", response_model=AnalyzeOut)
def analyze(payload: AnalyzeIn, db: Session = Depends(get_db)) -> AnalyzeOut:
    try:
        result = run_analysis(payload.message, generate=payload.generate_response)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    record = crud.save_record(
        db,
        message=payload.message,
        category=result["classification"]["category"],
        category_confidence=result["classification"]["confidence"],
        sentiment=result["sentiment"]["label"],
        sentiment_score=result["sentiment"]["score"],
        priority=result["priority"]["priority"],
        extracted_json=result["extraction"],
        response_text=(result["response"] or {}).get("response") if result["response"] else None,
        endpoint="analyze",
    )
    result["record_id"] = record.id
    return AnalyzeOut(
        message=result["message"],
        classification=ClassifyOut(**result["classification"]),
        sentiment=SentimentOut(**result["sentiment"]),
        priority=PriorityOut(**result["priority"]),
        extraction=ExtractOut(**result["extraction"]),
        response=GenerateOut(**result["response"])
        if result["response"]
        else None,
        record_id=record.id,
        customer_profile=result.get("customer_profile"),
    )


@router.post("/assistant", response_model=AssistantOut)
def assistant(payload: AssistantIn, db: Session = Depends(get_db)) -> AssistantOut:
    lowered = payload.message.lower()
    if any(word in lowered for word in ("history", "overview", "analytics", "how many", "summary")):
        summary = crud.analytics_summary(db)
        total = summary["total"]
        top_category = max(summary["by_category"], key=summary["by_category"].get) if summary["by_category"] else "No data"
        static_answer = (
            f"The current workspace contains {total} analysed customer records. "
            f"The most frequent category is {top_category}. "
            f"Sentiment counts are {summary['by_sentiment']}, and priority counts are "
            f"{summary['by_priority']}."
        )
        dynamic_answer = None
        dynamic_error = None
        settings = get_settings()
        if settings.llm_provider.lower() == "ollama":
            try:
                dynamic_answer = generate_ollama_text(
                    "You are a customer-support analytics assistant. Rephrase the supplied "
                    "workspace facts as a concise, helpful answer. Preserve all counts and "
                    "category names exactly. Do not invent metrics or make recommendations "
                    "not supported by the supplied facts.",
                    f"User question: {payload.message}\n\nWorkspace facts: {static_answer}",
                )
            except Exception as exc:
                dynamic_error = f"Ollama generation failed: {exc}"
                logger.warning("Ollama analytics generation failed; using workspace facts: %s", exc)
        return AssistantOut(
            answer=dynamic_answer or static_answer,
            mode="analytics_assistant",
            static_answer=static_answer,
            dynamic_answer=dynamic_answer,
            dynamic_error=dynamic_error,
        )

    policy_question = (
        lowered.startswith(("how ", "what ", "can i ", "do i ", "is it "))
        and any(
            word in lowered
            for word in ("refund", "delivery", "cancel", "payment", "warranty", "policy", "card")
        )
    )
    if policy_question:
        rag = query_rag(payload.message, top_k=4)
        return AssistantOut(
            answer=rag["dynamic_answer"] or rag["answer"],
            mode="knowledge_assistant",
            sources=rag["sources"],
            static_answer=rag["static_answer"],
            dynamic_answer=rag["dynamic_answer"],
            dynamic_error=rag["dynamic_error"],
        )

    try:
        result = run_analysis(payload.message, generate=True)
        record = crud.save_record(
            db,
            message=payload.message,
            category=result["classification"]["category"],
            category_confidence=result["classification"]["confidence"],
            sentiment=result["sentiment"]["label"],
            sentiment_score=result["sentiment"]["score"],
            priority=result["priority"]["priority"],
            extracted_json=result["extraction"],
            response_text=(result["response"] or {}).get("response") if result["response"] else None,
            endpoint="assistant",
        )
        result["record_id"] = record.id
        response = result.get("response") or {}
        analysis = AnalyzeOut(
            message=result["message"],
            classification=ClassifyOut(**result["classification"]),
            sentiment=SentimentOut(**result["sentiment"]),
            priority=PriorityOut(**result["priority"]),
            extraction=ExtractOut(**result["extraction"]),
            response=GenerateOut(**result["response"]) if result["response"] else None,
            record_id=record.id,
            customer_profile=result.get("customer_profile"),
        )
        return AssistantOut(
            answer=response.get("dynamic_response") or response.get("response", "Analysis completed."),
            mode="customer_intelligence",
            sources=[response["provider"]] if response else [],
            analysis=analysis,
            static_answer=response.get("static_response"),
            dynamic_answer=response.get("dynamic_response"),
            dynamic_error=response.get("dynamic_error"),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
