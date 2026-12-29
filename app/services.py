from __future__ import annotations

from app.llm.response_generator import generate_response
from app.ml.classifier import classify_message
from app.nlp.extractor import extract_entities
from app.nlp.priority import detect_priority
from app.nlp.sentiment import analyze_sentiment
from app.rag.pipeline import query_rag
from app.customer_profiles import find_customer_context


def run_analysis(message: str, *, generate: bool = True) -> dict:
    classification = classify_message(message)
    sentiment = analyze_sentiment(message)
    priority = detect_priority(
        message,
        sentiment["label"],
        sentiment["score"],
        classification["category"],
    )
    extraction = extract_entities(message)
    entities = extraction.to_public_dict()
    profile = find_customer_context(message, entities)
    if profile:
        for field in (
            "customer_name",
            "customer_id",
            "order_id",
            "product_name",
            "purchase_date",
            "contact_email",
            "contact_phone",
        ):
            if profile.get(field):
                entities[field] = profile[field]
    response = None
    if generate:
        rag_contexts: list[dict] = []
        lowered = message.lower()
        if any(
            term in lowered
            for term in (
                "refund",
                "return",
                "cancel",
                "deliver",
                "late",
                "payment",
                "charged",
                "deduct",
                "card",
                "warranty",
            )
        ):
            rag_result = query_rag(message, top_k=3)
            rag_contexts = rag_result["contexts"]
        response = generate_response(
            message=message,
            category=classification["category"],
            confidence=classification["confidence"],
            sentiment=sentiment["label"],
            sentiment_score=sentiment["score"],
            priority=priority.priority,
            priority_explanation=priority.explanation,
            entities=entities,
            contexts=rag_contexts,
        )
    return {
        "message": message,
        "classification": classification,
        "sentiment": sentiment,
        "priority": {
            "priority": priority.priority,
            "score": priority.score,
            "explanation": priority.explanation,
            "signals": priority.signals,
        },
        "extraction": entities,
        "response": response,
        "customer_profile": profile,
    }
