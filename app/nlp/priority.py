from __future__ import annotations

from dataclasses import dataclass

CRITICAL_PATTERNS = (
    "fraud",
    "stolen",
    "unauthorized",
    "data breach",
    "hacked",
    "legal action",
    "attorney",
    "lawsuit",
    "identity theft",
    "compromised card",
    "police",
)
HIGH_PATTERNS = (
    "urgent",
    "asap",
    "immediately",
    "still waiting",
    "not received",
    "never arrived",
    "double charged",
    "charged twice",
    "can't access",
    "cannot access",
    "locked out",
    "cancelled without",
    "angry",
    "worst",
    "refund now",
)
MEDIUM_PATTERNS = (
    "refund",
    "cancel",
    "delay",
    "late",
    "issue",
    "problem",
    "not working",
    "failed",
    "wrong",
    "missing",
)


@dataclass
class PriorityResult:
    priority: str
    score: float
    explanation: str
    signals: list[str]


def detect_priority(
    text: str,
    sentiment_label: str,
    sentiment_score: float,
    category: str | None = None,
) -> PriorityResult:
    """Transparent rule engine. Negative sentiment is not automatically Critical."""
    lowered = (text or "").lower()
    signals: list[str] = []

    critical_hits = [p for p in CRITICAL_PATTERNS if p in lowered]
    high_hits = [p for p in HIGH_PATTERNS if p in lowered]
    medium_hits = [p for p in MEDIUM_PATTERNS if p in lowered]

    if critical_hits:
        signals.extend([f"critical_keyword:{h}" for h in critical_hits])
        return PriorityResult(
            priority="Critical",
            score=0.95,
            explanation=(
                "Critical because the message contains safety, fraud, or legal-risk "
                f"language ({', '.join(critical_hits)}). Sentiment={sentiment_label} "
                "is recorded but is not the sole reason."
            ),
            signals=signals,
        )

    if high_hits and sentiment_label == "negative":
        signals.extend([f"urgency_keyword:{h}" for h in high_hits])
        signals.append("negative_sentiment")
        return PriorityResult(
            priority="High",
            score=min(0.9, 0.6 + 0.3 * sentiment_score),
            explanation=(
                "High because urgency/service-failure language is present together "
                f"with negative sentiment (score={sentiment_score:.2f}). "
                "Negative sentiment alone would not have produced Critical."
            ),
            signals=signals,
        )

    if high_hits:
        signals.extend([f"urgency_keyword:{h}" for h in high_hits])
        return PriorityResult(
            priority="High",
            score=0.72,
            explanation=(
                "High because the customer used urgency or unresolved-wait language "
                f"({', '.join(high_hits)}), even though sentiment is {sentiment_label}."
            ),
            signals=signals,
        )

    if category == "Customer Complaints" and sentiment_label == "negative":
        signals.append("complaint_category")
        signals.append("negative_sentiment")
        return PriorityResult(
            priority="Medium",
            score=0.58,
            explanation=(
                "Medium because this is a complaint with negative sentiment, but "
                "no fraud/legal or explicit urgency markers were found."
            ),
            signals=signals,
        )

    if medium_hits:
        signals.extend([f"issue_keyword:{h}" for h in medium_hits[:3]])
        return PriorityResult(
            priority="Medium",
            score=0.5,
            explanation=(
                "Medium because the message describes an operational issue "
                f"({', '.join(medium_hits[:3])}) without critical-risk language."
            ),
            signals=signals,
        )

    if sentiment_label == "positive":
        return PriorityResult(
            priority="Low",
            score=0.25,
            explanation="Low because the tone is positive and no operational-risk keywords were found.",
            signals=["positive_sentiment"],
        )

    return PriorityResult(
        priority="Low",
        score=0.3,
        explanation=(
            f"Low default: sentiment={sentiment_label} with no urgency, complaint, "
            "or issue keywords. Priority is not inferred from missing labels."
        ),
        signals=["default_low"],
    )
