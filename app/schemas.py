from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class MessageIn(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


class AnalyzeIn(MessageIn):
    generate_response: bool = True


class ClassifyOut(BaseModel):
    category: str
    confidence: float
    probabilities: dict[str, float]
    model_name: str


class SentimentOut(BaseModel):
    label: str
    score: float
    scores: dict[str, float]
    model: str
    source: str


class PriorityOut(BaseModel):
    priority: str
    score: float
    explanation: str
    signals: list[str]


class ExtractOut(BaseModel):
    customer_name: str | None
    customer_id: str | None
    order_id: str | None
    product_name: str | None
    payment_amount: str | None
    purchase_date: str | None
    issue_description: str | None
    requested_action: str | None
    contact_email: str | None
    contact_phone: str | None


class GenerateIn(BaseModel):
    message: str
    category: str | None = None
    sentiment: str | None = None
    priority: str | None = None
    entities: dict[str, Any] | None = None


class GenerateOut(BaseModel):
    response: str
    provider: str
    model: str
    static_response: str | None = None
    dynamic_response: str | None = None
    dynamic_error: str | None = None
    summary: str | None = None
    model_confidence: dict[str, Any] | None = None
    missing_information: list[str] = Field(default_factory=list)
    action_plan: list[str] = Field(default_factory=list)
    policy_points: list[dict[str, Any]] = Field(default_factory=list)
    grounding_status: str | None = None
    human_review_required: bool = False


class RagQueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=4, ge=1, le=10)


class RagQueryOut(BaseModel):
    answer: str
    sources: list[str]
    contexts: list[dict[str, Any]]
    provider: str
    static_answer: str | None = None
    dynamic_answer: str | None = None
    dynamic_error: str | None = None


class AnalyzeOut(BaseModel):
    message: str
    classification: ClassifyOut
    sentiment: SentimentOut
    priority: PriorityOut
    extraction: ExtractOut
    response: GenerateOut | None = None
    record_id: int | None = None
    customer_profile: dict[str, Any] | None = None


class AssistantIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class AssistantOut(BaseModel):
    answer: str
    mode: str
    sources: list[str] = Field(default_factory=list)
    analysis: AnalyzeOut | None = None
    static_answer: str | None = None
    dynamic_answer: str | None = None
    dynamic_error: str | None = None
