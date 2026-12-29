from __future__ import annotations

from typing import Any

import httpx
from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a professional customer-support specialist for a demonstration retail company.
Write a concise, empathetic reply grounded only in the provided analysis.
Rules:
- Do not invent refunds, delivery dates, compensation, or policy exceptions.
- If a fact is missing, say you will check it rather than guessing.
- Match tone to sentiment and priority without being dramatic.
- Do not claim to have completed an action unless the analysis says it was done.
- Keep the reply under 180 words.
"""

HUMAN_TEMPLATE = """Customer message:
{message}

Analysis:
- Category: {category} (confidence {confidence:.2f})
- Sentiment: {sentiment} (score {sentiment_score:.2f})
- Priority: {priority}
- Priority explanation: {priority_explanation}
- Extracted entities: {entities}
- Retrieved policy context: {contexts}

Write the customer-facing reply only.
"""


RESPONSE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", HUMAN_TEMPLATE)]
)


def _template_reply(payload: dict[str, Any]) -> str:
    entities = payload["entities"]
    message = payload["message"].lower()
    name = entities.get("customer_name")
    greeting = f"Hello {name}," if name else "Hello,"
    order = entities.get("order_id")
    contexts = payload.get("contexts") or []

    source_text = " ".join(
        str(context.get("text", "")) for context in contexts
    )
    source_text = " ".join(source_text.replace("\n", " ").split())

    if (
        "locked" in message
        or "cannot log" in message
        or "can't log" in message
        or "login" in message
        or "password" in message
        or "reset" in message
        or "access" in message
    ):
        customer_id = entities.get("customer_id")
        account_bit = (
            f" The profile identified for account {customer_id} is being checked."
            if customer_id
            else " Please share the customer ID or account email so the account can be located securely."
        )
        if "locked" in message:
            first_answer = (
                "It appears the account may be temporarily locked or restricted."
                f"{account_bit}"
            )
        elif "reset" in message or "password" in message:
            first_answer = (
                "Use the password-reset option from the sign-in page and complete verification "
                "from the registered email address."
                f"{account_bit}"
            )
        else:
            first_answer = (
                "I understand you are having trouble accessing the account."
                f"{account_bit}"
            )
    elif (
        "update" in message
        or "change" in message
        or "email address" in message
        or "phone number" in message
    ):
        first_answer = (
            "You can update your account contact details from Account Settings after signing in. "
            "For verification, use the registered email and do not send passwords or security codes."
        )
    elif "how many days" in message or "refund window" in message:
        if "14 days" in source_text:
            first_answer = (
                "According to the demo refund policy, unused items in their original "
                "packaging may be returned within 14 days from delivery."
            )
        else:
            first_answer = (
                "I found policy information, but it does not clearly state the refund window."
            )
    elif "delivery" in message or "card delivery" in message or "how long" in message:
        if "3 to 5 business days" in source_text:
            first_answer = (
                "According to the demo delivery policy, standard delivery is "
                "3 to 5 business days after dispatch."
            )
        else:
            first_answer = (
                "I found delivery information, but there is no confirmed delivery time "
                "in the retrieved policy text."
            )
    elif "cancel" in message or "cancellation" in message:
        if "not been dispatched" in source_text:
            first_answer = (
                "According to the demo cancellation policy, an order can be cancelled "
                "in full while it has not been dispatched."
            )
        else:
            first_answer = (
                "I have received your cancellation request and will need the order status "
                "checked before confirming eligibility."
            )
    elif "double" in message or "twice" in message or "deducted" in message or "charged" in message:
        if "duplicate charges" in source_text:
            first_answer = (
                "Duplicate charges should be reported with the payment amount, date, "
                "and order ID. I will keep the transaction details linked to this case."
            )
        else:
            first_answer = (
                "I understand there may be a payment discrepancy. The charge should be "
                "checked rather than automatically refunded."
            )
    elif "late" in message or "not received" in message or "never arrived" in message:
        if "24 hours" in source_text:
            first_answer = (
                "Check the tracking status first. If delivery has been marked delivered "
                "but the parcel is missing, the demo policy suggests waiting 24 hours "
                "and then contacting support with the order ID."
            )
        else:
            first_answer = (
                "I am sorry about the delivery problem. The tracking and dispatch status "
                "should be reviewed before any replacement or refund is confirmed."
            )
    elif "refund" in message:
        if "14 days" in source_text:
            first_answer = (
                "According to the demo refund policy, an unused item in its original "
                "packaging may qualify for a refund within 14 days from delivery."
            )
        else:
            first_answer = (
                "I have logged your refund request. Eligibility needs to be confirmed "
                "before any refund is promised."
            )
    else:
        first_answer = (
            f"I understand this is related to {payload['category'].lower()}. "
            "I have captured the details you supplied and will route the case for review."
        )

    details: list[str] = []
    if order:
        details.append(f"Your reference is order {order}")
    if entities.get("payment_amount"):
        details.append(f"the recorded amount is {entities['payment_amount']}")
    detail_text = ""
    if details:
        detail_text = " " + " and ".join(details) + "."

    missing: list[str] = []
    if "refund" in message or "cancel" in message:
        if not order:
            missing.append("the order ID")
    if "charged" in message or "payment" in message or "deducted" in message:
        if not entities.get("payment_amount"):
            missing.append("the payment amount")

    next_step = ""
    if missing:
        next_step = " To proceed promptly, please provide " + " and ".join(missing) + "."
    elif payload["priority"] in {"High", "Critical"}:
        next_step = " Because this is marked as an urgent case, please keep the channel open while a support specialist reviews it."

    sources = sorted(
        {str(context.get("source")) for context in contexts if context.get("source")}
    )
    source_line = ""
    if sources:
        source_line = "\n\nPolicy source: " + ", ".join(sources)

    return (
        f"{greeting}\n\n"
        f"{first_answer}{detail_text}\n\n"
        f"I have assessed this case as {payload['priority']} priority."
        f"{next_step}"
        f"{source_line}\n\n"
        "Kind regards,\nImpactVibes Customer Support"
    )


def _response_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    entities = payload["entities"]
    contexts = payload.get("contexts") or []
    missing: list[str] = []
    action_plan: list[str] = []

    if not entities.get("customer_name"):
        missing.append("Customer name")
    if not entities.get("customer_id"):
        missing.append("Customer ID")
    if not entities.get("order_id") and any(
        term in payload["message"].lower()
        for term in ("order", "refund", "delivery", "cancel", "package")
    ):
        missing.append("Order ID")
    if not entities.get("contact_email"):
        missing.append("Registered email")

    if payload["priority"] in {"High", "Critical"}:
        action_plan.append("Escalate for immediate human review")
    else:
        action_plan.append("Route to the relevant support queue")
    if entities.get("order_id"):
        action_plan.append(f"Verify order {entities['order_id']} and related transaction history")
    if entities.get("payment_amount"):
        action_plan.append(f"Reconcile payment amount {entities['payment_amount']}")
    if not action_plan:
        action_plan.append("Collect the missing information and continue resolution")

    policy_points = [
        {
            "source": str(context.get("source")),
            "excerpt": str(context.get("text", ""))[:220],
            "similarity": round(float(context.get("similarity", 0)), 3),
        }
        for context in contexts
    ]

    confidence_label = "High" if payload["confidence"] >= 0.75 else (
        "Moderate" if payload["confidence"] >= 0.45 else "Low"
    )
    return {
        "summary": (
            f"{payload['category']} request with {payload['sentiment']} sentiment "
            f"and {payload['priority']} priority."
        ),
        "model_confidence": {
            "category": round(float(payload["confidence"]), 3),
            "label": confidence_label,
        },
        "missing_information": missing,
        "action_plan": action_plan,
        "policy_points": policy_points,
        "grounding_status": "Policy evidence available" if policy_points else "No matching policy evidence",
        "human_review_required": payload["priority"] in {"High", "Critical"} or confidence_label == "Low",
    }


def generate_ollama_text(system_prompt: str, user_prompt: str) -> str:
    settings = get_settings()
    response = httpx.post(
        f"{settings.ollama_base_url.rstrip('/')}/api/chat",
        json={
            "model": settings.ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=settings.ollama_timeout_seconds,
    )
    response.raise_for_status()
    body = response.json()
    message = body.get("message") if isinstance(body, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama returned an empty response.")
    return content.strip()


def generate_response(
    message: str,
    category: str,
    confidence: float,
    sentiment: str,
    sentiment_score: float,
    priority: str,
    priority_explanation: str,
    entities: dict[str, Any],
    contexts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    payload = {
        "message": message,
        "category": category,
        "confidence": confidence,
        "sentiment": sentiment,
        "sentiment_score": sentiment_score,
        "priority": priority,
        "priority_explanation": priority_explanation,
        "entities": entities,
        "contexts": contexts or [],
    }
    prompt = RESPONSE_PROMPT
    rendered = prompt.format(**payload)
    static_response = _template_reply(payload)
    dynamic_response = None
    dynamic_error = None
    provider = "static_template"
    model = "grounded-template"

    if settings.llm_provider.lower() == "ollama":
        try:
            dynamic_response = generate_ollama_text(SYSTEM_PROMPT, rendered)
            provider = "ollama"
            model = settings.ollama_model
        except Exception as exc:
            dynamic_error = f"Ollama generation failed: {exc}"
            logger.warning("Ollama generation failed; using grounded template fallback: %s", exc)
    elif settings.llm_provider.lower() == "openai" and settings.openai_api_key:
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                api_key=settings.openai_api_key,
                model=settings.openai_model,
                temperature=0.2,
            )
            result = llm.invoke(prompt.format_messages(**payload))
            dynamic_response = result.content.strip()
            provider = "openai"
            model = settings.openai_model
        except Exception as exc:
            dynamic_error = f"OpenAI generation failed: {exc}"
            logger.warning("OpenAI generation failed; using grounded template fallback: %s", exc)
    elif settings.llm_provider.lower() == "openai":
        dynamic_error = "OpenAI is selected but OPENAI_API_KEY is not configured."
    elif settings.llm_provider.lower() not in {"static", "template"}:
        dynamic_error = f"Unsupported LLM_PROVIDER: {settings.llm_provider}"

    return {
        "response": dynamic_response or static_response,
        "static_response": static_response,
        "dynamic_response": dynamic_response,
        "dynamic_error": dynamic_error,
        "provider": provider,
        "model": model,
        "prompt": rendered,
        **_response_metadata(payload),
    }
