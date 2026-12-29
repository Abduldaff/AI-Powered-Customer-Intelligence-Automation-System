from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from pydantic import BaseModel, Field

from app.utils.logging import get_logger

logger = get_logger(__name__)

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}")
ORDER_RE = re.compile(
    r"\b(?:order|purchase|ord)(?:\s*(?:id|number|#))?\s*[:#-]?\s*([A-Z0-9-]*\d[A-Z0-9-]{3,19})\b",
    re.IGNORECASE,
)
CUSTOMER_ID_RE = re.compile(
    r"\b(?:customer|cust|account|acct)(?:\s*(?:id|number|#))?\s*[:#-]?\s*([A-Z0-9-]*\d[A-Z0-9-]*)\b",
    re.IGNORECASE,
)
AMOUNT_RE = re.compile(r"(?:\$|usd\s*)(\d{1,3}(?:,\d{3})*(?:\.\d{2})?|\d+(?:\.\d{2})?)", re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4}|"
    r"(?:five|four|three|two|one|\d+)\s+(?:minutes?|hours?|days?|weeks?|months?)"
    r"(?:\s+(?:ago|late|since))?\b)",
    re.IGNORECASE,
)
NAME_RE = re.compile(
    r"\b(?:my name is|i am|i'm|this is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
)
PRODUCT_RE = re.compile(
    r"\b(?:product|item|device|plan)\s*[:#-]?\s*([A-Za-z0-9][A-Za-z0-9 \-]{2,40})",
    re.IGNORECASE,
)
ACTION_HINTS = (
    ("refund", "request refund"),
    ("cancel", "cancel order"),
    ("replace", "request replacement"),
    ("return", "return item"),
    ("track", "track order"),
    ("update", "update account details"),
    ("reset", "reset access"),
)


class ExtractedEntities(BaseModel):
    customer_name: str | None = None
    customer_id: str | None = None
    order_id: str | None = None
    product_name: str | None = None
    payment_amount: str | None = None
    purchase_date: str | None = None
    issue_description: str | None = None
    requested_action: str | None = None
    contact_email: str | None = None
    contact_phone: str | None = None
    extraction_method: str = "regex+spacy"
    notes: list[str] = Field(default_factory=list)

    def to_public_dict(self) -> dict[str, Any]:
        data = self.model_dump()
        data.pop("extraction_method", None)
        data.pop("notes", None)
        return data


@lru_cache(maxsize=1)
def _load_spacy():
    from app.config import get_settings

    if not getattr(get_settings(), "use_spacy", False):
        return None
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception as exc:  # noqa: BLE001
        logger.warning("spaCy model unavailable (%s); using regex only.", exc)
        return None


def extract_entities(text: str) -> ExtractedEntities:
    raw = text or ""
    notes: list[str] = []
    email = EMAIL_RE.search(raw)
    phone = PHONE_RE.search(raw)
    order = ORDER_RE.search(raw)
    customer_id = CUSTOMER_ID_RE.search(raw)
    amount = AMOUNT_RE.search(raw)
    date = DATE_RE.search(raw)
    name = NAME_RE.search(raw)
    product = PRODUCT_RE.search(raw)

    requested_action = None
    lowered = raw.lower()
    for keyword, action in ACTION_HINTS:
        if keyword in lowered:
            requested_action = action
            break

    issue = raw.strip()[:280] if raw.strip() else None

    nlp = _load_spacy()
    if nlp is not None and raw.strip():
        doc = nlp(raw[:5000])
        if name is None:
            people = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
            if people:
                name_value = people[0]
                notes.append("customer_name_from_spacy")
            else:
                name_value = None
        else:
            name_value = name.group(1)
        if product is None:
            products = [ent.text for ent in doc.ents if ent.label_ in {"PRODUCT", "ORG"}]
            product_value = products[0] if products else None
        else:
            product_value = product.group(1).strip(" .,:;")
        money = [ent.text for ent in doc.ents if ent.label_ == "MONEY"]
        ignored_ids = {
            v.lower()
            for v in (
                customer_id.group(1) if customer_id else None,
                order.group(1) if order else None,
            )
            if v
        }
        generic_relative_dates = {"today", "yesterday", "tomorrow", "tonight", "now"}
        dates = [
            ent.text
            for ent in doc.ents
            if ent.label_ == "DATE"
            and ent.text.strip().lower() not in generic_relative_dates
            and ent.text.strip().lower() not in ignored_ids
            and not (ent.text.strip().isdigit() and len(ent.text.strip()) <= 4)
        ]
        amount_value = f"${amount.group(1)}" if amount else (money[0] if money else None)
        date_value = date.group(0) if date else (dates[0] if dates else None)
    else:
        name_value = name.group(1) if name else None
        product_value = product.group(1).strip(" .,:;") if product else None
        amount_value = f"${amount.group(1)}" if amount else None
        date_value = date.group(0) if date else None
        notes.append("spacy_unavailable_regex_only")

    return ExtractedEntities(
        customer_name=name_value,
        customer_id=customer_id.group(1) if customer_id else None,
        order_id=order.group(1) if order else None,
        product_name=product_value,
        payment_amount=amount_value,
        purchase_date=date_value,
        issue_description=issue,
        requested_action=requested_action,
        contact_email=email.group(0) if email else None,
        contact_phone=phone.group(0) if phone else None,
        extraction_method="regex+spacy" if nlp is not None else "regex",
        notes=notes,
    )
