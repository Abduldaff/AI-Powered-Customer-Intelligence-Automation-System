from __future__ import annotations

import re
from typing import Any


DEMO_CUSTOMERS: list[dict[str, Any]] = [
    {
        "customer_name": "Alex Chen",
        "customer_id": "CUST-1001",
        "order_id": "ORD-77821",
        "product_name": "NovaHome Hub",
        "contact_email": "alex.chen@example.com",
        "contact_phone": "+1-415-555-0101",
        "purchase_date": "2026-12-20",
        "segment": "Retail",
        "lifetime_value": "$842.50",
        "account_status": "Active",
    },
    {
        "customer_name": "Priya Sharma",
        "customer_id": "CUST-4421",
        "order_id": "ORD-998877",
        "product_name": "AuraPulse Headphones",
        "contact_email": "priya.sharma@example.com",
        "contact_phone": "+1-415-555-0102",
        "purchase_date": "2026-12-22",
        "segment": "Premium",
        "lifetime_value": "$1,240.00",
        "account_status": "Active",
    },
    {
        "customer_name": "Rahul Mehta",
        "customer_id": "CUST-5502",
        "order_id": "ORD-442891",
        "product_name": "LumenCharge Power Bank",
        "contact_email": "rahul.mehta@example.com",
        "contact_phone": "+1-646-555-0103",
        "purchase_date": "2026-12-18",
        "segment": "Retail",
        "lifetime_value": "$365.75",
        "account_status": "Active",
    },
]


def find_customer_context(text: str, extracted: dict[str, Any]) -> dict[str, Any] | None:
    lowered = (text or "").lower()
    for profile in DEMO_CUSTOMERS:
        identifiers = (
            profile["customer_name"].lower(),
            profile["customer_id"].lower(),
            profile["order_id"].lower(),
            profile["contact_email"].lower(),
        )
        if any(identifier in lowered for identifier in identifiers):
            return dict(profile)

    for profile in DEMO_CUSTOMERS:
        if extracted.get("customer_name") and re.search(
            re.escape(profile["customer_name"]),
            extracted["customer_name"],
            re.IGNORECASE,
        ):
            return dict(profile)
    return None
