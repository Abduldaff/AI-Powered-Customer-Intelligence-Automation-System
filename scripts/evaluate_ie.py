"""Entity-level IE evaluation on a small synthetic gold set.

The gold file is synthetic demonstration data, not public dataset labels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.nlp.extractor import extract_entities

FIELDS = [
    "customer_name",
    "customer_id",
    "order_id",
    "product_name",
    "payment_amount",
    "purchase_date",
    "requested_action",
    "contact_email",
    "contact_phone",
]


GOLD = [
    {
        "text": "Hi, my name is Priya Sharma, customer ID CUST-4421. Order ORD-998877 for AuraPulse Headphones charged $129.00 on 2024-11-02. Please refund it. Email priya.sharma@example.com",
        "gold": {
            "customer_name": "Priya Sharma",
            "customer_id": "CUST-4421",
            "order_id": "ORD-998877",
            "product_name": "AuraPulse Headphones",
            "payment_amount": "$129.00",
            "purchase_date": "2024-11-02",
            "requested_action": "request refund",
            "contact_email": "priya.sharma@example.com",
            "contact_phone": None,
        },
    },
    {
        "text": "Account 8812, I need to cancel order AB12-33445. Call me at +1-415-555-0199.",
        "gold": {
            "customer_name": None,
            "customer_id": "8812",
            "order_id": "AB12-33445",
            "product_name": None,
            "payment_amount": None,
            "purchase_date": None,
            "requested_action": "cancel order",
            "contact_email": None,
            "contact_phone": "+1-415-555-0199",
        },
    },
    {
        "text": "Just saying thanks for the fast help yesterday.",
        "gold": {
            "customer_name": None,
            "customer_id": None,
            "order_id": None,
            "product_name": None,
            "payment_amount": None,
            "purchase_date": None,
            "requested_action": None,
            "contact_email": None,
            "contact_phone": None,
        },
    },
]


def norm(value: str | None) -> str | None:
    if value is None:
        return None
    return " ".join(str(value).lower().split())


def match(pred: str | None, gold: str | None) -> bool:
    if gold is None and pred is None:
        return True
    if gold is None or pred is None:
        return False
    g, p = norm(gold), norm(pred)
    return g == p or g in p or p in g


def main() -> None:
    tp = fp = fn = 0
    per_field = {f: {"tp": 0, "fp": 0, "fn": 0} for f in FIELDS}
    for row in GOLD:
        pred = extract_entities(row["text"]).to_public_dict()
        for field in FIELDS:
            g = row["gold"][field]
            p = pred.get(field)
            if g is None and p is None:
                continue
            if match(p, g) and g is not None:
                tp += 1
                per_field[field]["tp"] += 1
            elif g is not None and not match(p, g):
                fn += 1
                per_field[field]["fn"] += 1
                if p is not None:
                    fp += 1
                    per_field[field]["fp"] += 1
            elif g is None and p is not None:
                fp += 1
                per_field[field]["fp"] += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    payload = {
        "data_origin": "synthetic_gold_set",
        "n_examples": len(GOLD),
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
        "per_field": per_field,
    }
    out = ROOT / "evaluation" / "ie_metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    gold_path = ROOT / "data" / "synthetic" / "ie_gold.json"
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    gold_path.write_text(json.dumps(GOLD, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("entity_precision", "entity_recall", "entity_f1", "n_examples")}, indent=2))


if __name__ == "__main__":
    main()
