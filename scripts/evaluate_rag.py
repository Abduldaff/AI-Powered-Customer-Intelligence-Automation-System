"""Lightweight RAG checks: retrieval source correctness on demo questions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag.pipeline import ingest_knowledge_base, query_rag

CASES = [
    {
        "question": "How many days do I have to request a refund for unused items?",
        "expected_source": "refund_policy.pdf",
        "must_contain": "14",
    },
    {
        "question": "What is the standard delivery time after dispatch?",
        "expected_source": "delivery_policy.pdf",
        "must_contain": "3 to 5",
    },
    {
        "question": "Can I cancel an order after it has been dispatched?",
        "expected_source": "cancellation_policy.pdf",
        "must_contain": "return",
    },
    {
        "question": "What warranty does AuraPulse Headphones include?",
        "expected_source": "product_information.pdf",
        "must_contain": "1-year",
    },
]


def main() -> None:
    ingest_knowledge_base()
    rows = []
    for case in CASES:
        result = query_rag(case["question"], top_k=3)
        sources = result["sources"]
        source_ok = case["expected_source"] in sources
        faithful = case["must_contain"].lower() in result["answer"].lower()
        rows.append(
            {
                **case,
                "retrieved_sources": sources,
                "source_correct": source_ok,
                "answer_faithful_contains_expected": faithful,
                "answer_preview": result["answer"][:240],
            }
        )
    payload = {
        "n_cases": len(CASES),
        "source_correct_rate": sum(r["source_correct"] for r in rows) / len(rows),
        "faithfulness_keyword_rate": sum(r["answer_faithful_contains_expected"] for r in rows) / len(rows),
        "cases": rows,
        "note": "Keyword faithfulness is a conservative check, not an LLM-as-judge score.",
    }
    out = ROOT / "evaluation" / "rag_metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("source_correct_rate", "faithfulness_keyword_rate", "n_cases")}, indent=2))


if __name__ == "__main__":
    main()
