from __future__ import annotations

import json
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models import AnalysisRecord


def save_record(session: Session, **kwargs: Any) -> AnalysisRecord:
    extracted = kwargs.get("extracted_json")
    if isinstance(extracted, dict):
        kwargs["extracted_json"] = json.dumps(extracted)
    record = AnalysisRecord(**kwargs)
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def list_history(session: Session, limit: int = 50) -> list[AnalysisRecord]:
    stmt = select(AnalysisRecord).order_by(AnalysisRecord.created_at.desc()).limit(limit)
    return list(session.scalars(stmt))


def analytics_summary(session: Session) -> dict[str, Any]:
    total = session.scalar(select(func.count(AnalysisRecord.id))) or 0

    def counts(column) -> dict[str, int]:
        rows = session.execute(
            select(column, func.count(AnalysisRecord.id)).group_by(column)
        ).all()
        return {str(k): int(v) for k, v in rows if k is not None}

    return {
        "total": total,
        "by_category": counts(AnalysisRecord.category),
        "by_sentiment": counts(AnalysisRecord.sentiment),
        "by_priority": counts(AnalysisRecord.priority),
    }
