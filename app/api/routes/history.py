from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.database import crud

router = APIRouter()


@router.get("/history")
def history(limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)) -> dict:
    rows = crud.list_history(db, limit=limit)
    summary = crud.analytics_summary(db)
    return {
        "summary": summary,
        "items": [
            {
                "id": row.id,
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "message": row.message,
                "category": row.category,
                "category_confidence": row.category_confidence,
                "sentiment": row.sentiment,
                "sentiment_score": row.sentiment_score,
                "priority": row.priority,
                "response_text": row.response_text,
                "rag_answer": row.rag_answer,
                "endpoint": row.endpoint,
            }
            for row in rows
        ],
    }
