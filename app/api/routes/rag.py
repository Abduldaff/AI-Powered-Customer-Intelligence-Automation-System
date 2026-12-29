from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.config import ROOT_DIR
from app.database import crud
from app.rag.pipeline import ingest_path, query_rag
from app.schemas import RagQueryIn, RagQueryOut

router = APIRouter(prefix="/rag")
ALLOWED = {".pdf", ".txt"}


@router.post("/query", response_model=RagQueryOut)
def rag_query(payload: RagQueryIn, db: Session = Depends(get_db)) -> RagQueryOut:
    result = query_rag(payload.question, top_k=payload.top_k)
    crud.save_record(
        db,
        message=payload.question,
        rag_answer=result["answer"],
        endpoint="rag_query",
    )
    return RagQueryOut(**result)


@router.post("/upload")
async def rag_upload(file: UploadFile = File(...)) -> dict[str, str | int]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are accepted.")
    dest_dir = ROOT_DIR / "data" / "knowledge_base"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(file.filename).name
    content = await file.read()
    dest.write_bytes(content)
    chunks = ingest_path(dest)
    return {"filename": dest.name, "chunks": chunks, "status": "ingested"}
