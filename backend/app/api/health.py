from fastapi import APIRouter
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.config import get_settings
from app.db import DbSession
from app.errors import NotReadyError

router = APIRouter(tags=["health"])


@router.get("/health")
def health(session: DbSession) -> dict:
    """Is the API up, can it reach the database, and which LLM mode is active?"""
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise NotReadyError("The database is not reachable. Is `docker compose up -d` running?") from exc

    llm_mode = "openai" if get_settings().use_openai else "mock"
    return {"status": "ok", "database": "ok", "llm_mode": llm_mode}
