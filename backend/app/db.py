"""Database engine and sessions.

There are two kinds of session on purpose:
- `get_session` can write (API endpoints, pipelines, creating drafts).
- `read_only_session` cannot: PostgreSQL itself rejects any write. Agent tools use this one.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session

from app.config import get_settings


class Base(DeclarativeBase):
    pass


@lru_cache  # create the engine only once, because it manages the pool of connections
def get_engine() -> Engine:
    return create_engine(get_settings().database_url, pool_pre_ping=True)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request."""
    with Session(get_engine()) as session:
        yield session


# Endpoints write `session: DbSession`, and FastAPI calls get_session() for them.
DbSession = Annotated[Session, Depends(get_session)]


@contextmanager  # lets us write: with read_only_session() as session
def read_only_session() -> Iterator[Session]:
    with Session(get_engine()) as session:
        session.execute(text("SET TRANSACTION READ ONLY"))
        yield session


def init_db() -> None:
    """Create the pgvector extension and any missing tables. Safe to run many times."""
    from app import models  # noqa: F401  (importing registers the tables on Base)

    with get_engine().begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(get_engine())
