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


@lru_cache  # one engine, because it holds the connection pool
def get_engine() -> Engine:
    return create_engine(get_settings().database_url, pool_pre_ping=True)


def get_session() -> Iterator[Session]:
    with Session(get_engine()) as session:
        yield session


DbSession = Annotated[Session, Depends(get_session)]


@contextmanager
def read_only_session() -> Iterator[Session]:
    with Session(get_engine()) as session:
        # PostgreSQL rejects every write here, so agent tools cannot change data
        session.execute(text("SET TRANSACTION READ ONLY"))
        yield session


def init_db() -> None:
    from app import models  # noqa: F401  (importing registers the tables on Base)

    with get_engine().begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(get_engine())
