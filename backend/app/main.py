"""FastAPI application. Run with: uvicorn app.main:app --reload"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import agent, customers, drafts, health
from app.api.schemas import ErrorResponse
from app.config import get_settings
from app.db import init_db
from app.errors import register_error_handlers


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    init_db()  # so that a fresh database gives clear "not ready" errors instead of missing tables
    yield


app = FastAPI(
    title="ChurnGuard API",
    version="1.0.0",
    lifespan=lifespan,
    # Shows our error format in /docs for every endpoint.
    responses={"4XX": {"model": ErrorResponse}, "5XX": {"model": ErrorResponse}},
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in get_settings().cors_origins.split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
register_error_handlers(app)
for module in (health, customers, agent, drafts):
    app.include_router(module.router)
