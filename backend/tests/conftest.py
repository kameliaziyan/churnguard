"""Test setup: a separate database with a small dataset, built once with the real pipeline."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from sqlalchemy import create_engine, make_url, text

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "data" / "generator"))

from app.config import get_settings  # noqa: E402

# Environment variables win over .env, so tests never touch your data and never call OpenAI.
WORK_DIR = Path(tempfile.mkdtemp(prefix="churnguard-tests-"))
TEST_URL = make_url(get_settings().test_database_url)
os.environ["DATABASE_URL"] = TEST_URL.render_as_string(hide_password=False)
os.environ["LLM_MODE"] = "mock"
os.environ["RAW_DATA_DIR"] = str(WORK_DIR / "raw")
os.environ["ARTIFACTS_DIR"] = str(WORK_DIR / "artifacts")
get_settings.cache_clear()

TEST_CUSTOMERS = 150


def recreate_test_database() -> None:
    if not TEST_URL.database.endswith("_test"):
        raise RuntimeError("TEST_DATABASE_URL must end with '_test', because that database is deleted.")
    admin = create_engine(TEST_URL.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'DROP DATABASE IF EXISTS "{TEST_URL.database}" WITH (FORCE)'))
        connection.execute(text(f'CREATE DATABASE "{TEST_URL.database}"'))
    admin.dispose()


@pytest.fixture(scope="session")
def raw_tables():
    import generate

    return generate.generate(count=TEST_CUSTOMERS, seed=7)


@pytest.fixture(scope="session")
def etl_report(raw_tables):
    """Fresh database -> raw CSV files -> ETL."""
    import generate

    from app.etl.pipeline import run_pipeline

    recreate_test_database()
    generate.write_csv(raw_tables, get_settings().raw_data_dir, seed=7)
    return run_pipeline()


@pytest.fixture(scope="session")
def training_info(etl_report):
    from app.ml.train import train

    return train()


@pytest.fixture(scope="session")
def ready_app(training_info):
    """Everything is in place: data, features, model, predictions and knowledge base."""
    from app.rag.index import build_index

    build_index()


@pytest.fixture
def session(ready_app):
    from sqlalchemy.orm import Session

    from app.db import get_engine

    with Session(get_engine()) as session:
        yield session


@pytest.fixture(scope="session")
def client(ready_app):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def churned_customer_id(session) -> int:
    from sqlalchemy import select

    from app.models import Customer

    return session.scalar(select(Customer.id).where(Customer.churned).limit(1))
