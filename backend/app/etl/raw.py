"""Step 1: load the CSV files into raw_* tables without changing anything.

Every raw column is text. This way even broken values can be loaded, and we can look at them with SQL.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import Connection, text

from app.errors import NotReadyError

TABLE_NAMES = ["customers", "subscriptions", "usage_events", "support_tickets", "payments"]


def read_as_of_date(raw_dir: Path) -> date:
    """The dataset has its own "today". All features are calculated relative to it."""
    metadata_file = raw_dir / "metadata.json"
    if not metadata_file.exists():
        raise NotReadyError(f"No raw data in {raw_dir}. Run `make data` first.")
    metadata = json.loads(metadata_file.read_text())
    return date.fromisoformat(metadata["as_of"])


def load_raw_tables(connection: Connection, raw_dir: Path) -> None:
    for name in TABLE_NAMES:
        # dtype=str: pandas must not guess types here, because cleaning is a separate step.
        df = pd.read_csv(raw_dir / f"{name}.csv", dtype=str)
        # "replace" creates the table again, so running this twice does not add the rows twice.
        df.to_sql(f"raw_{name}", connection, if_exists="replace", index=False)


def read_raw_tables(connection: Connection) -> dict[str, pd.DataFrame]:
    tables = {}
    for name in TABLE_NAMES:
        tables[name] = pd.read_sql(text(f"SELECT * FROM raw_{name}"), connection)
    return tables
