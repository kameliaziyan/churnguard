"""Run the whole ETL with one command:  python -m app.etl.pipeline

CSV files -> raw_* tables -> clean tables -> customer_features

The pipeline is idempotent: running it twice gives the same result as running it once.
"""

from datetime import date

import pandas as pd
from sqlalchemy import Connection, delete, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_engine, init_db
from app.etl.clean import QualityReport, clean_all
from app.etl.features import build_features, snapshot_dates
from app.etl.raw import load_raw_tables, read_as_of_date, read_raw_tables
from app.models import ChurnPrediction, Customer


def run_pipeline() -> QualityReport:
    raw_dir = get_settings().raw_data_dir
    as_of = read_as_of_date(raw_dir)
    init_db()

    # begin() starts one transaction. If any step fails, everything is undone and the old data stays.
    with get_engine().begin() as connection:
        load_raw_tables(connection, raw_dir)
        raw = read_raw_tables(connection)
        clean, report = clean_all(raw, as_of)
        save_clean_tables(connection, clean)

        features = build_all_snapshots(clean, as_of)
        replace_rows(connection, "customer_features", features)
        report.row_counts["customer_features"] = (len(features), len(features))

        # Old predictions do not match the new features. `make train` creates new ones.
        connection.execute(delete(ChurnPrediction))
    return report


def build_all_snapshots(clean: dict[str, pd.DataFrame], as_of: date) -> pd.DataFrame:
    snapshots = []
    for snapshot in snapshot_dates(as_of):
        snapshots.append(build_features(clean, snapshot, as_of))
    return pd.concat(snapshots)


def save_clean_tables(connection: Connection, clean: dict[str, pd.DataFrame]) -> None:
    save_customers(connection, clean["customers"])
    # In the database, every table simply calls its own id column "id".
    replace_rows(connection, "subscriptions", clean["subscriptions"].rename(columns={"subscription_id": "id"}))
    replace_rows(connection, "usage_events", clean["usage_events"].rename(columns={"event_id": "id"}))
    replace_rows(connection, "support_tickets", clean["support_tickets"].rename(columns={"ticket_id": "id"}))
    replace_rows(connection, "payments", clean["payments"].rename(columns={"payment_id": "id"}))


def replace_rows(connection: Connection, table: str, df: pd.DataFrame) -> None:
    """Delete the old rows and insert the new ones. This is what makes the pipeline idempotent."""
    connection.execute(text(f"DELETE FROM {table}"))
    df.to_sql(table, connection, if_exists="append", index=False)


def save_customers(connection: Connection, customers: pd.DataFrame) -> None:
    """Update customers instead of deleting them all, because deleting would also delete their drafts."""
    with Session(connection) as session:
        customer_ids = customers["customer_id"].tolist()
        session.execute(delete(Customer).where(Customer.id.not_in(customer_ids)))

        for row in customers.itertuples():
            customer = Customer(
                id=row.customer_id,
                name=row.name,
                industry=row.industry,
                country=row.country,
                contact_name=row.contact_name,
                contact_email=row.contact_email,
                signup_date=row.signup_date.date(),
                churned=row.churned,
                churn_date=row.churn_date.date() if row.churned else None,
            )
            session.merge(customer)  # merge = update the row if the id exists, otherwise insert it
        session.flush()  # send the SQL now; the transaction in run_pipeline() does the commit


if __name__ == "__main__":
    print(run_pipeline())
    print("\nETL finished. Next step: make train")
