from datetime import date

import pandas as pd
import pytest
from sqlalchemy import func, select, text

from app.etl.clean import QualityReport, clean_payments, clean_subscriptions, clean_usage_events
from app.etl.features import build_features, next_renewal
from app.etl.pipeline import run_pipeline
from app.models import Customer, CustomerFeatures, Payment, RetentionDraft, UsageEvent

IDS = pd.Series([1, 2])


def rows_with(report: QualityReport, problem: str) -> int:
    return sum(issue["rows"] for issue in report.issues if issue["problem"] == problem)


# --- Cleaning ---


def test_usage_cleaning_drops_each_kind_of_bad_row():
    raw = pd.DataFrame(
        [
            ["1", "1", "1", "login", "2026-12-01", "2"],  # good
            ["1", "1", "1", "login", "2026-12-01", "2"],  # duplicate
            ["2", "99", "1", "login", "2026-12-01", "2"],  # unknown customer
            ["3", "1", "1", "login", "2026-12-01", "-1"],  # negative quantity
            ["4", "1", "1", "login", "2030-01-01", "2"],  # in the future
            ["5", "1", "1", "login", "not a date", "2"],  # unreadable date
        ],
        columns=["event_id", "customer_id", "user_id", "event_type", "event_date", "quantity"],
    )
    report = QualityReport()
    clean = clean_usage_events(raw, IDS, date(2026, 12, 15), report)
    assert clean["event_id"].tolist() == [1]
    assert rows_with(report, "duplicate event_id") == 1
    assert rows_with(report, "unknown customer") == 1
    assert rows_with(report, "quantity outside 1-1000") == 1
    assert rows_with(report, "unknown type or future date") == 2


def test_missing_mrr_is_estimated_from_the_same_plan():
    raw = pd.DataFrame(
        [["1", "1", "growth", "10", "400", "12", "2025-01-01"], ["2", "2", "growth", "5", None, "12", "2025-01-01"]],
        columns=["subscription_id", "customer_id", "plan", "seats", "mrr", "term_months", "start_date"],
    )
    clean = clean_subscriptions(raw, IDS, QualityReport())
    assert clean["mrr"].tolist() == [400, 200]


def test_payments_with_unknown_status_are_dropped():
    raw = pd.DataFrame(
        [["1", "1", "2026-12-01", "paid", "50"], ["2", "1", "2026-12-01", "unknown", "50"]],
        columns=["payment_id", "customer_id", "payment_date", "status", "amount"],
    )
    assert clean_payments(raw, IDS, QualityReport())["payment_id"].tolist() == [1]


# --- Feature building ---


@pytest.fixture
def tiny_tables() -> dict[str, pd.DataFrame]:
    """One customer with hand-written events, so the right answers can be calculated by hand."""

    def frame(columns, rows, dates):
        df = pd.DataFrame(rows, columns=columns)
        return df.assign(**{column: pd.to_datetime(df[column]) for column in dates})

    return {
        "customers": frame(["customer_id", "signup_date", "churn_date"], [[1, "2025-06-15", None]],
                           ["signup_date", "churn_date"]),
        "subscriptions": frame(["customer_id", "seats", "term_months", "start_date"], [[1, 4, 12, "2025-06-15"]],
                               ["start_date"]),
        "usage_events": frame(
            ["customer_id", "user_id", "event_type", "event_date", "quantity"],
            [
                [1, 1, "login", "2026-09-28", 3],  # last 7 days
                [1, 2, "login", "2026-09-10", 2],  # last 30 days
                [1, 1, "report_created", "2026-09-10", 10],
                [1, 1, "login", "2026-08-15", 10],  # the 30 days before
                [1, 3, "login", "2026-10-01", 50],  # on the snapshot date = the future
            ],
            ["event_date"],
        ),
        "support_tickets": frame(
            ["customer_id", "sentiment", "created_at", "resolved_at"],
            [
                [1, "negative", "2026-09-01 08:00", "2026-09-02 08:00"],  # resolved after 24 hours
                [1, "neutral", "2026-09-29 08:00", "2026-10-05 08:00"],  # still open on the snapshot date
                [1, "negative", "2026-10-03 08:00", None],  # the future
            ],
            ["created_at", "resolved_at"],
        ),
        "payments": frame(
            ["customer_id", "payment_date", "status"],
            [[1, "2026-09-05", "failed"], [1, "2026-05-01", "failed"], [1, "2026-10-02", "failed"]],
            ["payment_date"],
        ),
    }  # fmt: skip


def test_features_match_hand_calculated_values_and_ignore_the_future(tiny_tables):
    row = build_features(tiny_tables, date(2026, 10, 1), as_of=date(2026, 12, 15)).iloc[0]
    assert row["logins_7d"] == 3
    assert row["logins_30d"] == 5
    assert row["login_change_pct"] == -50.0
    assert row["active_users_30d"] == 2
    assert row["seat_utilization"] == 0.5
    assert row["feature_usage_score"] == 22.5  # 1 of 5 features = 10, 5 actions per user of 20 = 12.5
    assert row["open_tickets"] == 1
    assert row["negative_tickets_90d"] == 1
    assert row["avg_resolution_hours"] == 24
    assert row["failed_payments_90d"] == 1
    assert row["days_to_renewal"] == (date(2027, 6, 15) - date(2026, 10, 1)).days


@pytest.mark.parametrize(("churn_date", "expected"), [(None, False), ("2026-10-20", True), ("2026-12-10", False)])
def test_label_is_churn_within_the_next_60_days(tiny_tables, churn_date, expected):
    tiny_tables["customers"]["churn_date"] = pd.to_datetime(pd.Series([churn_date]))
    features = build_features(tiny_tables, date(2026, 10, 1), as_of=date(2026, 12, 15))
    assert features["churned_next_60d"].tolist() == [expected]


def test_label_is_empty_when_the_outcome_is_not_known_yet(tiny_tables):
    features = build_features(tiny_tables, date(2026, 12, 15), as_of=date(2026, 12, 15))
    assert features["churned_next_60d"].tolist() == [None]


@pytest.mark.parametrize(
    ("start", "term", "today", "expected"),
    [
        ("2025-06-15", 12, "2026-10-01", "2027-06-15"),
        ("2026-08-20", 3, "2026-10-01", "2026-11-20"),
        ("2025-10-01", 12, "2026-10-01", "2026-10-01"),  # renews today
        ("2026-09-01", 12, "2026-10-01", "2027-09-01"),  # first term is not over yet
    ],
)
def test_next_renewal(start, term, today, expected):
    assert next_renewal(pd.Timestamp(start), term, pd.Timestamp(today)) == pd.Timestamp(expected)


# --- The whole pipeline ---


def test_report_counts_real_problems(etl_report):
    assert rows_with(etl_report, "duplicate event_id") > 0
    assert rows_with(etl_report, "missing mrr") > 0
    assert "DATA QUALITY REPORT" in str(etl_report)


def test_pipeline_is_idempotent_and_keeps_drafts(session):
    from app.ml.train import train
    from app.services.drafts import create_draft

    draft_id = create_draft(session, 1, "check_in_call").id

    def snapshot() -> list:
        session.rollback()
        checksum = "SELECT md5(string_agg(t::text, '|' ORDER BY customer_id, snapshot_date)) FROM customer_features t"
        counts = [session.scalar(select(func.count()).select_from(m)) for m in (Customer, UsageEvent, Payment)]
        return [*counts, session.scalar(text(checksum))]

    before = snapshot()
    session.rollback()  # release locks before the pipeline runs in its own transaction
    run_pipeline()
    assert snapshot() == before
    assert session.get(RetentionDraft, draft_id) is not None

    session.rollback()
    train()  # the pipeline cleared the predictions; restore them for the other tests


def test_current_snapshot_contains_only_active_customers(session):
    latest = select(func.max(CustomerFeatures.snapshot_date)).scalar_subquery()
    churned = session.scalar(
        select(func.count())
        .select_from(CustomerFeatures)
        .join(Customer)
        .where(CustomerFeatures.snapshot_date == latest, Customer.churned)
    )
    assert churned == 0
