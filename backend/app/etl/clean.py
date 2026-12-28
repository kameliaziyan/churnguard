"""Step 2: turn the raw text tables into clean tables with correct types.

Every function takes a raw table and returns a clean one. Each problem is counted in the
QualityReport, so no row is changed or removed silently.
"""

from datetime import date

import pandas as pd

EVENT_TYPES = ["login", "report_created", "dashboard_viewed", "integration_synced", "export_run", "automation_run"]


class QualityReport:
    """Collects all problems found while cleaning."""

    def __init__(self):
        self.issues = []
        self.row_counts = {}  # table name -> (raw rows, clean rows)

    def add(self, table: str, problem: str, rows: int, action: str) -> None:
        self.issues.append({"table": table, "problem": problem, "rows": int(rows), "action": action})

    def __str__(self) -> str:
        # In an f-string, :<17 means "fill up to 17 characters" and :>10 means "align right".
        lines = ["DATA QUALITY REPORT", f"{'table':<17}{'raw rows':>10}{'clean rows':>12}"]
        for table, (raw_rows, clean_rows) in self.row_counts.items():
            lines.append(f"{table:<17}{raw_rows:>10}{clean_rows:>12}")

        lines.append("")
        lines.append(f"{'table':<17}{'problem':<34}{'rows':>6}  action")
        for issue in self.issues:
            lines.append(f"{issue['table']:<17}{issue['problem']:<34}{issue['rows']:>6}  {issue['action']}")
        return "\n".join(lines)


# --- Small helpers ---


def keep_rows(df: pd.DataFrame, is_valid: pd.Series, report: QualityReport, table: str, problem: str) -> pd.DataFrame:
    """Keep only the valid rows and report how many were dropped. `is_valid` has True or False per row."""
    dropped_rows = len(df) - is_valid.sum()
    report.add(table, problem, dropped_rows, "dropped")
    return df[is_valid].copy()


def drop_duplicates(df: pd.DataFrame, id_column: str, report: QualityReport, table: str) -> pd.DataFrame:
    is_first = ~df.duplicated(subset=id_column)  # ~ means "not"
    return keep_rows(df, is_first, report, table, f"duplicate {id_column}")


def convert_to_numbers(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for column in columns:
        # "coerce": text that is not a number becomes a missing value instead of an error.
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def convert_to_dates(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for column in columns:
        df[column] = pd.to_datetime(df[column], errors="coerce", format="ISO8601")
    return df


# --- One function per table ---


def clean_customers(raw: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
    table = "customers"
    df = convert_to_numbers(raw, ["customer_id"])
    df = convert_to_dates(df, ["signup_date", "churn_date"])
    df = drop_duplicates(df, "customer_id", report, table)

    is_complete = df["customer_id"].notna() & df["name"].notna() & df["signup_date"].notna()
    df = keep_rows(df, is_complete, report, table, "missing id, name or signup date")

    report.add(table, "missing industry", df["industry"].isna().sum(), "set to 'Unknown'")
    df["industry"] = df["industry"].fillna("Unknown")

    tidy_country = df["country"].str.strip().str.title()
    changed_rows = (tidy_country != df["country"]).sum()
    report.add(table, "inconsistent country spelling", changed_rows, "normalised")
    df["country"] = tidy_country

    # The raw value is the text "True" or "False".
    df["churned"] = df["churned"].str.lower() == "true"
    return df


def clean_subscriptions(raw: pd.DataFrame, customer_ids: pd.Series, report: QualityReport) -> pd.DataFrame:
    table = "subscriptions"
    df = convert_to_numbers(raw, ["subscription_id", "customer_id", "seats", "mrr", "term_months"])
    df = convert_to_dates(df, ["start_date"])
    df = drop_duplicates(df, "customer_id", report, table)
    df = keep_rows(df, df["customer_id"].isin(customer_ids), report, table, "unknown customer")

    is_valid = df["seats"].between(1, 10_000) & df["term_months"].between(1, 60) & df["start_date"].notna()
    df = keep_rows(df, is_valid, report, table, "seats, term or start date invalid")
    return fill_missing_mrr(df, report)


def fill_missing_mrr(df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
    """Estimate a missing monthly price: usual price per seat on the same plan, times the seats."""
    report.add("subscriptions", "missing mrr", df["mrr"].isna().sum(), "estimated from plan and seats")
    price_per_seat = df["mrr"] / df["seats"]
    # The median ignores missing values, and one unusual contract does not change it much.
    median_price_by_plan = price_per_seat.groupby(df["plan"]).median()
    estimated_mrr = df["plan"].map(median_price_by_plan) * df["seats"]
    df["mrr"] = df["mrr"].fillna(estimated_mrr.round(2))
    return df


def clean_usage_events(raw: pd.DataFrame, customer_ids: pd.Series, as_of: date, report: QualityReport) -> pd.DataFrame:
    table = "usage_events"
    df = convert_to_numbers(raw, ["event_id", "customer_id", "user_id", "quantity"])
    df = convert_to_dates(df, ["event_date"])
    df = drop_duplicates(df, "event_id", report, table)
    df = keep_rows(df, df["customer_id"].isin(customer_ids), report, table, "unknown customer")
    df = keep_rows(df, df["quantity"].between(1, 1000), report, table, "quantity outside 1-1000")

    is_valid = df["event_type"].isin(EVENT_TYPES) & (df["event_date"] <= pd.Timestamp(as_of))
    return keep_rows(df, is_valid, report, table, "unknown type or future date")


def clean_support_tickets(raw: pd.DataFrame, customer_ids: pd.Series, report: QualityReport) -> pd.DataFrame:
    table = "support_tickets"
    df = convert_to_numbers(raw, ["ticket_id", "customer_id"])
    df = convert_to_dates(df, ["created_at", "resolved_at"])
    df = drop_duplicates(df, "ticket_id", report, table)

    is_valid = df["customer_id"].isin(customer_ids) & df["created_at"].notna()
    df = keep_rows(df, is_valid, report, table, "unknown customer or no created date")

    # No resolved date is fine: the ticket is still open.
    is_valid = df["resolved_at"].isna() | (df["resolved_at"] >= df["created_at"])
    df = keep_rows(df, is_valid, report, table, "resolved before it was created")

    report.add(table, "missing sentiment", df["sentiment"].isna().sum(), "set to 'neutral'")
    df["sentiment"] = df["sentiment"].fillna("neutral")
    return df


def clean_payments(raw: pd.DataFrame, customer_ids: pd.Series, report: QualityReport) -> pd.DataFrame:
    table = "payments"
    df = convert_to_numbers(raw, ["payment_id", "customer_id", "amount"])
    df = convert_to_dates(df, ["payment_date"])
    df = drop_duplicates(df, "payment_id", report, table)

    is_valid = df["customer_id"].isin(customer_ids) & df["payment_date"].notna()
    df = keep_rows(df, is_valid, report, table, "unknown customer or no date")

    is_valid = df["status"].isin(["paid", "failed"]) & (df["amount"] > 0)
    return keep_rows(df, is_valid, report, table, "unknown status or amount <= 0")


def clean_all(raw: dict[str, pd.DataFrame], as_of: date) -> tuple[dict[str, pd.DataFrame], QualityReport]:
    report = QualityReport()
    # Customers come first, because the other tables may only point to customers that exist.
    customers = clean_customers(raw["customers"], report)
    customer_ids = customers["customer_id"]

    clean = {
        "customers": customers,
        "subscriptions": clean_subscriptions(raw["subscriptions"], customer_ids, report),
        "usage_events": clean_usage_events(raw["usage_events"], customer_ids, as_of, report),
        "support_tickets": clean_support_tickets(raw["support_tickets"], customer_ids, report),
        "payments": clean_payments(raw["payments"], customer_ids, report),
    }
    for name in clean:
        report.row_counts[name] = (len(raw[name]), len(clean[name]))
    return clean, report
