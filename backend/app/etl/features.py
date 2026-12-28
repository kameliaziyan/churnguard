"""Step 3: describe each customer with one row of numbers (features) per snapshot date.

A snapshot answers the question: "What did we know about this customer on that day?"

The most important rule is NO DATA LEAKAGE: a snapshot may only use events from before its date.
Otherwise the model learns from the future and looks better than it really is.
"""

from datetime import date, timedelta

import pandas as pd

LABEL_WINDOW_DAYS = 60  # we predict: "will this customer churn within the next 60 days?"
MIN_HISTORY_DAYS = 60  # needed to compare the last 30 days with the 30 days before
TRAINING_SNAPSHOTS = 4
FEATURE_EVENT_TYPES = 5  # number of event types that are not logins
MANY_ACTIONS_PER_USER = 20  # from here on, a customer gets full points for using features a lot


def snapshot_dates(as_of: date) -> list[date]:
    """Today (for scoring), then older dates whose outcome is already known (for training)."""
    dates = [as_of]
    for step in range(1, TRAINING_SNAPSHOTS + 1):
        dates.append(as_of - timedelta(days=LABEL_WINDOW_DAYS * step))
    return dates


def build_features(tables: dict[str, pd.DataFrame], snapshot: date, as_of: date) -> pd.DataFrame:
    """One row per customer who was active on the snapshot date."""
    today = pd.Timestamp(snapshot)
    customers = select_active_customers(tables["customers"], today)
    subscriptions = tables["subscriptions"].set_index("customer_id").loc[customers.index]

    # The index is the customer id. Each function below adds its own columns.
    features = pd.DataFrame(index=customers.index)
    features["snapshot_date"] = snapshot
    add_login_features(features, tables["usage_events"], subscriptions["seats"], today)
    add_feature_usage_score(features, tables["usage_events"], today)
    add_ticket_features(features, tables["support_tickets"], today)
    add_failed_payments(features, tables["payments"], today)
    add_days_to_renewal(features, subscriptions, today)
    add_label(features, customers["churn_date"], today, as_of)
    return features.reset_index()


# --- Small helpers ---


def is_in_last_days(dates: pd.Series, days: int, today: pd.Timestamp) -> pd.Series:
    """True for dates in the last `days` days. `dates < today` is what keeps the future out."""
    first_day = today - pd.Timedelta(days=days)
    return (dates >= first_day) & (dates < today)


def zero_if_missing(values: pd.Series, customer_ids: pd.Index) -> pd.Series:
    """groupby() skips customers without any rows. For counts and sums, they should get 0."""
    return values.reindex(customer_ids, fill_value=0)


def select_active_customers(customers: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    customers = customers.set_index("customer_id")
    has_not_left_yet = customers["churn_date"].isna() | (customers["churn_date"] >= today)
    has_enough_history = customers["signup_date"] <= today - pd.Timedelta(days=MIN_HISTORY_DAYS)
    return customers[has_not_left_yet & has_enough_history]


# --- Features, one function per topic ---


def add_login_features(features: pd.DataFrame, usage: pd.DataFrame, seats: pd.Series, today: pd.Timestamp) -> None:
    logins = usage[usage["event_type"] == "login"]
    logins_7d = logins[is_in_last_days(logins["event_date"], 7, today)]
    logins_30d = logins[is_in_last_days(logins["event_date"], 30, today)]
    logins_60d = logins[is_in_last_days(logins["event_date"], 60, today)]

    customer_ids = features.index
    features["logins_7d"] = zero_if_missing(logins_7d.groupby("customer_id")["quantity"].sum(), customer_ids)
    features["logins_30d"] = zero_if_missing(logins_30d.groupby("customer_id")["quantity"].sum(), customer_ids)
    total_60d = zero_if_missing(logins_60d.groupby("customer_id")["quantity"].sum(), customer_ids)

    # Compare the last 30 days with the 30 days before.
    logins_before = total_60d - features["logins_30d"]
    logins_before = logins_before.clip(lower=1)  # at least 1, so we never divide by zero
    change_pct = (features["logins_30d"] / logins_before - 1) * 100
    # At most +200%, because going from 1 to 30 logins would give a huge, meaningless number.
    features["login_change_pct"] = change_pct.clip(upper=200).round(1)

    active_users = logins_30d.groupby("customer_id")["user_id"].nunique()
    features["active_users_30d"] = zero_if_missing(active_users, customer_ids)
    features["seat_utilization"] = (features["active_users_30d"] / seats).round(3)


def add_feature_usage_score(features: pd.DataFrame, usage: pd.DataFrame, today: pd.Timestamp) -> None:
    """Score from 0 to 100: up to 50 points for HOW MANY features are used, up to 50 for HOW MUCH."""
    is_recent_action = (usage["event_type"] != "login") & is_in_last_days(usage["event_date"], 30, today)
    actions = usage[is_recent_action].groupby("customer_id")

    used_features = zero_if_missing(actions["event_type"].nunique(), features.index)
    total_actions = zero_if_missing(actions["quantity"].sum(), features.index)
    active_users = features["active_users_30d"].clip(lower=1)  # never divide by zero

    how_many = used_features / FEATURE_EVENT_TYPES
    how_much = (total_actions / active_users / MANY_ACTIONS_PER_USER).clip(upper=1)
    features["feature_usage_score"] = ((how_many + how_much) * 50).round(1)


def add_ticket_features(features: pd.DataFrame, tickets: pd.DataFrame, today: pd.Timestamp) -> None:
    tickets = tickets[tickets["created_at"] < today]  # leakage: ignore tickets from the future

    # A ticket that was resolved AFTER the snapshot date was still open on that day.
    is_open = tickets["resolved_at"].isna() | (tickets["resolved_at"] >= today)
    open_tickets = tickets[is_open].groupby("customer_id").size()
    features["open_tickets"] = zero_if_missing(open_tickets, features.index)

    is_negative = (tickets["sentiment"] == "negative") & is_in_last_days(tickets["created_at"], 90, today)
    negative_tickets = tickets[is_negative].groupby("customer_id").size()
    features["negative_tickets_90d"] = zero_if_missing(negative_tickets, features.index)

    resolved = tickets[is_in_last_days(tickets["resolved_at"], 90, today)].copy()
    resolved["hours"] = (resolved["resolved_at"] - resolved["created_at"]).dt.total_seconds() / 3600
    # Customers without resolved tickets stay empty. 0 would wrongly mean "resolved instantly".
    features["avg_resolution_hours"] = resolved.groupby("customer_id")["hours"].mean().round(1)


def add_failed_payments(features: pd.DataFrame, payments: pd.DataFrame, today: pd.Timestamp) -> None:
    is_recent_failure = (payments["status"] == "failed") & is_in_last_days(payments["payment_date"], 90, today)
    failed_payments = payments[is_recent_failure].groupby("customer_id").size()
    features["failed_payments_90d"] = zero_if_missing(failed_payments, features.index)


def add_days_to_renewal(features: pd.DataFrame, subscriptions: pd.DataFrame, today: pd.Timestamp) -> None:
    days_to_renewal = []
    for subscription in subscriptions.itertuples():
        renewal = next_renewal(subscription.start_date, subscription.term_months, today)
        days_to_renewal.append((renewal - today).days)
    features["days_to_renewal"] = days_to_renewal


def next_renewal(start: pd.Timestamp, term_months: int, today: pd.Timestamp) -> pd.Timestamp:
    """Add one contract term after another until the date is today or later."""
    months = term_months
    # Always count from `start`. Adding months step by step would turn 31 January into the 28th forever.
    while start + pd.DateOffset(months=months) < today:
        months += term_months
    return start + pd.DateOffset(months=months)


def add_label(features: pd.DataFrame, churn_date: pd.Series, today: pd.Timestamp, as_of: date) -> None:
    """The answer the model learns from: did the customer leave within the next 60 days?"""
    window_end = today + pd.Timedelta(days=LABEL_WINDOW_DAYS)
    if window_end <= pd.Timestamp(as_of):
        features["churned_next_60d"] = churn_date < window_end
    else:
        # The 60 days are not over yet, so nobody knows the answer.
        features["churned_next_60d"] = None
