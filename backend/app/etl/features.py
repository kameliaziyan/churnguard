"""Build one row of features per customer and snapshot date.

No data leakage: a snapshot only uses events from before its date.
"""

from datetime import date, timedelta

import pandas as pd

LABEL_WINDOW_DAYS = 60  # we predict churn in the next 60 days
MIN_HISTORY_DAYS = 60  # needed to compare the last 30 days with the 30 days before
TRAINING_SNAPSHOTS = 4
FEATURE_EVENT_TYPES = 5  # all event types except login
MANY_ACTIONS_PER_USER = 20  # gives the full score for activity


def snapshot_dates(as_of: date) -> list[date]:
    dates = [as_of]  # today is for scoring, the older dates are for training
    for step in range(1, TRAINING_SNAPSHOTS + 1):
        dates.append(as_of - timedelta(days=LABEL_WINDOW_DAYS * step))
    return dates


def build_features(tables: dict[str, pd.DataFrame], snapshot: date, as_of: date) -> pd.DataFrame:
    today = pd.Timestamp(snapshot)
    customers = select_active_customers(tables["customers"], today)
    subscriptions = tables["subscriptions"].set_index("customer_id").loc[customers.index]

    features = pd.DataFrame(index=customers.index)
    features["snapshot_date"] = snapshot
    add_login_features(features, tables["usage_events"], subscriptions["seats"], today)
    add_feature_usage_score(features, tables["usage_events"], today)
    add_ticket_features(features, tables["support_tickets"], today)
    add_failed_payments(features, tables["payments"], today)
    add_days_to_renewal(features, subscriptions, today)
    add_label(features, customers["churn_date"], today, as_of)
    return features.reset_index()


def is_in_last_days(dates: pd.Series, days: int, today: pd.Timestamp) -> pd.Series:
    first_day = today - pd.Timedelta(days=days)
    # "< today" keeps future events out (data leakage)
    return (dates >= first_day) & (dates < today)


def zero_if_missing(values: pd.Series, customer_ids: pd.Index) -> pd.Series:
    # groupby leaves out customers without any rows
    return values.reindex(customer_ids, fill_value=0)


def select_active_customers(customers: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    customers = customers.set_index("customer_id")
    has_not_left_yet = customers["churn_date"].isna() | (customers["churn_date"] >= today)
    has_enough_history = customers["signup_date"] <= today - pd.Timedelta(days=MIN_HISTORY_DAYS)
    return customers[has_not_left_yet & has_enough_history]


def add_login_features(features: pd.DataFrame, usage: pd.DataFrame, seats: pd.Series, today: pd.Timestamp) -> None:
    logins = usage[usage["event_type"] == "login"]
    logins_7d = logins[is_in_last_days(logins["event_date"], 7, today)]
    logins_30d = logins[is_in_last_days(logins["event_date"], 30, today)]
    logins_60d = logins[is_in_last_days(logins["event_date"], 60, today)]

    customer_ids = features.index
    features["logins_7d"] = zero_if_missing(logins_7d.groupby("customer_id")["quantity"].sum(), customer_ids)
    features["logins_30d"] = zero_if_missing(logins_30d.groupby("customer_id")["quantity"].sum(), customer_ids)
    total_60d = zero_if_missing(logins_60d.groupby("customer_id")["quantity"].sum(), customer_ids)

    logins_before = (total_60d - features["logins_30d"]).clip(lower=1)  # avoid dividing by zero
    change_pct = (features["logins_30d"] / logins_before - 1) * 100
    # max +200%, because small numbers give huge percentages
    features["login_change_pct"] = change_pct.clip(upper=200).round(1)

    active_users = logins_30d.groupby("customer_id")["user_id"].nunique()
    features["active_users_30d"] = zero_if_missing(active_users, customer_ids)
    features["seat_utilization"] = (features["active_users_30d"] / seats).round(3)


def add_feature_usage_score(features: pd.DataFrame, usage: pd.DataFrame, today: pd.Timestamp) -> None:
    # 0 to 100: half for how many features are used, half for how often
    is_recent_action = (usage["event_type"] != "login") & is_in_last_days(usage["event_date"], 30, today)
    actions = usage[is_recent_action].groupby("customer_id")

    used_features = zero_if_missing(actions["event_type"].nunique(), features.index)
    total_actions = zero_if_missing(actions["quantity"].sum(), features.index)
    active_users = features["active_users_30d"].clip(lower=1)  # avoid dividing by zero

    variety = used_features / FEATURE_EVENT_TYPES
    activity = (total_actions / active_users / MANY_ACTIONS_PER_USER).clip(upper=1)
    features["feature_usage_score"] = ((variety + activity) * 50).round(1)


def add_ticket_features(features: pd.DataFrame, tickets: pd.DataFrame, today: pd.Timestamp) -> None:
    tickets = tickets[tickets["created_at"] < today]  # no future tickets (data leakage)

    # a ticket resolved after the snapshot was still open on that day
    is_open = tickets["resolved_at"].isna() | (tickets["resolved_at"] >= today)
    open_tickets = tickets[is_open].groupby("customer_id").size()
    features["open_tickets"] = zero_if_missing(open_tickets, features.index)

    is_negative = (tickets["sentiment"] == "negative") & is_in_last_days(tickets["created_at"], 90, today)
    negative_tickets = tickets[is_negative].groupby("customer_id").size()
    features["negative_tickets_90d"] = zero_if_missing(negative_tickets, features.index)

    resolved = tickets[is_in_last_days(tickets["resolved_at"], 90, today)].copy()
    resolved["hours"] = (resolved["resolved_at"] - resolved["created_at"]).dt.total_seconds() / 3600
    # stays empty without resolved tickets, because 0 would mean "resolved instantly"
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
    months = term_months
    # always count from start, otherwise 31 January becomes the 28th and stays there
    while start + pd.DateOffset(months=months) < today:
        months += term_months
    return start + pd.DateOffset(months=months)


def add_label(features: pd.DataFrame, churn_date: pd.Series, today: pd.Timestamp, as_of: date) -> None:
    window_end = today + pd.Timedelta(days=LABEL_WINDOW_DAYS)
    if window_end <= pd.Timestamp(as_of):
        features["churned_next_60d"] = churn_date < window_end
    else:
        features["churned_next_60d"] = None  # the 60 days are not over yet
