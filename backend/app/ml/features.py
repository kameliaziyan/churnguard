"""Everything the model needs to know about its input columns."""

import pandas as pd

FEATURE_COLUMNS = [
    "logins_7d",
    "logins_30d",
    "login_change_pct",
    "active_users_30d",
    "seat_utilization",
    "feature_usage_score",
    "open_tickets",
    "negative_tickets_90d",
    "avg_resolution_hours",
    "failed_payments_90d",
    "days_to_renewal",
]


def to_model_input(features: pd.DataFrame) -> pd.DataFrame:
    """Same columns, same order and same type for training and for prediction."""
    return features[FEATURE_COLUMNS].astype(float)


def describe_factor(feature: str, value: float) -> str:
    """Turn a feature value into a sentence a Customer Success manager understands."""
    count = int(value)
    if feature == "login_change_pct":
        if value < 0:
            return f"Logins fell {abs(value):.0f}% compared with the previous 30 days"
        return f"Logins changed by {value:+.0f}% compared with the previous 30 days"
    templates = {
        "logins_7d": f"Low recent activity (logins in the last 7 days: {count})",
        "logins_30d": f"Low activity (logins in the last 30 days: {count})",
        "active_users_30d": f"Few active users: {count} in the last 30 days",
        "seat_utilization": f"Only {value:.0%} of the paid seats are being used",
        "feature_usage_score": f"Low feature usage: score {value:.0f} out of 100",
        "open_tickets": f"Unresolved support tickets: {count}",
        "negative_tickets_90d": f"Negative support tickets in the last 90 days: {count}",
        "avg_resolution_hours": f"Slow support: tickets took {value:.0f} hours to resolve on average",
        "failed_payments_90d": f"Failed payments in the last 90 days: {count}",
        "days_to_renewal": f"The contract renews in {count} days",
    }
    return templates[feature]
