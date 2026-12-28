"""Read-only customer queries, shared by the REST API and the agent tools."""

from datetime import date, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.errors import NotFoundError, NotReadyError
from app.ml.predict import current_snapshot
from app.models import (
    ChurnPrediction,
    Customer,
    CustomerFeatures,
    Payment,
    Subscription,
    SupportTicket,
    UsageEvent,
)


def get_customer(session: Session, customer_id: int) -> Customer:
    customer = session.get(Customer, customer_id, options=[joinedload(Customer.subscription)])
    if customer is None:
        raise NotFoundError(f"Customer {customer_id} does not exist.")
    return customer


def list_customers(
    session: Session, search: str | None, risk_level: str | None, limit: int, offset: int
) -> tuple[list[dict], int]:
    """One page of customers, plus the total number of matches (the page alone does not show it)."""
    # Outer join, because customers without a prediction must stay in the list.
    query = (
        select(Customer, Subscription, ChurnPrediction)
        .join(Subscription)
        .outerjoin(ChurnPrediction, ChurnPrediction.customer_id == Customer.id)
    )
    if search:
        # autoescape: a % typed by the user is searched as text and does not act as a wildcard.
        query = query.where(Customer.name.icontains(search, autoescape=True))
    if risk_level:
        query = query.where(ChurnPrediction.risk_level == risk_level)

    total = session.scalar(select(func.count()).select_from(query.subquery()))
    rows = session.execute(query.order_by(Customer.name, Customer.id).limit(limit).offset(offset)).all()

    items = []
    for customer, subscription, prediction in rows:
        item = {
            "id": customer.id,
            "name": customer.name,
            "industry": customer.industry,
            "country": customer.country,
            "plan": subscription.plan,
            "mrr": subscription.mrr,
            "churned": customer.churned,
            "risk_score": None,
            "risk_level": None,
        }
        if prediction is not None:  # churned customers have no prediction
            item["risk_score"] = prediction.risk_score
            item["risk_level"] = prediction.risk_level
        items.append(item)
    return items, total


def get_high_risk_customers(session: Session, limit: int, min_risk: float) -> list[dict]:
    """Active customers with the highest saved risk scores."""
    has_predictions = session.scalar(select(ChurnPrediction.customer_id).limit(1)) is not None
    if not has_predictions:
        raise NotReadyError("There are no predictions yet. Run `make train` first.")

    query = (
        select(Customer, Subscription, ChurnPrediction)
        .join(Subscription)
        .join(ChurnPrediction, ChurnPrediction.customer_id == Customer.id)
        .where(ChurnPrediction.risk_score >= min_risk)
        .order_by(ChurnPrediction.risk_score.desc(), Customer.id)
        .limit(limit)
    )

    result = []
    for customer, subscription, prediction in session.execute(query):
        result.append(
            {
                "id": customer.id,
                "name": customer.name,
                "plan": subscription.plan,
                "mrr": subscription.mrr,
                "risk_score": prediction.risk_score,
                "risk_level": prediction.risk_level,
                "factors": prediction.factors,
            }
        )
    return result


def get_customer_profile(session: Session, customer_id: int) -> dict:
    customer = get_customer(session, customer_id)
    subscription = customer.subscription
    features = session.get(CustomerFeatures, (customer_id, current_snapshot(session)))
    prediction = session.get(ChurnPrediction, customer_id)

    return {
        "id": customer.id,
        "name": customer.name,
        "industry": customer.industry,
        "country": customer.country,
        "contact_name": customer.contact_name,
        "contact_email": customer.contact_email,
        "signup_date": customer.signup_date,
        "churned": customer.churned,
        "churn_date": customer.churn_date,
        "plan": subscription.plan,
        "seats": subscription.seats,
        "mrr": subscription.mrr,
        "term_months": subscription.term_months,
        # Churned customers have no current features and no prediction.
        "metrics": features_to_dict(features) if features else None,
        "prediction": prediction_to_dict(prediction) if prediction else None,
    }


def features_to_dict(features: CustomerFeatures) -> dict:
    return {
        "snapshot_date": features.snapshot_date,
        "logins_7d": features.logins_7d,
        "logins_30d": features.logins_30d,
        "login_change_pct": features.login_change_pct,
        "active_users_30d": features.active_users_30d,
        "seat_utilization": features.seat_utilization,
        "feature_usage_score": features.feature_usage_score,
        "open_tickets": features.open_tickets,
        "negative_tickets_90d": features.negative_tickets_90d,
        "avg_resolution_hours": features.avg_resolution_hours,
        "failed_payments_90d": features.failed_payments_90d,
        "days_to_renewal": features.days_to_renewal,
    }


def prediction_to_dict(prediction: ChurnPrediction) -> dict:
    return {
        "risk_score": prediction.risk_score,
        "risk_level": prediction.risk_level,
        "factors": prediction.factors,
        "model_version": prediction.model_version,
        "snapshot_date": prediction.snapshot_date,
    }


# --- Trends ---


def get_customer_trends(session: Session, customer_id: int, days: int) -> dict:
    """Compare the last `days` days with the `days` before, plus weekly values for the charts."""
    customer = get_customer(session, customer_id)
    # For a churned customer, the interesting period is the one before they left.
    end = customer.churn_date or current_snapshot(session)
    start = end - timedelta(days=days)
    previous_start = start - timedelta(days=days)

    return {
        "customer_id": customer_id,
        "name": customer.name,
        "days": days,
        "period_start": start,
        "period_end": end,
        # False = the customer joined during the earlier period, so the comparison is not fair.
        "comparison_is_reliable": customer.signup_date <= previous_start,
        "changes": compare_periods(
            previous=get_period_totals(session, customer_id, previous_start, start),
            current=get_period_totals(session, customer_id, start, end),
        ),
        "weekly": get_weekly_activity(session, customer_id, end, weeks=days // 7),
    }


def compare_periods(previous: dict, current: dict) -> list[dict]:
    changes = []
    for metric in current:
        old_value = previous[metric]
        new_value = current[metric]
        change_pct = None  # a percentage makes no sense when the old value is 0
        if old_value > 0:
            change_pct = round((new_value / old_value - 1) * 100, 1)
        changes.append({"metric": metric, "previous": old_value, "current": new_value, "change_pct": change_pct})
    return changes


def get_weekly_activity(session: Session, customer_id: int, end: date, weeks: int) -> list[dict]:
    """Full weeks only, oldest first. An incomplete week would look like a drop in the chart."""
    result = []
    for weeks_back in range(weeks, 0, -1):
        week_start = end - timedelta(days=7 * weeks_back)
        week_end = week_start + timedelta(days=7)
        result.append(
            {
                "week_start": week_start,
                "logins": count_logins(session, customer_id, week_start, week_end),
                "active_users": count_active_users(session, customer_id, week_start, week_end),
            }
        )
    return result


# In all functions below, `start` is included and `end` is not. So two periods that follow each
# other never count the same day twice.


def get_period_totals(session: Session, customer_id: int, start: date, end: date) -> dict:
    return {
        "logins": count_logins(session, customer_id, start, end),
        "active_users": count_active_users(session, customer_id, start, end),
        "feature_actions": count_feature_actions(session, customer_id, start, end),
        "tickets_opened": count_tickets(session, customer_id, start, end),
        "negative_tickets": count_negative_tickets(session, customer_id, start, end),
        "failed_payments": count_failed_payments(session, customer_id, start, end),
    }


def count_logins(session: Session, customer_id: int, start: date, end: date) -> int:
    query = select(func.sum(UsageEvent.quantity)).where(
        UsageEvent.customer_id == customer_id,
        UsageEvent.event_type == "login",
        UsageEvent.event_date >= start,
        UsageEvent.event_date < end,
    )
    return session.scalar(query) or 0  # SQL gives NULL (None) for the sum of zero rows


def count_active_users(session: Session, customer_id: int, start: date, end: date) -> int:
    query = select(func.count(UsageEvent.user_id.distinct())).where(
        UsageEvent.customer_id == customer_id,
        UsageEvent.event_type == "login",
        UsageEvent.event_date >= start,
        UsageEvent.event_date < end,
    )
    return session.scalar(query)


def count_feature_actions(session: Session, customer_id: int, start: date, end: date) -> int:
    query = select(func.sum(UsageEvent.quantity)).where(
        UsageEvent.customer_id == customer_id,
        UsageEvent.event_type != "login",
        UsageEvent.event_date >= start,
        UsageEvent.event_date < end,
    )
    return session.scalar(query) or 0


def count_tickets(session: Session, customer_id: int, start: date, end: date) -> int:
    query = select(func.count(SupportTicket.id)).where(
        SupportTicket.customer_id == customer_id,
        SupportTicket.created_at >= start,
        SupportTicket.created_at < end,
    )
    return session.scalar(query)


def count_negative_tickets(session: Session, customer_id: int, start: date, end: date) -> int:
    query = select(func.count(SupportTicket.id)).where(
        SupportTicket.customer_id == customer_id,
        SupportTicket.sentiment == "negative",
        SupportTicket.created_at >= start,
        SupportTicket.created_at < end,
    )
    return session.scalar(query)


def count_failed_payments(session: Session, customer_id: int, start: date, end: date) -> int:
    query = select(func.count(Payment.id)).where(
        Payment.customer_id == customer_id,
        Payment.status == "failed",
        Payment.payment_date >= start,
        Payment.payment_date < end,
    )
    return session.scalar(query)


# --- Dashboard ---


def get_dashboard_summary(session: Session) -> dict:
    # Every customer has exactly one subscription, so the join does not count anybody twice.
    all_active = (
        select(func.count(Customer.id), func.sum(Subscription.mrr))
        .join(Subscription)
        .where(Customer.churned.is_(False))
    )
    active_customers, total_mrr = session.execute(all_active).one()

    high_risk = all_active.join(ChurnPrediction, ChurnPrediction.customer_id == Customer.id).where(
        ChurnPrediction.risk_level == "high"
    )
    high_risk_customers, mrr_at_risk = session.execute(high_risk).one()

    return {
        "as_of": current_snapshot(session),
        "active_customers": active_customers,
        "high_risk_customers": high_risk_customers,
        "total_mrr": total_mrr or 0,
        "mrr_at_risk": mrr_at_risk or 0,
    }
