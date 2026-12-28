from typing import Annotated

from fastapi import APIRouter, Path, Query

from app.api.schemas import (
    CustomerDetail,
    CustomerPage,
    CustomerTrends,
    DashboardSummary,
    HighRiskCustomer,
    PredictionOut,
    RiskLevel,
)
from app.db import DbSession
from app.ml.predict import RISK_THRESHOLDS, save_predictions, score_customers
from app.services import customers

router = APIRouter(tags=["customers"])

# The upper limit is the largest number that fits into a PostgreSQL INTEGER column.
CustomerId = Annotated[int, Path(gt=0, le=2_147_483_647)]


@router.get("/dashboard/summary", response_model=DashboardSummary)
def dashboard_summary(session: DbSession):
    """Numbers for the KPI cards."""
    return customers.get_dashboard_summary(session)


@router.get("/customers", response_model=CustomerPage)
def list_customers(
    session: DbSession,
    search: str | None = Query(None, max_length=100),
    risk_level: RiskLevel | None = None,
    limit: int = Query(20, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    items, total = customers.list_customers(session, search, risk_level, limit, offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


# This route must come before /customers/{customer_id}. FastAPI uses the first match, and would
# otherwise try to read "high-risk" as a customer id.
@router.get("/customers/high-risk", response_model=list[HighRiskCustomer])
def high_risk_customers(
    session: DbSession,
    limit: int = Query(10, ge=1, le=100),
    min_risk: float = Query(RISK_THRESHOLDS["high"], ge=0, le=1),
):
    return customers.get_high_risk_customers(session, limit, min_risk)


@router.get("/customers/{customer_id}", response_model=CustomerDetail)
def get_customer(customer_id: CustomerId, session: DbSession):
    return customers.get_customer_profile(session, customer_id)


@router.get("/customers/{customer_id}/trends", response_model=CustomerTrends)
def get_trends(customer_id: CustomerId, session: DbSession, days: int = Query(90, ge=7, le=180)):
    return customers.get_customer_trends(session, customer_id, days)


@router.post("/customers/{customer_id}/predict", response_model=PredictionOut)
def predict(customer_id: CustomerId, session: DbSession):
    """Run the model now and save the result as the customer's latest prediction."""
    predictions = score_customers(session, customer_id)
    save_predictions(session, predictions)
    return predictions[0]
