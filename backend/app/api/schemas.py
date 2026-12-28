"""Response and request bodies of the REST API. They also generate the docs at /docs."""

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agent.schemas import AgentAnswer

RiskLevel = Literal["low", "medium", "high"]
DraftStatus = Literal["pending", "approved", "rejected"]


class Factor(BaseModel):
    feature: str
    description: str
    impact: float


class PredictionOut(BaseModel):
    # "model_" is a reserved prefix in Pydantic; this allows the field name model_version.
    model_config = ConfigDict(protected_namespaces=(), from_attributes=True)

    risk_score: float
    risk_level: RiskLevel
    factors: list[Factor]
    model_version: str
    snapshot_date: date


class CustomerListItem(BaseModel):
    id: int
    name: str
    industry: str
    country: str
    plan: str
    mrr: float
    churned: bool
    risk_score: float | None
    risk_level: RiskLevel | None


class CustomerPage(BaseModel):
    items: list[CustomerListItem]
    total: int
    limit: int
    offset: int


class HighRiskCustomer(BaseModel):
    id: int
    name: str
    plan: str
    mrr: float
    risk_score: float
    risk_level: RiskLevel
    factors: list[Factor]


class CustomerMetrics(BaseModel):
    snapshot_date: date
    logins_7d: int
    logins_30d: int
    login_change_pct: float
    active_users_30d: int
    seat_utilization: float
    feature_usage_score: float
    open_tickets: int
    negative_tickets_90d: int
    avg_resolution_hours: float | None
    failed_payments_90d: int
    days_to_renewal: int


class CustomerDetail(BaseModel):
    id: int
    name: str
    industry: str
    country: str
    contact_name: str
    contact_email: str
    signup_date: date
    churned: bool
    churn_date: date | None
    plan: str
    seats: int
    mrr: float
    term_months: int
    metrics: CustomerMetrics | None
    prediction: PredictionOut | None


class MetricChange(BaseModel):
    metric: str
    previous: int
    current: int
    change_pct: float | None


class WeeklyPoint(BaseModel):
    week_start: date
    logins: int
    active_users: int


class CustomerTrends(BaseModel):
    customer_id: int
    name: str
    days: int
    period_start: date
    period_end: date
    comparison_is_reliable: bool
    changes: list[MetricChange]
    weekly: list[WeeklyPoint]


class DashboardSummary(BaseModel):
    as_of: date
    active_customers: int
    high_risk_customers: int
    total_mrr: float
    mrr_at_risk: float


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=3, max_length=1000)
    customer_id: int | None = Field(None, gt=0, description='The customer meant by "this customer"')


class TraceStep(BaseModel):
    step: int
    kind: Literal["guardrail", "context", "tool", "answer"]
    title: str
    ok: bool
    input: str | None = None
    output: str | None = None
    latency_ms: float | None = None


class CustomerRefOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str


class ChatResponse(BaseModel):
    run_id: int
    answer: AgentAnswer
    customer: CustomerRefOut | None
    draft_id: int | None
    trace: list[TraceStep]
    mode: Literal["mock", "openai"]
    model: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    estimated_cost_usd: float


class DraftOut(BaseModel):
    id: int
    customer_id: int
    customer_name: str
    contact_email: str
    action_type: str
    subject: str
    body: str
    reason: str
    status: DraftStatus
    created_at: datetime
    decided_at: datetime | None
    decision_note: str | None


class DecisionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    note: str | None = Field(None, max_length=500)


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any = None


class ErrorResponse(BaseModel):
    error: ErrorBody
