"""Database tables. Groups: business data -> features and predictions -> knowledge base -> agent."""

from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base

# Both embedding backends (local hashing and OpenAI) produce vectors of this size. It is the native
# size of text-embedding-3-small, and large enough to keep hash collisions rare in offline mode.
EMBEDDING_DIM = 1536


def customer_fk() -> Mapped[int]:
    return mapped_column(ForeignKey("customers.id", ondelete="CASCADE"))


# --- Business data (written by the ETL pipeline) ---


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    name: Mapped[str]
    industry: Mapped[str]
    country: Mapped[str]
    contact_name: Mapped[str]
    contact_email: Mapped[str]
    signup_date: Mapped[date]
    churned: Mapped[bool] = mapped_column(index=True)
    churn_date: Mapped[date | None]

    subscription: Mapped["Subscription"] = relationship(back_populates="customer")


class Subscription(Base):
    __tablename__ = "subscriptions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="CASCADE"), unique=True)
    plan: Mapped[str]
    seats: Mapped[int]
    mrr: Mapped[float]
    term_months: Mapped[int]
    start_date: Mapped[date]

    customer: Mapped[Customer] = relationship(back_populates="subscription")


class UsageEvent(Base):
    """One row per user, day and event type. `quantity` is how often it happened."""

    __tablename__ = "usage_events"
    __table_args__ = (Index("ix_usage_customer_date", "customer_id", "event_date"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    customer_id: Mapped[int] = customer_fk()
    user_id: Mapped[int]
    event_type: Mapped[str]
    event_date: Mapped[date]
    quantity: Mapped[int]


class SupportTicket(Base):
    __tablename__ = "support_tickets"
    __table_args__ = (Index("ix_tickets_customer_date", "customer_id", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    customer_id: Mapped[int] = customer_fk()
    subject: Mapped[str]
    sentiment: Mapped[str]
    created_at: Mapped[datetime]
    resolved_at: Mapped[datetime | None]


class Payment(Base):
    __tablename__ = "payments"
    __table_args__ = (Index("ix_payments_customer_date", "customer_id", "payment_date"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    customer_id: Mapped[int] = customer_fk()
    payment_date: Mapped[date]
    amount: Mapped[float]
    status: Mapped[str]


# --- Features and predictions ---


class CustomerFeatures(Base):
    """What we knew about a customer on `snapshot_date`.

    The newest snapshot is used for scoring and has no label yet. Older snapshots have a label
    (did the customer churn in the following 60 days?) and are used for training.
    """

    __tablename__ = "customer_features"

    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="CASCADE"), primary_key=True)
    snapshot_date: Mapped[date] = mapped_column(primary_key=True)
    logins_7d: Mapped[int]
    logins_30d: Mapped[int]
    login_change_pct: Mapped[float]
    active_users_30d: Mapped[int]
    seat_utilization: Mapped[float]
    feature_usage_score: Mapped[float]
    open_tickets: Mapped[int]
    negative_tickets_90d: Mapped[int]
    avg_resolution_hours: Mapped[float | None]  # None = no ticket resolved in the last 90 days
    failed_payments_90d: Mapped[int]
    days_to_renewal: Mapped[int]
    churned_next_60d: Mapped[bool | None]


class ChurnPrediction(Base):
    """Latest prediction per customer, so lists and dashboards do not re-run the model."""

    __tablename__ = "churn_predictions"

    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="CASCADE"), primary_key=True)
    snapshot_date: Mapped[date]
    model_version: Mapped[str]
    risk_score: Mapped[float] = mapped_column(index=True)
    risk_level: Mapped[str]
    factors: Mapped[list[dict]] = mapped_column(JSONB)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --- Knowledge base (RAG) ---


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    source_file: Mapped[str]
    title: Mapped[str]
    section: Mapped[str]
    content: Mapped[str] = mapped_column(Text)
    embedding_model: Mapped[str]
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))


# --- Agent output ---


class RetentionDraft(Base):
    __tablename__ = "retention_drafts"
    __table_args__ = (CheckConstraint("status IN ('pending', 'approved', 'rejected')", name="valid_status"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = customer_fk()
    action_type: Mapped[str]
    subject: Mapped[str]
    body: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decision_note: Mapped[str | None]

    customer: Mapped[Customer] = relationship()


class AgentRun(Base):
    """One row per question asked, for debugging, cost tracking and auditing."""

    __tablename__ = "agent_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    source: Mapped[str]  # "api" or "eval"
    question: Mapped[str] = mapped_column(Text)
    customer_id: Mapped[int | None]
    mode: Mapped[str]  # "mock" or "openai"
    model: Mapped[str]
    status: Mapped[str]
    tools_used: Mapped[list[str]] = mapped_column(JSONB)
    trace: Mapped[list[dict]] = mapped_column(JSONB)
    answer: Mapped[dict | None] = mapped_column(JSONB)
    latency_ms: Mapped[float]
    prompt_tokens: Mapped[int | None]
    completion_tokens: Mapped[int | None]
    estimated_cost_usd: Mapped[float]
    error: Mapped[str | None]
