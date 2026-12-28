"""Create and decide on retention drafts. There is deliberately no function that sends anything."""

from typing import Literal

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, joinedload

from app.errors import ConflictError, NotFoundError
from app.models import ChurnPrediction, RetentionDraft
from app.services.customers import get_customer

ActionType = Literal["check_in_call", "training_session", "support_escalation", "payment_assistance", "renewal_offer"]

# action type -> (subject, main paragraph). They follow the Customer Communication Policy: friendly,
# one clear next step, no mention of risk scores, no promised discounts or credits.
EMAIL_TEMPLATES: dict[str, tuple[str, str]] = {
    "check_in_call": (
        "How are things going at {company}?",
        "I would like to hear how our product is working for your team and what we could do better. "
        "Would you have 20 minutes for a call this week?",
    ),
    "training_session": (
        "A free training session for the {company} team",
        "I would like to offer your team a free 45 minute training session, focused on the one or two features "
        "that would help you most. Which topics would be useful, and which day suits you next week?",
    ),
    "support_escalation": (
        "Following up on your recent support requests",
        "I have looked at your recent support requests, and I am sorry that they have not gone as smoothly as they "
        "should. I would like to give you one named contact for all open topics. "
        "Could we have a short call tomorrow to agree on what matters most to you?",
    ),
    "payment_assistance": (
        "Help with your recent payment",
        "A recent payment for your subscription did not go through. This is often just an expired card or a bank "
        "limit. We can offer other payment methods or an invoice instead. Which option would be easiest for you?",
    ),
    "renewal_offer": (
        "Planning your renewal together",
        "Your renewal is coming up, and I would like to make sure your plan still fits your needs. "
        "Could we meet for 30 minutes to review what worked well and what you need next year?",
    ),
}


def create_draft(session: Session, customer_id: int, action_type: ActionType) -> RetentionDraft:
    customer = get_customer(session, customer_id)
    if customer.churned:
        raise ConflictError(f"{customer.name} has already churned, so no retention draft was created.")

    subject, paragraph = EMAIL_TEMPLATES[action_type]
    first_name = customer.contact_name.split()[0]
    draft = RetentionDraft(
        customer_id=customer_id,
        action_type=action_type,
        subject=subject.format(company=customer.name),
        body=f"Hi {first_name},\n\n{paragraph}\n\nBest regards,\nYour Customer Success team",
        reason=explain_reason(session.get(ChurnPrediction, customer_id)),
        status="pending",  # only a human can change this, see decide_draft()
    )
    session.add(draft)
    session.commit()
    return draft


def explain_reason(prediction: ChurnPrediction | None) -> str:
    """Shown to the person who approves the draft. It is not part of the email."""
    if prediction is None:
        return "No prediction was available when this draft was created."
    descriptions = [factor["description"] for factor in prediction.factors]
    factors = "; ".join(descriptions) or "no strong risk factors"
    return f"{prediction.risk_level.capitalize()} churn risk ({prediction.risk_score:.2f}): {factors}"


def list_drafts(session: Session, status: str | None) -> list[RetentionDraft]:
    query = select(RetentionDraft).options(joinedload(RetentionDraft.customer)).order_by(RetentionDraft.id.desc())
    if status:
        query = query.where(RetentionDraft.status == status)
    return list(session.scalars(query))


def decide_draft(
    session: Session, draft_id: int, decision: Literal["approved", "rejected"], note: str | None
) -> RetentionDraft:
    """Approve or reject a pending draft.

    Why not read the draft, check the status in Python and then save it? Two people could click at
    the same moment, and both would read "pending". Here the check is part of the UPDATE itself, so
    the database lets only one of them win.
    """
    query = (
        update(RetentionDraft)
        .where(RetentionDraft.id == draft_id, RetentionDraft.status == "pending")
        .values(status=decision, decided_at=func.now(), decision_note=note)
    )
    changed_rows = session.execute(query).rowcount
    session.commit()

    draft = session.get(RetentionDraft, draft_id)
    if draft is None:
        raise NotFoundError(f"Draft {draft_id} does not exist.")
    if changed_rows == 0:
        raise ConflictError(f"Draft {draft_id} was already {draft.status}.")
    return draft
