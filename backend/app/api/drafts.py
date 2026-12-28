from typing import Annotated

from fastapi import APIRouter, Path

from app.api.schemas import DecisionRequest, DraftOut, DraftStatus
from app.db import DbSession
from app.models import RetentionDraft
from app.services import drafts

router = APIRouter(prefix="/drafts", tags=["drafts"])

# The upper limit is the largest number that fits into a PostgreSQL INTEGER column.
DraftId = Annotated[int, Path(gt=0, le=2_147_483_647)]


def to_response(draft: RetentionDraft) -> DraftOut:
    return DraftOut(
        id=draft.id,
        customer_id=draft.customer_id,
        customer_name=draft.customer.name,
        contact_email=draft.customer.contact_email,
        action_type=draft.action_type,
        subject=draft.subject,
        body=draft.body,
        reason=draft.reason,
        status=draft.status,
        created_at=draft.created_at,
        decided_at=draft.decided_at,
        decision_note=draft.decision_note,
    )


@router.get("", response_model=list[DraftOut])
def list_drafts(session: DbSession, status: DraftStatus | None = None):
    return [to_response(draft) for draft in drafts.list_drafts(session, status)]


# The body is optional: a decision without a note is fine.
@router.post("/{draft_id}/approve", response_model=DraftOut)
def approve_draft(draft_id: DraftId, session: DbSession, body: DecisionRequest | None = None):
    """Mark a draft as approved. This only records the decision; the app has no way to send email."""
    note = body.note if body else None
    draft = drafts.decide_draft(session, draft_id, "approved", note)
    return to_response(draft)


@router.post("/{draft_id}/reject", response_model=DraftOut)
def reject_draft(draft_id: DraftId, session: DbSession, body: DecisionRequest | None = None):
    note = body.note if body else None
    draft = drafts.decide_draft(session, draft_id, "rejected", note)
    return to_response(draft)
