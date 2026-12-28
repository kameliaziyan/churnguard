import { useState } from "react";
import { api } from "../api";
import { formatDate, formatLabel } from "../format";
import type { Draft } from "../types";
import { useApi } from "../useApi";

export function DraftsView() {
  const { data: drafts, error, reload } = useApi(api.drafts, []);
  if (error) return <p className="error">{error}</p>;
  if (!drafts) return <p className="muted">Loading…</p>;

  const pending = drafts.filter((draft) => draft.status === "pending");
  const decided = drafts.filter((draft) => draft.status !== "pending");

  return (
    <div className="narrow">
      <h2>Waiting for your decision ({pending.length})</h2>
      <p className="muted">Approving records your decision. ChurnGuard never sends emails itself.</p>
      {pending.length === 0 && <p className="card">No pending drafts. Ask the agent to draft an email.</p>}
      {pending.map((draft) => (
        <PendingDraft key={draft.id} draft={draft} onDecided={reload} />
      ))}

      {decided.length > 0 && <h2>Decided</h2>}
      {decided.map((draft) => (
        <article key={draft.id} className="card">
          <DraftContent draft={draft} />
          <p className="muted small">
            {formatLabel(draft.status)}
            {draft.decided_at && ` on ${formatDate(draft.decided_at)}`}
            {draft.decision_note && `: “${draft.decision_note}”`}
          </p>
        </article>
      ))}
    </div>
  );
}

function PendingDraft({ draft, onDecided }: { draft: Draft; onDecided: () => void }) {
  const [note, setNote] = useState("");
  const [isSaving, setIsSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function decide(decision: "approved" | "rejected") {
    setIsSaving(true);
    setError(null);
    try {
      await api.decideDraft(draft.id, decision, note.trim());
      onDecided();
    } catch (reason) {
      setError((reason as Error).message);
      setIsSaving(false);
    }
  }

  return (
    <article className="card">
      <DraftContent draft={draft} />
      <p className="muted small">Why: {draft.reason}</p>
      <div className="row">
        <input
          aria-label={`Note for draft ${draft.id}`}
          placeholder="Note (optional)"
          maxLength={500}
          value={note}
          onChange={(event) => setNote(event.target.value)}
        />
        <button className="primary" disabled={isSaving} onClick={() => void decide("approved")}>
          Approve
        </button>
        <button disabled={isSaving} onClick={() => void decide("rejected")}>
          Reject
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </article>
  );
}

function DraftContent({ draft }: { draft: Draft }) {
  return (
    <>
      <div className="row">
        <h3>
          #{draft.id} {draft.customer_name}
        </h3>
        <span className="badge">{formatLabel(draft.action_type)}</span>
        <span className="muted small push-right">{formatDate(draft.created_at)}</span>
      </div>
      <p className="muted small">To: {draft.contact_email}</p>
      <p>
        <strong>{draft.subject}</strong>
      </p>
      <p className="email-body">{draft.body}</p>
    </>
  );
}
