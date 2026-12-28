import { type Dispatch, type FormEvent, type SetStateAction, useState } from "react";
import { api } from "../api";
import { formatLabel } from "../format";
import type { ChatResponse } from "../types";
import { useApi } from "../useApi";
import { AgentTrace } from "./AgentTrace";

export interface ChatEntry {
  id: string;
  question: string;
  response?: ChatResponse;
  error?: string;
}

interface Props {
  customerId: number | null;
  onSelectCustomer: (id: number | null) => void;
  entries: ChatEntry[];
  setEntries: Dispatch<SetStateAction<ChatEntry[]>>;
  onOpenDrafts: () => void;
}

const EXAMPLES = [
  "Which customers are at highest churn risk this month, and why?",
  "What changed for customer Acme in the last 30 days?",
  "What retention action fits this customer according to company policy?",
  "Draft an email to this customer, but do not send it without my approval.",
];

export function AgentChat({ customerId, onSelectCustomer, entries, setEntries, onOpenDrafts }: Props) {
  const [question, setQuestion] = useState("");
  const customers = useApi(api.customers, []);
  const isBusy = entries.some((entry) => !entry.response && !entry.error);

  async function ask(text: string) {
    const id = crypto.randomUUID();
    const update = (result: Partial<ChatEntry>) =>
      setEntries((current) => current.map((entry) => (entry.id === id ? { ...entry, ...result } : entry)));

    setQuestion("");
    setEntries((current) => [{ id, question: text }, ...current]); // newest first
    try {
      const response = await api.chat(text, customerId);
      update({ response });
      // Remember the customer, so that "this customer" works in the next question.
      if (response.customer) onSelectCustomer(response.customer.id);
    } catch (reason) {
      update({ error: (reason as Error).message });
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void ask(question.trim());
  }

  return (
    <div className="narrow">
      <form className="card" onSubmit={handleSubmit}>
        <label htmlFor="question">
          <h2>Ask about your customers</h2>
        </label>
        <textarea
          id="question"
          rows={2}
          maxLength={1000}
          value={question}
          placeholder="For example: Why is Acme at risk?"
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              event.currentTarget.form?.requestSubmit();
            }
          }}
        />
        <div className="row">
          <label>
            “This customer” means{" "}
            <select
              value={customerId ?? ""}
              onChange={(event) => onSelectCustomer(event.target.value ? Number(event.target.value) : null)}
            >
              <option value="">nobody selected</option>
              {customers.data?.items.map((customer) => (
                <option key={customer.id} value={customer.id}>
                  {customer.name}
                  {customer.churned ? " (churned)" : ""}
                </option>
              ))}
            </select>
          </label>
          <button className="primary push-right" disabled={isBusy || question.trim().length < 3}>
            {isBusy ? "Working…" : "Ask"}
          </button>
        </div>
        {customers.error && <p className="error">{customers.error}</p>}
        <div className="examples">
          {EXAMPLES.map((example) => (
            <button key={example} type="button" disabled={isBusy} onClick={() => void ask(example)}>
              {example}
            </button>
          ))}
        </div>
      </form>

      <div aria-live="polite">
        {entries.map((entry) => (
          <article key={entry.id} className="card">
            <p className="question">{entry.question}</p>
            {entry.error && <p className="error">{entry.error}</p>}
            {entry.response && <Answer response={entry.response} onOpenDrafts={onOpenDrafts} />}
            {!entry.response && !entry.error && <p className="muted">The agent is working…</p>}
          </article>
        ))}
      </div>
    </div>
  );
}

function Answer({ response, onOpenDrafts }: { response: ChatResponse; onOpenDrafts: () => void }) {
  const { answer, trace, draft_id } = response;
  const tokens = (response.prompt_tokens ?? 0) + (response.completion_tokens ?? 0);

  return (
    <>
      {answer.status !== "answered" && <span className="badge">{formatLabel(answer.status)}</span>}
      <p className="summary">{answer.summary}</p>
      {answer.evidence.length > 0 && (
        <>
          <h3>Evidence</h3>
          <ul>
            {answer.evidence.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </>
      )}
      {answer.sources.length > 0 && (
        <>
          <h3>Sources</h3>
          <ul>
            {answer.sources.map((source) => (
              <li key={source.title + source.section}>
                {source.title}, “{source.section}”
              </li>
            ))}
          </ul>
        </>
      )}
      {answer.recommended_action && (
        <>
          <h3>Recommended action</h3>
          <p>{answer.recommended_action}</p>
        </>
      )}
      {draft_id !== null && (
        <button className="primary" onClick={onOpenDrafts}>
          Review draft #{draft_id}
        </button>
      )}

      <h3>What the agent did</h3>
      <AgentTrace steps={trace} />
      <p className="muted small">
        Run #{response.run_id} · {response.mode === "mock" ? "offline mock mode" : response.model} ·{" "}
        {response.latency_ms.toFixed(0)} ms
        {tokens > 0 && ` · ${tokens} tokens · about $${response.estimated_cost_usd.toFixed(4)}`}
      </p>
    </>
  );
}
