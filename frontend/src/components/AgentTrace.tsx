import type { TraceStep } from "../types";

/** The steps of one agent run. Tool steps open to show the exact input and output. */
export function AgentTrace({ steps }: { steps: TraceStep[] }) {
  return (
    <ol className="trace">
      {steps.map((step) => (
        <li key={step.step}>
          {step.kind === "tool" ? (
            <details>
              <summary>
                <code>{step.title}</code>
                <span className="muted small">
                  {step.latency_ms?.toFixed(0)} ms{step.ok ? "" : " · failed"}
                </span>
              </summary>
              <div className="muted small">Input</div>
              <pre>{step.input}</pre>
              <div className="muted small">Output</div>
              <pre>{step.output}</pre>
            </details>
          ) : (
            step.title
          )}
        </li>
      ))}
    </ol>
  );
}
