import { api } from "../api";
import { formatDate, formatEuro, formatLabel } from "../format";
import { useApi } from "../useApi";
import { CustomerPanel } from "./CustomerPanel";
import { RiskBadge } from "./RiskBadge";

interface Props {
  customerId: number | null;
  onSelect: (id: number) => void;
  onAskAgent: () => void;
}

export function Dashboard({ customerId, onSelect, onAskAgent }: Props) {
  const summary = useApi(api.summary, []);
  const highRisk = useApi(() => api.highRisk(15), []);
  const error = summary.error ?? highRisk.error;
  if (error) return <p className="error">{error}</p>;
  if (!summary.data || !highRisk.data) return <p className="muted">Loading…</p>;

  const { active_customers, high_risk_customers, total_mrr, mrr_at_risk, as_of } = summary.data;
  // Until the user picks a customer, show the one with the highest risk.
  const shownId = customerId ?? highRisk.data[0]?.id;

  return (
    <>
      <section className="kpis" aria-label="Key numbers">
        <Kpi label="Active customers" value={String(active_customers)} note={`as of ${formatDate(as_of)}`} />
        <Kpi
          label="High-risk customers"
          value={String(high_risk_customers)}
          note={`${((high_risk_customers / Math.max(active_customers, 1)) * 100).toFixed(0)}% of active customers`}
        />
        <Kpi label="Monthly revenue" value={formatEuro(total_mrr)} note="from active customers" />
        <Kpi
          label="Monthly revenue at risk"
          value={formatEuro(mrr_at_risk)}
          note={`${((mrr_at_risk / Math.max(total_mrr, 1)) * 100).toFixed(0)}% of monthly revenue`}
        />
      </section>

      <div className="columns">
        <section className="card">
          <h2>Highest churn risk</h2>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Customer</th>
                  <th>Plan</th>
                  <th className="number">MRR</th>
                  <th>Risk</th>
                </tr>
              </thead>
              <tbody>
                {highRisk.data.map((customer) => (
                  <tr key={customer.id} className={customer.id === shownId ? "selected" : undefined}>
                    <td>
                      <button
                        className="link"
                        aria-pressed={customer.id === shownId}
                        onClick={() => onSelect(customer.id)}
                      >
                        {customer.name}
                      </button>
                      <div className="muted small">{customer.factors[0]?.description}</div>
                    </td>
                    <td>{formatLabel(customer.plan)}</td>
                    <td className="number">{formatEuro(customer.mrr)}</td>
                    <td>
                      <RiskBadge level={customer.risk_level} score={customer.risk_score} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
        {shownId !== undefined && (
          <CustomerPanel
            key={shownId}
            customerId={shownId}
            onAskAgent={() => {
              onSelect(shownId);
              onAskAgent();
            }}
          />
        )}
      </div>
    </>
  );
}

function Kpi({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="card kpi">
      <div className="muted">{label}</div>
      <div className="kpi-value">{value}</div>
      <div className="muted small">{note}</div>
    </div>
  );
}
