import { useState } from "react";
import { api } from "../api";
import { formatEuro, formatLabel } from "../format";
import type { CustomerTrends } from "../types";
import { useApi } from "../useApi";
import { RiskBadge } from "./RiskBadge";
import { TrendChart } from "./TrendChart";

const PERIODS = [30, 90, 180];

export function CustomerPanel({ customerId, onAskAgent }: { customerId: number; onAskAgent: () => void }) {
  const [days, setDays] = useState(90);
  const customer = useApi(() => api.customer(customerId), [customerId]);
  const trends = useApi(() => api.trends(customerId, days), [customerId, days]);

  if (customer.error) return <p className="error">{customer.error}</p>;
  if (!customer.data) return <section className="card muted">Loading…</section>;
  const { name, industry, country, plan, seats, mrr, contact_name, metrics, prediction } = customer.data;

  return (
    <section className="card">
      <div className="row">
        <h2>{name}</h2>
        {prediction && <RiskBadge level={prediction.risk_level} score={prediction.risk_score} />}
        <button className="primary push-right" onClick={onAskAgent}>
          Ask the agent
        </button>
      </div>
      <p className="muted">
        {industry}, {country} · {formatLabel(plan)} plan, {seats} seats, {formatEuro(mrr)}/month · Contact: {contact_name}
        {metrics && ` · Renews in ${metrics.days_to_renewal} days`}
      </p>

      {prediction && prediction.factors.length > 0 && (
        <>
          <h3>Why this score</h3>
          <ul>
            {prediction.factors.map((factor) => (
              <li key={factor.feature}>{factor.description}</li>
            ))}
          </ul>
        </>
      )}

      <div className="row">
        <h3>Trends</h3>
        <div className="segmented push-right" role="group" aria-label="Period">
          {PERIODS.map((period) => (
            <button key={period} aria-pressed={period === days} onClick={() => setDays(period)}>
              {period} days
            </button>
          ))}
        </div>
      </div>
      {trends.error && <p className="error">{trends.error}</p>}
      {trends.data && <Trends trends={trends.data} />}
    </section>
  );
}

function Trends({ trends }: { trends: CustomerTrends }) {
  const series = (key: "logins" | "active_users") =>
    trends.weekly.map((week) => ({ date: week.week_start, value: week[key] }));

  return (
    <>
      {/* Two charts instead of one with two y-axes: logins and users have different scales. */}
      <div className="charts">
        <TrendChart title="Logins per week" points={series("logins")} />
        <TrendChart title="Active users per week" points={series("active_users")} />
      </div>
      <details>
        <summary>Show weekly values as a table</summary>
        <table>
          <thead>
            <tr>
              <th>Week of</th>
              <th className="number">Logins</th>
              <th className="number">Active users</th>
            </tr>
          </thead>
          <tbody>
            {trends.weekly.map((week) => (
              <tr key={week.week_start}>
                <td>{week.week_start}</td>
                <td className="number">{week.logins}</td>
                <td className="number">{week.active_users}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>

      <h3>
        Last {trends.days} days compared with the {trends.days} days before
      </h3>
      {!trends.comparison_is_reliable && (
        <p className="muted">This customer joined during the earlier period, so the comparison is not reliable.</p>
      )}
      <table>
        <thead>
          <tr>
            <th>Metric</th>
            <th className="number">Before</th>
            <th className="number">Now</th>
            <th className="number">Change</th>
          </tr>
        </thead>
        <tbody>
          {trends.changes.map((change) => (
            <tr key={change.metric}>
              <td>{formatLabel(change.metric)}</td>
              <td className="number">{change.previous}</td>
              <td className="number">{change.current}</td>
              <td className="number">
                {change.change_pct === null ? "–" : `${change.change_pct > 0 ? "+" : ""}${change.change_pct.toFixed(0)}%`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}
