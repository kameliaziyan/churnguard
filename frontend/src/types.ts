// These types mirror backend/app/api/schemas.py. Change both together.

export type RiskLevel = "low" | "medium" | "high";
export type DraftStatus = "pending" | "approved" | "rejected";
export type AnswerStatus = "answered" | "insufficient_data" | "out_of_scope" | "refused";

export interface Factor {
  feature: string;
  description: string;
  impact: number;
}

export interface DashboardSummary {
  as_of: string;
  active_customers: number;
  high_risk_customers: number;
  total_mrr: number;
  mrr_at_risk: number;
}

export interface CustomerListItem {
  id: number;
  name: string;
  churned: boolean;
}

export interface HighRiskCustomer {
  id: number;
  name: string;
  plan: string;
  mrr: number;
  risk_score: number;
  risk_level: RiskLevel;
  factors: Factor[];
}

export interface CustomerDetail {
  id: number;
  name: string;
  industry: string;
  country: string;
  contact_name: string;
  plan: string;
  seats: number;
  mrr: number;
  metrics: { days_to_renewal: number } | null;
  prediction: { risk_score: number; risk_level: RiskLevel; factors: Factor[]; model_version: string } | null;
}

export interface WeeklyPoint {
  week_start: string;
  logins: number;
  active_users: number;
}

export interface CustomerTrends {
  days: number;
  comparison_is_reliable: boolean;
  changes: { metric: string; previous: number; current: number; change_pct: number | null }[];
  weekly: WeeklyPoint[];
}

export interface TraceStep {
  step: number;
  kind: "guardrail" | "context" | "tool" | "answer";
  title: string;
  ok: boolean;
  input: string | null;
  output: string | null;
  latency_ms: number | null;
}

export interface ChatResponse {
  run_id: number;
  answer: {
    status: AnswerStatus;
    summary: string;
    evidence: string[];
    sources: { title: string; section: string }[];
    recommended_action: string | null;
  };
  customer: { id: number; name: string } | null;
  draft_id: number | null;
  trace: TraceStep[];
  mode: "mock" | "openai";
  model: string;
  latency_ms: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  estimated_cost_usd: number;
}

export interface Draft {
  id: number;
  customer_name: string;
  contact_email: string;
  action_type: string;
  subject: string;
  body: string;
  reason: string;
  status: DraftStatus;
  created_at: string;
  decided_at: string | null;
  decision_note: string | null;
}
