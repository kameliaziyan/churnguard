import type {
  ChatResponse,
  CustomerDetail,
  CustomerListItem,
  CustomerTrends,
  DashboardSummary,
  Draft,
  DraftStatus,
  HighRiskCustomer,
} from "./types";

const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

/** All requests go through here, so errors are handled in one place. */
async function request<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(API_URL + path, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error(`Cannot reach the API at ${API_URL}. Is the backend running?`);
  }
  if (!response.ok) {
    // The backend always answers with {"error": {"message": ...}}.
    const data = await response.json().catch(() => null);
    throw new Error(data?.error?.message ?? `The request failed with status ${response.status}.`);
  }
  return response.json();
}

export const api = {
  summary: () => request<DashboardSummary>("/dashboard/summary"),
  customers: () => request<{ items: CustomerListItem[] }>("/customers?limit=500"),
  highRisk: (limit: number) => request<HighRiskCustomer[]>(`/customers/high-risk?limit=${limit}`),
  customer: (id: number) => request<CustomerDetail>(`/customers/${id}`),
  trends: (id: number, days: number) => request<CustomerTrends>(`/customers/${id}/trends?days=${days}`),
  chat: (question: string, customerId: number | null) =>
    request<ChatResponse>("/agent/chat", { question, customer_id: customerId }),
  drafts: () => request<Draft[]>("/drafts"),
  decideDraft: (id: number, decision: Exclude<DraftStatus, "pending">, note: string) =>
    request<Draft>(`/drafts/${id}/${decision === "approved" ? "approve" : "reject"}`, { note: note || null }),
};
