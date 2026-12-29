import pytest

from app.errors import LLMError


def error_code(response) -> str:
    assert set(response.json()) == {"error"}
    assert set(response.json()["error"]) == {"code", "message", "details"}
    return response.json()["error"]["code"]


@pytest.fixture
def draft_id(client) -> int:
    response = client.post("/agent/chat", json={"question": "Draft an email to Acme"})
    return response.json()["draft_id"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "database": "ok", "llm_mode": "mock"}


def test_dashboard_summary(client):
    summary = client.get("/dashboard/summary").json()
    assert 0 < summary["high_risk_customers"] < summary["active_customers"]
    assert 0 < summary["mrr_at_risk"] < summary["total_mrr"]


def test_list_customers_with_pages(client):
    first = client.get("/customers", params={"limit": 5}).json()
    second = client.get("/customers", params={"limit": 5, "offset": 5}).json()
    assert first["total"] == 150
    assert len(first["items"]) == 5
    assert not {c["id"] for c in first["items"]} & {c["id"] for c in second["items"]}


def test_filter_customers(client):
    assert [c["name"] for c in client.get("/customers", params={"search": "acme"}).json()["items"]] == ["Acme Corp"]
    assert client.get("/customers", params={"search": "%"}).json()["total"] == 0  # % is not a wildcard
    high = client.get("/customers", params={"risk_level": "high"}).json()["items"]
    assert high and all(c["risk_level"] == "high" for c in high)


def test_high_risk_customers(client):
    customers = client.get("/customers/high-risk", params={"limit": 5}).json()
    assert customers and all(c["risk_score"] >= 0.6 and c["factors"] for c in customers)


def test_customer_detail_and_trends(client):
    detail = client.get("/customers/1").json()
    assert detail["name"] == "Acme Corp"
    assert detail["prediction"]["risk_level"] in {"low", "medium", "high"}
    trends = client.get("/customers/1/trends", params={"days": 28}).json()
    assert len(trends["weekly"]) == 4


def test_churned_customer_has_no_current_metrics(client, churned_customer_id):
    detail = client.get(f"/customers/{churned_customer_id}").json()
    assert detail["churned"] and detail["metrics"] is None and detail["prediction"] is None
    trends = client.get(f"/customers/{churned_customer_id}/trends").json()
    assert trends["period_end"] == detail["churn_date"]


def test_predict(client):
    response = client.post("/customers/1/predict")
    assert response.status_code == 200
    assert response.json()["model_version"].startswith("rf-")


def test_chat_returns_answer_and_trace(client):
    question = "What retention action fits this customer according to company policy?"
    body = client.post("/agent/chat", json={"question": question, "customer_id": 1}).json()
    assert body["answer"]["status"] == "answered"
    assert body["answer"]["sources"]
    assert body["customer"] == {"id": 1, "name": "Acme Corp"}
    assert [step["kind"] for step in body["trace"]] == ["context", "tool", "tool", "tool", "answer"]
    assert body["estimated_cost_usd"] == 0


def test_approve_and_reject(client, draft_id):
    pending = client.get("/drafts", params={"status": "pending"}).json()
    assert draft_id in {draft["id"] for draft in pending}

    approved = client.post(f"/drafts/{draft_id}/approve", json={"note": "Looks good"}).json()
    assert (approved["status"], approved["decision_note"]) == ("approved", "Looks good")
    assert approved["decided_at"]

    # a decision is final
    response = client.post(f"/drafts/{draft_id}/reject")
    assert (response.status_code, error_code(response)) == (409, "conflict")


def test_reject_without_a_note(client, draft_id):
    assert client.post(f"/drafts/{draft_id}/reject").json()["status"] == "rejected"


@pytest.mark.parametrize(
    ("method", "path", "body", "status", "code"),
    [
        ("GET", "/customers/999999", None, 404, "not_found"),
        ("GET", "/customers/999999/trends", None, 404, "not_found"),
        ("POST", "/customers/999999/predict", None, 404, "not_found"),
        ("POST", "/drafts/999999/approve", None, 404, "not_found"),
        ("GET", "/no-such-page", None, 404, "not_found"),
        ("GET", "/customers/abc", None, 422, "validation_error"),
        ("GET", "/customers/99999999999", None, 422, "validation_error"),
        ("GET", "/customers?limit=0", None, 422, "validation_error"),
        ("GET", "/customers/1/trends?days=1", None, 422, "validation_error"),
        ("GET", "/drafts?status=sent", None, 422, "validation_error"),
        ("POST", "/agent/chat", {"question": "  "}, 422, "validation_error"),
        ("POST", "/agent/chat", {}, 422, "validation_error"),
        ("DELETE", "/customers/1", None, 405, "http_error"),
    ],
)
def test_errors_share_one_format(client, method, path, body, status, code):
    response = client.request(method, path, json=body)
    assert (response.status_code, error_code(response)) == (status, code)


def test_llm_failure_gives_502(client, monkeypatch):
    class BrokenLLM:
        mode = "openai"
        model = "broken"

        def next_step(self, messages, allow_tools):
            raise LLMError("provider is down")

        def estimate_cost(self, *_):
            return 0.0

    monkeypatch.setattr("app.agent.loop.get_llm", BrokenLLM)
    response = client.post("/agent/chat", json={"question": "Tell me about Acme"})
    assert (response.status_code, error_code(response)) == (502, "llm_error")


def test_unexpected_error_does_not_leak_details(client, monkeypatch):
    def crash(*_):
        raise ValueError("secret detail")

    monkeypatch.setattr("app.api.customers.customers.get_dashboard_summary", crash)
    response = client.get("/dashboard/summary")
    assert (response.status_code, error_code(response)) == (500, "internal_error")
    assert "secret detail" not in response.text
