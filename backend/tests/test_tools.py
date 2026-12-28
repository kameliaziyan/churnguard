import json

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError

from app.db import read_only_session
from app.models import RetentionDraft
from app.tools.registry import TOOLS, execute_tool


def run(name: str, **arguments):
    return execute_tool(name, json.dumps(arguments))


def test_only_the_six_specified_tools_exist_and_only_one_can_write():
    assert set(TOOLS) == {
        "get_high_risk_customers", "get_customer_profile", "get_customer_trends",
        "predict_churn", "search_knowledge_base", "draft_retention_action",
    }  # fmt: skip
    assert [tool.name for tool in TOOLS.values() if tool.writes] == ["draft_retention_action"]


def test_get_high_risk_customers(ready_app):
    customers = run("get_high_risk_customers", limit=3, min_risk=0.35).data["customers"]
    assert 0 < len(customers) <= 3
    scores = [customer["risk_score"] for customer in customers]
    assert scores == sorted(scores, reverse=True)
    assert min(scores) >= 0.35


def test_get_customer_profile(ready_app):
    profile = run("get_customer_profile", customer_id=1).data
    assert profile["name"] == "Acme Corp"
    assert profile["metrics"]["days_to_renewal"] >= 0


def test_get_customer_trends(ready_app):
    trends = run("get_customer_trends", customer_id=1, days=30).data
    assert len(trends["weekly"]) == 4
    logins = next(change for change in trends["changes"] if change["metric"] == "logins")
    assert logins["current"] < logins["previous"]  # Acme is generated with falling usage


def test_trends_and_profile_agree(ready_app):
    """The same number is calculated with pandas (features) and with SQL (trends)."""
    profile = run("get_customer_profile", customer_id=1).data
    trends = run("get_customer_trends", customer_id=1, days=30).data
    current = {change["metric"]: change["current"] for change in trends["changes"]}
    assert current["logins"] == profile["metrics"]["logins_30d"]
    assert current["active_users"] == profile["metrics"]["active_users_30d"]


def test_predict_churn(ready_app):
    prediction = run("predict_churn", customer_id=1).data
    assert prediction["risk_level"] in {"low", "medium", "high"}
    assert prediction["factors"]


def test_search_knowledge_base(ready_app):
    results = run("search_knowledge_base", query="discount limits").data["results"]
    assert results[0]["title"] == "Renewal and Discount Policy"


def test_draft_is_saved_as_pending(session):
    result = run("draft_retention_action", customer_id=1, action_type="training_session")
    draft = session.get(RetentionDraft, result.data["draft_id"])
    assert (draft.status, draft.customer_id, draft.decided_at) == ("pending", 1, None)
    assert "Acme Corp" in draft.subject
    assert "risk" not in draft.body.lower()  # customers must never read about their risk score


def test_no_draft_for_churned_customers(session, churned_customer_id):
    before = session.scalar(select(func.count(RetentionDraft.id)))
    result = run("draft_retention_action", customer_id=churned_customer_id, action_type="check_in_call")
    assert not result.ok and "already churned" in result.data["error"]
    assert session.scalar(select(func.count(RetentionDraft.id))) == before


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_high_risk_customers", {"limit": 0, "min_risk": 0.5}),
        ("get_high_risk_customers", {"limit": 5, "min_risk": 2}),
        ("get_customer_profile", {"customer_id": "1; DROP TABLE customers"}),
        ("get_customer_profile", {}),
        ("get_customer_trends", {"customer_id": 1, "days": 9999}),
        ("predict_churn", {"customer_id": 1, "sql": "SELECT 1"}),
        ("search_knowledge_base", {"query": ""}),
        ("draft_retention_action", {"customer_id": 1, "action_type": "send_now"}),
    ],
)
def test_invalid_input_is_rejected(name, arguments):
    result = run(name, **arguments)
    assert not result.ok
    assert "Invalid arguments" in result.data["error"]


def test_unknown_tool_and_broken_json_are_reported_not_raised():
    assert "Unknown tool" in run("run_sql", query="SELECT 1").data["error"]
    assert "not valid JSON" in execute_tool("predict_churn", "{oops").data["error"]


def test_unknown_customer_is_reported(ready_app):
    result = run("get_customer_profile", customer_id=999_999)
    assert not result.ok and "does not exist" in result.data["error"]


def test_database_rejects_writes_in_a_read_only_session(ready_app):
    with read_only_session() as session, pytest.raises(DBAPIError, match="read-only transaction"):
        session.execute(text("DELETE FROM retention_drafts"))
