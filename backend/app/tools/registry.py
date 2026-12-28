"""The allowlist of tools. The agent can use the tools in this file and nothing else.

A tool is a normal Python function plus a description. The LLM never runs code itself: it only says
"call this tool with these arguments", and execute_tool() decides whether that is allowed.
"""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from fastapi.encoders import jsonable_encoder
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.db import get_engine, read_only_session
from app.errors import AppError
from app.ml.predict import score_customers
from app.rag.search import search_chunks
from app.services import customers, drafts
from app.tools import schemas


@dataclass
class Tool:
    name: str
    description: str  # the LLM reads this to decide when to use the tool
    input_model: type[schemas.ToolInput]  # the Pydantic class that checks the arguments
    function: Callable
    writes: bool = False


@dataclass
class ToolResult:
    ok: bool
    data: dict  # the result, or {"error": "..."}
    latency_ms: float


# --- The six tools ---


def get_high_risk_customers(session: Session, args: schemas.HighRiskInput) -> dict:
    return {"customers": customers.get_high_risk_customers(session, args.limit, args.min_risk)}


def get_customer_profile(session: Session, args: schemas.CustomerInput) -> dict:
    return customers.get_customer_profile(session, args.customer_id)


def get_customer_trends(session: Session, args: schemas.TrendsInput) -> dict:
    return customers.get_customer_trends(session, args.customer_id, args.days)


def predict_churn(session: Session, args: schemas.CustomerInput) -> dict:
    prediction = score_customers(session, args.customer_id)[0]
    result = asdict(prediction)
    result["name"] = customers.get_customer(session, args.customer_id).name
    return result


def search_knowledge_base(session: Session, args: schemas.SearchInput) -> dict:
    results = search_chunks(session, args.query)
    return {"results": [asdict(result) for result in results]}


def draft_retention_action(session: Session, args: schemas.DraftInput) -> dict:
    draft = drafts.create_draft(session, args.customer_id, args.action_type)
    return {
        "draft_id": draft.id,
        "status": draft.status,
        "customer_name": draft.customer.name,
        "action_type": draft.action_type,
        "subject": draft.subject,
        "body": draft.body,
    }


TOOL_LIST = [
    Tool(
        name="get_high_risk_customers",
        description="List the active customers with the highest churn risk, including the reasons.",
        input_model=schemas.HighRiskInput,
        function=get_high_risk_customers,
    ),
    Tool(
        name="get_customer_profile",
        description="Get one customer's plan, contract, contact person and current activity metrics.",
        input_model=schemas.CustomerInput,
        function=get_customer_profile,
    ),
    Tool(
        name="get_customer_trends",
        description="Show what changed for one customer: the last N days compared with the N days before.",
        input_model=schemas.TrendsInput,
        function=get_customer_trends,
    ),
    Tool(
        name="predict_churn",
        description="Run the churn model for one customer. Returns risk score, risk level and main factors.",
        input_model=schemas.CustomerInput,
        function=predict_churn,
    ),
    Tool(
        name="search_knowledge_base",
        description="Search the company's retention playbooks and policies. "
        "Use it for any question about rules or actions.",
        input_model=schemas.SearchInput,
        function=search_knowledge_base,
    ),
    Tool(
        name="draft_retention_action",
        description="Save a retention email as a PENDING draft for human approval. It never sends anything. "
        "Use it only when the user asks for a draft or an email.",
        input_model=schemas.DraftInput,
        function=draft_retention_action,
        writes=True,
    ),
]
TOOLS = {tool.name: tool for tool in TOOL_LIST}  # to find a tool by its name


# --- Running a tool ---


def execute_tool(name: str, arguments: str) -> ToolResult:
    """Check and run one tool call. `arguments` is JSON text written by the LLM.

    Errors are returned as data and not raised. The LLM can then read the error and correct itself.
    """
    started = time.perf_counter()
    try:
        tool = find_tool(name)
        args = parse_arguments(tool, arguments)
        data = run_tool(tool, args)
        ok = True
    except AppError as exc:
        data = {"error": exc.message}
        ok = False
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    # jsonable_encoder turns dates into text, because JSON has no date type.
    return ToolResult(ok, jsonable_encoder(data), latency_ms)


def find_tool(name: str) -> Tool:
    if name not in TOOLS:
        raise AppError(f"Unknown tool '{name}'. Allowed tools: {', '.join(TOOLS)}.")
    return TOOLS[name]


def parse_arguments(tool: Tool, arguments: str) -> schemas.ToolInput:
    """Never trust what the LLM writes: Pydantic checks names, types and ranges."""
    try:
        return tool.input_model.model_validate(json.loads(arguments))
    except json.JSONDecodeError as exc:
        raise AppError("The arguments are not valid JSON.") from exc
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            field = ".".join(str(part) for part in error["loc"])
            problems.append(f"{field}: {error['msg']}")
        raise AppError(f"Invalid arguments. {'; '.join(problems)}") from exc


def run_tool(tool: Tool, args: schemas.ToolInput) -> dict:
    # Only a tool that must write gets a session that can write.
    if tool.writes:
        with Session(get_engine()) as session:
            return tool.function(session, args)
    with read_only_session() as session:
        return tool.function(session, args)
