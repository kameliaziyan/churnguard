"""Save every agent run in the agent_runs table, for debugging, cost control and auditing."""

from sqlalchemy.orm import Session

from app.agent.schemas import AgentAnswer, RunState
from app.db import get_engine
from app.models import AgentRun


def save_run(
    question: str,
    source: str,
    llm,
    state: RunState,
    latency_ms: float,
    cost: float,
    answer: AgentAnswer | None = None,
    error: str | None = None,
) -> int:
    """Successful runs have an answer, failed runs have an error. Returns the id of the run."""
    run = AgentRun(
        source=source,
        question=question,
        customer_id=state.customer.id if state.customer else None,
        mode=llm.mode,
        model=llm.model,
        status=answer.status if answer else "error",
        tools_used=state.tools_used,
        trace=state.trace,
        answer=answer.model_dump() if answer else None,
        latency_ms=latency_ms,
        prompt_tokens=state.prompt_tokens,
        completion_tokens=state.completion_tokens,
        estimated_cost_usd=cost,
        error=error,
    )
    with Session(get_engine()) as session:
        session.add(run)
        session.commit()
        return run.id
