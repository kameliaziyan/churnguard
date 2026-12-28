from fastapi import APIRouter

from app.agent.loop import run_agent
from app.api.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["agent"])


@router.post("/agent/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Ask the agent a question. The response includes the trace of every step it took."""
    result = run_agent(request.question, request.customer_id)
    return ChatResponse(
        run_id=result.run_id,
        answer=result.answer,
        customer=result.state.customer,
        draft_id=result.state.draft_id,
        trace=result.state.trace,
        mode=result.mode,
        model=result.model,
        latency_ms=result.latency_ms,
        prompt_tokens=result.state.prompt_tokens,
        completion_tokens=result.state.completion_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
    )
