from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.agent.context import CustomerRef

AnswerStatus = Literal["answered", "insufficient_data", "out_of_scope", "refused"]


class Source(BaseModel):
    title: str
    section: str


class AgentAnswer(BaseModel):
    """The structured final answer. The LLM must fill in exactly these fields."""

    status: AnswerStatus = Field(description="insufficient_data if the tools did not return what is needed")
    summary: str = Field(description="Direct answer in a few sentences")
    evidence: list[str] = Field(description="Facts from tool results that support the summary")
    sources: list[Source] = Field(description="Playbook sections used. Empty if none were used")
    recommended_action: str | None = Field(description="One concrete next step, or null")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, not checked yet


@dataclass
class LLMStep:
    # either tool calls or the final answer
    tool_calls: list[ToolCall] = field(default_factory=list)
    answer: AgentAnswer | None = None
    prompt_tokens: int | None = None  # empty for the mock
    completion_tokens: int | None = None


@dataclass
class RunState:
    trace: list[dict] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    successful_tools: int = 0
    found_sources: list[Source] = field(default_factory=list)
    customer: CustomerRef | None = None
    draft_id: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    def add_trace(self, kind: str, title: str, ok: bool = True, **details) -> None:
        step_number = len(self.trace) + 1
        self.trace.append({"step": step_number, "kind": kind, "title": title, "ok": ok, **details})

    def add_tokens(self, step: LLMStep) -> None:
        if step.prompt_tokens is None:
            return
        self.prompt_tokens = (self.prompt_tokens or 0) + step.prompt_tokens
        self.completion_tokens = (self.completion_tokens or 0) + (step.completion_tokens or 0)


@dataclass
class AgentResult:
    run_id: int
    answer: AgentAnswer
    state: RunState
    mode: str
    model: str
    latency_ms: float
    estimated_cost_usd: float
