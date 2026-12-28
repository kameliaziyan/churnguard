"""The agent loop: ask the LLM, run the tool it wants, show it the result, repeat.

safety check -> find the customer -> [LLM -> tool] at most 6 steps -> check the answer -> log the run
"""

import json
import time

from app.agent.context import resolve_context
from app.agent.guardrails import enforce_grounding, insufficient_answer, looks_like_injection, refusal_answer
from app.agent.mock_llm import MockLLM
from app.agent.openai_llm import OpenAILLM
from app.agent.prompts import first_messages
from app.agent.run_log import save_run
from app.agent.schemas import AgentAnswer, AgentResult, RunState, Source, ToolCall
from app.config import get_settings
from app.db import read_only_session
from app.tools.registry import ToolResult, execute_tool

MAX_TRACE_OUTPUT_CHARS = 1500


def get_llm():
    """Both classes have the same methods, so the loop does not need to know which one it uses."""
    if get_settings().use_openai:
        return OpenAILLM()
    return MockLLM()


def run_agent(question: str, customer_id: int | None = None, source: str = "api", llm=None) -> AgentResult:
    """Answer one question and log the run. Tests can pass their own fake `llm`."""
    if llm is None:
        llm = get_llm()
    state = RunState()
    started = time.perf_counter()

    try:
        answer = answer_question(question, customer_id, llm, state)
    except Exception as exc:
        # Log failed runs too, because those are the ones we need to look at. Then pass the error on.
        error = f"{type(exc).__name__}: {exc}"
        save_run(question, source, llm, state, milliseconds_since(started), run_cost(llm, state), error=error)
        raise

    latency_ms = milliseconds_since(started)
    cost = run_cost(llm, state)
    run_id = save_run(question, source, llm, state, latency_ms, cost, answer=answer)
    return AgentResult(run_id, answer, state, llm.mode, llm.model, latency_ms, cost)


def answer_question(question: str, customer_id: int | None, llm, state: RunState) -> AgentAnswer:
    if looks_like_injection(question):
        state.add_trace("guardrail", "Blocked: the question tries to change the rules", ok=False)
        return refusal_answer()

    with read_only_session() as session:
        context = resolve_context(session, question, customer_id)
    if context.customer:
        state.customer = context.customer
        state.add_trace("context", f"Customer: {context.customer.name} (id {context.customer.id})")

    # The LLM has no memory. In every step we send the whole conversation again, and it grows with
    # each tool call and each tool result.
    messages = first_messages(question, context)
    max_steps = get_settings().agent_max_steps

    for step_number in range(1, max_steps + 1):
        # The step limit stops an LLM that repeats itself forever. In the last step, tools are
        # switched off, so the LLM must answer with what it has.
        tools_allowed = step_number < max_steps
        step = llm.next_step(messages, allow_tools=tools_allowed)
        state.add_tokens(step)

        if step.tool_calls and tools_allowed:
            messages.append(tool_call_message(step.tool_calls))
            for call in step.tool_calls:
                result = run_tool(call, state)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result.data)})
        elif step.answer:
            state.add_trace("answer", f"Final answer ({step.answer.status})")
            return enforce_grounding(step.answer, state.found_sources, state.successful_tools)
        else:
            break  # no answer, and no tool call that we may run

    state.add_trace("answer", "Stopped without an answer", ok=False)
    return insufficient_answer("I could not finish this within the step limit. Please ask a more specific question.")


def tool_call_message(tool_calls: list[ToolCall]) -> dict:
    """Repeat the LLM's own request in the format that OpenAI expects."""
    calls = []
    for call in tool_calls:
        function = {"name": call.name, "arguments": call.arguments}
        calls.append({"id": call.id, "type": "function", "function": function})
    return {"role": "assistant", "content": None, "tool_calls": calls}


def run_tool(call: ToolCall, state: RunState) -> ToolResult:
    """Run one tool and remember what happened."""
    if call.name == "draft_retention_action" and state.draft_id is not None:
        result = ToolResult(ok=False, data={"error": "Only one draft per question is allowed."}, latency_ms=0.0)
    else:
        result = execute_tool(call.name, call.arguments)

    state.tools_used.append(call.name)
    if result.ok:
        state.successful_tools += 1
        remember_result(call.name, result.data, state)

    output = json.dumps(result.data, ensure_ascii=False)
    if len(output) > MAX_TRACE_OUTPUT_CHARS:
        output = output[:MAX_TRACE_OUTPUT_CHARS] + " ..."
    state.add_trace("tool", call.name, result.ok, input=call.arguments, output=output, latency_ms=result.latency_ms)
    return result


def remember_result(tool_name: str, data: dict, state: RunState) -> None:
    if tool_name == "search_knowledge_base":
        for chunk in data["results"]:
            state.found_sources.append(Source(title=chunk["title"], section=chunk["section"]))
    if tool_name == "draft_retention_action":
        state.draft_id = data["draft_id"]


def milliseconds_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def run_cost(llm, state: RunState) -> float:
    return llm.estimate_cost(state.prompt_tokens or 0, state.completion_tokens or 0)
