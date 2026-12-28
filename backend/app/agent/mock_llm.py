"""An offline replacement for the LLM, based on simple rules.

It has the same methods as OpenAILLM and goes through the same loop, tools, search and logging. Only
the "thinking" is replaced:
- mock_rules.py chooses the tools with keywords,
- mock_answers.py writes the answer with text templates.

Like a real LLM, it has no memory. In every step it reads the whole conversation again.
"""

import json
import re

from app.agent.mock_answers import insufficient, write_answer
from app.agent.mock_rules import choose_action, plan_tools, simplify
from app.agent.prompts import CONTEXT_PREFIX
from app.agent.schemas import LLMStep, ToolCall

# What to look for in the playbooks once we know which action fits.
ACTION_SEARCHES = {
    "check_in_call": "choosing the right retention action check-in call",
    "training_session": "training session for low usage and falling logins",
    "support_escalation": "support escalation steps for negative support tickets",
    "payment_assistance": "payment assistance after repeated failed payments",
    "renewal_offer": "renewal timeline value review meeting",
}


class MockLLM:
    mode = "mock"
    model = "mock-rules-v1"

    def next_step(self, messages: list[dict], allow_tools: bool) -> LLMStep:
        question, context, results = read_messages(messages)

        for result in results.values():
            if "error" in result:
                return LLMStep(answer=insufficient(result["error"]))

        if allow_tools:
            for tool in plan_tools(question, context):
                if tool not in results:  # the next planned tool that did not run yet
                    arguments = build_arguments(tool, question, context, results)
                    call_id = f"call_{len(results) + 1}"
                    return LLMStep(tool_calls=[ToolCall(call_id, tool, json.dumps(arguments))])

        return LLMStep(answer=write_answer(question, context, results))

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return 0.0


def read_messages(messages: list[dict]) -> tuple[str, dict, dict]:
    """Find the question, the context, and the result of every tool used so far."""
    question = ""
    context = {}
    tool_names = {}  # call id -> tool name
    results = {}  # tool name -> result

    for message in messages:
        role = message["role"]
        content = message["content"]
        if role == "user":
            question = content
        elif role == "system" and content.startswith(CONTEXT_PREFIX):
            context = json.loads(content.removeprefix(CONTEXT_PREFIX))
        elif role == "assistant":
            for call in message["tool_calls"]:
                tool_names[call["id"]] = call["function"]["name"]
        elif role == "tool":
            # A tool message has only the call id, so we look up the name that belongs to it.
            name = tool_names[message["tool_call_id"]]
            results[name] = json.loads(content)
    return question, context, results


def build_arguments(tool: str, question: str, context: dict, results: dict) -> dict:
    text = simplify(question)

    if tool == "get_high_risk_customers":
        limit = find_number(r"(?:top|list|show|which) (\d+)", text, default=5, smallest=1, largest=20)
        return {"limit": limit, "min_risk": 0.6}

    if tool == "search_knowledge_base":
        if "predict_churn" in results:  # the question is about an action for one customer
            action = choose_action(text, results["get_customer_profile"])
            return {"query": ACTION_SEARCHES[action]}
        return {"query": question[:300]}

    # All other tools are about one customer.
    arguments = {"customer_id": context["customer"]["id"]}
    if tool == "get_customer_trends":
        arguments["days"] = find_number(r"(\d+) days?", text, default=30, smallest=7, largest=180)
    if tool == "draft_retention_action":
        arguments["action_type"] = choose_action(text, results["get_customer_profile"])
    return arguments


def find_number(pattern: str, text: str, default: int, smallest: int, largest: int) -> int:
    """Read a number like the 30 in "last 30 days" and keep it inside the range the tool accepts."""
    match = re.search(pattern, text)
    if match is None:
        return default
    number = int(match[1])
    return max(smallest, min(number, largest))
