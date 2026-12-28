"""The real LLM: OpenAI with tool calling and structured output.

Tool calling: we send a list of tools, and the model answers "call this one with these arguments".
Structured output: the final answer must have exactly the fields of AgentAnswer.
"""

from openai import OpenAI, OpenAIError

from app.agent.guardrails import refusal_answer
from app.agent.schemas import AgentAnswer, LLMStep, ToolCall
from app.config import get_settings
from app.errors import LLMError
from app.tools.registry import TOOLS, Tool


class OpenAILLM:
    mode = "openai"

    def __init__(self, client: OpenAI | None = None):
        """Tests pass their own `client`, so they need no key and no network."""
        settings = get_settings()
        self.model = settings.openai_model
        self.input_price = settings.openai_input_price_per_1m
        self.output_price = settings.openai_output_price_per_1m
        self.client = client or OpenAI(api_key=settings.openai_api_key, timeout=60)

    def next_step(self, messages: list[dict], allow_tools: bool) -> LLMStep:
        completion = self.send_request(messages, allow_tools)
        message = completion.choices[0].message

        step = LLMStep(answer=message.parsed)
        if message.refusal:  # the model itself declined to answer
            step.answer = refusal_answer()
        for call in message.tool_calls or []:
            step.tool_calls.append(ToolCall(call.id, call.function.name, call.function.arguments))
        if completion.usage:
            step.prompt_tokens = completion.usage.prompt_tokens
            step.completion_tokens = completion.usage.completion_tokens
        return step

    def send_request(self, messages: list[dict], allow_tools: bool):
        try:
            return self.client.chat.completions.parse(
                model=self.model,
                messages=messages,
                tools=[tool_schema(tool) for tool in TOOLS.values()],
                tool_choice="auto" if allow_tools else "none",
                parallel_tool_calls=False,  # one tool per step is easier to follow
                response_format=AgentAnswer,
            )
        except OpenAIError as exc:
            raise LLMError(f"The OpenAI request failed ({type(exc).__name__}).") from exc
        except ValueError as exc:  # the reply does not match AgentAnswer
            raise LLMError("OpenAI returned an answer in an unexpected format.") from exc

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        # Prices are given per one million tokens.
        return (prompt_tokens * self.input_price + completion_tokens * self.output_price) / 1_000_000


def tool_schema(tool: Tool) -> dict:
    """Describe a tool in the format that OpenAI expects.

    "strict" makes the model follow the schema exactly. In return, OpenAI wants every field to be
    required and does not accept default values, so we remove what Pydantic adds.
    """
    properties = tool.input_model.model_json_schema()["properties"]
    for field in properties.values():
        field.pop("default", None)
        field.pop("title", None)

    parameters = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    function = {"name": tool.name, "description": tool.description, "strict": True, "parameters": parameters}
    return {"type": "function", "function": function}
