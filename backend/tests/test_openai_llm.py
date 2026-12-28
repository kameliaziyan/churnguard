"""Test the OpenAI client without network access or a key, by faking the HTTP server."""

import json

import httpx2
import pytest
from openai import OpenAI

from app.agent.openai_llm import OpenAILLM, tool_schema
from app.errors import LLMError
from app.tools.registry import TOOLS

ANSWER = {"status": "answered", "summary": "Hi", "evidence": [], "sources": [], "recommended_action": None}


def make_llm(message: dict, status: int = 200) -> tuple[OpenAILLM, list[dict]]:
    """An OpenAILLM whose HTTP requests are recorded and answered with `message`."""
    requests = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": None, **message}}
        body = {
            "id": "x", "object": "chat.completion", "created": 0, "model": "test", "choices": [choice],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
        }  # fmt: skip
        return httpx2.Response(status, json=body if status == 200 else {"error": {"message": "failed"}})

    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    return OpenAILLM(OpenAI(api_key="test", http_client=http_client, max_retries=0)), requests


def test_tool_schemas_follow_the_strict_mode_rules():
    for tool in TOOLS.values():
        parameters = tool_schema(tool)["function"]["parameters"]
        assert parameters["additionalProperties"] is False
        assert parameters["required"] == list(parameters["properties"])
        assert "default" not in json.dumps(parameters)


def test_tool_call_is_parsed():
    call = {"id": "c1", "type": "function", "function": {"name": "predict_churn", "arguments": '{"customer_id": 1}'}}
    llm, requests = make_llm({"tool_calls": [call]})
    step = llm.next_step([{"role": "user", "content": "Why?"}], allow_tools=True)
    assert (step.tool_calls[0].name, step.tool_calls[0].arguments) == ("predict_churn", '{"customer_id": 1}')
    assert step.answer is None
    assert requests[0]["tool_choice"] == "auto"
    assert len(requests[0]["tools"]) == 6
    assert requests[0]["response_format"]["json_schema"]["strict"] is True


def test_final_answer_is_parsed_and_cost_is_calculated():
    llm, requests = make_llm({"content": json.dumps(ANSWER)})
    step = llm.next_step([{"role": "user", "content": "Hi"}], allow_tools=False)
    assert step.answer.summary == "Hi"
    assert requests[0]["tool_choice"] == "none"
    # 1000 tokens at 0.75 USD and 100 tokens at 4.50 USD per million (the default prices)
    assert llm.estimate_cost(step.prompt_tokens, step.completion_tokens) == pytest.approx(0.0012)


def test_model_refusal_becomes_a_refused_answer():
    llm, _ = make_llm({"refusal": "I cannot help with that."})
    assert llm.next_step([{"role": "user", "content": "Hi"}], allow_tools=True).answer.status == "refused"


@pytest.mark.parametrize(("message", "status"), [({}, 500), ({"content": "not json"}, 200)])
def test_provider_problems_become_llm_errors(message, status):
    llm, _ = make_llm(message, status)
    with pytest.raises(LLMError):
        llm.next_step([{"role": "user", "content": "Hi"}], allow_tools=True)
