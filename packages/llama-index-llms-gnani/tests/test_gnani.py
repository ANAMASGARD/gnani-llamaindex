import json

import httpx
import pytest
import respx
from llama_index.core.llms import ChatMessage
from llama_index.core.tools import FunctionTool
from llama_index.llms.gnani import Gnani
from llama_index.llms.openai_like import OpenAILike

URL = "https://api.vachana.ai/v1/chat/completions"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("GNANI_API_KEY", "GNANI_BASE_URL", "GNANI_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)


def test_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    with pytest.raises(ValueError, match="GNANI_API_KEY"):
        Gnani()
    monkeypatch.setenv("GNANI_API_KEY", "from-env")
    monkeypatch.setenv("GNANI_BASE_URL", "https://example.org/v1/")
    llm = Gnani()
    assert llm.api_base == "https://example.org/v1"
    assert llm.api_key == "from-env"
    assert "from-env" not in repr(llm)
    assert "from-env" not in str(llm.to_dict())
    assert "from-env" not in str(llm.to_payload())


@respx.mock
def test_completion_uses_chat(monkeypatch):
    monkeypatch.setenv("GNANI_API_KEY", "from-env")
    llm = Gnani(http_client=httpx.Client(), api_key="explicit", reasoning_effort="none")
    assert isinstance(llm, OpenAILike)
    assert llm.metadata.is_chat_model and llm.metadata.is_function_calling_model
    assert llm.metadata.context_window == 65_536
    route = respx.post(URL).respond(
        json={
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "Hello"}}
            ]
        }
    )
    assert llm.complete("Hi").text == "Hello"
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer explicit"
    body = json.loads(request.content)
    assert body["model"] == "evon-v3.5"
    assert body["messages"] == [{"role": "user", "content": "Hi"}]
    assert body["reasoning_effort"] == "none"
    assert body["stream"] is False


@respx.mock
async def test_async_stream():
    chunks = [
        {"role": "assistant", "reasoning": "internal"},
        {"content": "New "},
        {"content": "Delhi"},
    ]
    data = "".join(
        "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n"
        for delta in chunks
    )
    route = respx.post(URL).respond(
        text=data + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"}
    )
    stream = await Gnani(
        api_key="test", async_http_client=httpx.AsyncClient()
    ).astream_chat([ChatMessage(role="user", content="Capital?")])
    assert "".join([chunk.delta or "" async for chunk in stream]) == "New Delhi"
    assert json.loads(route.calls.last.request.content)["stream"] is True


def price(item: str) -> int:
    """Look up an item's price."""
    return 12


@respx.mock
async def test_function_call():
    tool = FunctionTool.from_defaults(fn=price)
    llm = Gnani(api_key="test", async_http_client=httpx.AsyncClient())
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "price", "arguments": '{"item":"tea"}'},
            }
        ],
    }
    route = respx.post(URL).respond(
        json={
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]
        }
    )
    response = await llm.achat_with_tools(
        [tool], user_msg="How much is tea?", tool_required=True
    )
    (call,) = llm.get_tool_calls_from_response(response)
    assert call.tool_name == "price"
    assert call.tool_kwargs == {"item": "tea"}
    body = json.loads(route.calls.last.request.content)
    assert body["tool_choice"] == "required"
    assert body["tools"][0]["function"]["name"] == "price"
    with pytest.raises(ValueError, match="exactly one"):
        llm.chat_with_tools([tool, tool], user_msg="Price?", tool_required=True)
    assert route.call_count == 1
