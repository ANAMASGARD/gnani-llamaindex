"""Opt-in requests to the Gnani API. These consume account credits."""

import os

import pytest
from llama_index.core.llms import ChatMessage
from llama_index.core.tools import FunctionTool
from llama_index.llms.gnani import Gnani

pytestmark = pytest.mark.skipif(
    os.getenv("GNANI_LIVE_TESTS") != "1", reason="Set GNANI_LIVE_TESTS=1 to run"
)

QUESTION = "What is 20 plus 22? Reply only with the digits."
MESSAGES = [ChatMessage(role="user", content=QUESTION)]


@pytest.fixture
def llm() -> Gnani:
    return Gnani(reasoning_effort="none", max_tokens=128)


def test_chat(llm: Gnani) -> None:
    assert "42" in (llm.chat(MESSAGES).message.content or "")
    assert "42" in "".join(chunk.delta or "" for chunk in llm.stream_chat(MESSAGES))


async def test_async_chat(llm: Gnani) -> None:
    assert "42" in ((await llm.achat(MESSAGES)).message.content or "")
    stream = await llm.astream_chat(MESSAGES)
    assert "42" in "".join([chunk.delta or "" async for chunk in stream])


def lookup(order_id: str) -> str:
    """Return the delivery code for an order."""
    assert order_id == "ABC123"
    return "8174"


def test_tool_round_trip(llm: Gnani) -> None:
    tool = FunctionTool.from_defaults(fn=lookup)
    question = ChatMessage(
        role="user",
        content="Look up the delivery code for order ABC123. Reply only with the code.",
    )
    response = llm.chat_with_tools([tool], user_msg=question, tool_required=True)
    (call,) = llm.get_tool_calls_from_response(response)
    assert call.tool_name == "lookup"
    output = tool.call(**call.tool_kwargs)
    result = ChatMessage(
        role="tool",
        content=output.content,
        additional_kwargs={"tool_call_id": call.tool_id},
    )
    answer = llm.chat([question, response.message, result])
    assert "8174" in (answer.message.content or "")
