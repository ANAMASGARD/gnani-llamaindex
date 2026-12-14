import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from llama_index.core.llms import ChatMessage, ChatResponse
from llama_index.core.voice_agents import BaseVoiceAgent
from llama_index.voice_agents.gnani import GnaniVoiceAgent


async def chunks(text):
    yield b"ab"
    yield b"cd"


@pytest.fixture
def agent():
    agent = GnaniVoiceAgent(api_key="test")
    agent.llm = AsyncMock()
    agent.llm.achat.return_value = ChatResponse(
        message=ChatMessage(role="assistant", content="Hello")
    )
    agent.tts = Mock(stream=chunks, sample_rate=16000)
    agent.prisma = AsyncMock()
    return agent


async def test_history_and_streaming(agent):
    assert issubclass(GnaniVoiceAgent, BaseVoiceAgent)
    audio = []

    async def sink(data):
        audio.append(data)

    agent.on_audio = sink
    result = await agent.respond("Hi")
    assert result.audio == b"abcd" and audio == [b"ab", b"cd"]
    await agent.respond("Again")
    assert [m.content for m in agent.llm.achat.call_args.args[0][1:]] == [
        "Hi",
        "Hello",
        "Again",
    ]
    assert [e.type_t for e in agent.export_events()] == ["reply", "reply"]


async def test_barge_in(agent):
    events: asyncio.Queue[dict[str, str]] = asyncio.Queue()
    agent.prisma.receive.side_effect = events.get
    started = asyncio.Event()
    closed = asyncio.Event()

    async def interrupted(text):
        try:
            started.set()
            await asyncio.Event().wait()
            yield b"never"
        finally:
            closed.set()

    agent.tts.stream = interrupted
    agent.on_interrupt = Mock()
    async with asyncio.timeout(3), agent:
        await events.put({"type": "processing"})
        await events.put({"type": "transcript", "text": "cancel this"})
        await started.wait()
        await events.put({"type": "speech_start"})
        await closed.wait()
        agent.tts = Mock(stream=chunks, sample_rate=16000)
        await events.put({"type": "transcript", "text": "new question"})
        reply = await agent.next_reply()
        assert reply.transcript == "new question"
        assert [m.content for m in agent.export_messages()] == ["new question", "Hello"]
        assert "interrupted" in [e.type_t for e in agent.export_events()]
        agent.on_interrupt.assert_called_once()
    agent.prisma.close.assert_awaited_once()


async def test_error_reaches_waiter(agent):
    agent.prisma.receive.side_effect = RuntimeError("connection lost")
    async with asyncio.timeout(3), agent:
        with pytest.raises(RuntimeError, match="connection lost"):
            await agent.next_reply()


async def test_failed_turn_preserves_history(agent):
    agent.llm.achat.side_effect = RuntimeError("quota")
    events: asyncio.Queue[dict[str, str]] = asyncio.Queue()
    agent.prisma.receive.side_effect = events.get
    async with asyncio.timeout(3), agent:
        await events.put({"type": "transcript", "text": "Hi"})
        with pytest.raises(RuntimeError, match="quota"):
            await agent.next_reply()
        assert not agent.export_messages()


async def test_required_tool_speaks_verbatim():
    from llama_index.core.llms.llm import ToolSelection
    from llama_index.core.tools import FunctionTool

    def hours() -> str:
        """Look up opening hours."""
        return "Closed Wednesday"

    tool = FunctionTool.from_defaults(fn=hours, return_direct=True)
    agent = GnaniVoiceAgent(api_key="test", tools=[tool], tool_required=True)
    llm = Mock()
    llm.achat_with_tools = AsyncMock()
    llm.get_tool_calls_from_response.return_value = [
        ToolSelection(tool_id="1", tool_name="hours", tool_kwargs={})
    ]
    agent.llm = llm
    agent.tts = Mock(stream=chunks, sample_rate=16000)
    reply = await agent.respond("When is the library closed?")
    assert reply.text == "Closed Wednesday"
    assert llm.achat_with_tools.call_args.kwargs["tool_required"]
    llm.get_tool_calls_from_response.return_value = []
    with pytest.raises(RuntimeError, match="skipped"):
        await agent.respond("When?")
