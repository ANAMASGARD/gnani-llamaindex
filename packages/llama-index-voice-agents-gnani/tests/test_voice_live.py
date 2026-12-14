"""Opt-in, paid voice round trips. Only generated speech is sent."""

import asyncio
import os
import wave
from pathlib import Path

import pytest
from llama_index.core import Document, SummaryIndex
from llama_index.core.tools import RetrieverTool
from llama_index.voice_agents.gnani import GnaniVoiceAgent, Timbre

pytestmark = pytest.mark.skipif(
    os.getenv("GNANI_LIVE_TESTS") != "1", reason="Requires Gnani credits"
)


def save_wave(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(pcm)


async def test_voice_retrieval(tmp_path):
    index = SummaryIndex.from_documents(
        [Document(text="The library is closed on Wednesdays.")]
    )
    tool = RetrieverTool.from_defaults(
        index.as_retriever(),
        name="library_hours",
        description="Look up the library opening and closing days.",
    )
    tool.metadata.return_direct = True
    agent = GnaniVoiceAgent(
        tool_required=True,
        tools=[tool],
        language_code="en-IN",
        tts_language="en-IN",
        system_prompt="Use the library_hours tool to answer the question. Reply with one short English sentence naming the day.",
    )
    question = await Timbre(language="en-IN", transport="rest").synthesize(
        "On which day is the library closed?"
    )
    async with agent:
        async with asyncio.timeout(90):
            await agent.send(question, commit=True)
            reply = await agent.next_reply()
    assert "library" in reply.transcript.lower()
    assert "wednesday" in reply.text.lower()
    assert any(e.type_t == "tool" for e in agent.export_events())
    path = tmp_path / "answer.wav"
    save_wave(path, reply.audio)
    (doc,) = await agent.reader.aload_data(path)
    assert "wednesday" in doc.text.lower()


async def test_rest_and_history(tmp_path):
    agent = GnaniVoiceAgent(
        stt_model="prisma-v2.5",
        tts_model="timbre-v2.5",
        transport="sse",
        tts_language="en-IN",
        system_prompt="Answer in a short English sentence.",
    )
    path = tmp_path / "question.wav"
    save_wave(path, await agent.tts.synthesize("What is the capital of India?"))
    reply = await agent.respond_to_file(path)
    assert "delhi" in reply.text.lower() and reply.audio
    follow_up = await agent.respond("Repeat the name of that city.")
    assert "delhi" in follow_up.text.lower() and follow_up.audio
    assert len(agent.export_messages()) == 4
