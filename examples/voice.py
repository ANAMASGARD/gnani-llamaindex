"""Ask a spoken question about a local document and save the spoken answer."""

import argparse
import asyncio
import wave
from pathlib import Path

from llama_index.core import Document, SummaryIndex
from llama_index.core.tools import RetrieverTool
from llama_index.voice_agents.gnani import GnaniVoiceAgent, Timbre, VoiceReply


async def library_demo() -> VoiceReply:
    index = SummaryIndex.from_documents(
        [Document(text="The library is closed on Wednesdays.")]
    )
    hours = RetrieverTool.from_defaults(
        index.as_retriever(),
        name="library_hours",
        description="Look up library opening hours and closing days.",
    )
    hours.metadata.return_direct = True
    agent = GnaniVoiceAgent(
        tool_required=True,
        tools=[hours],
        system_prompt="Use library_hours to answer in one short sentence.",
    )
    question = await Timbre(transport="rest").synthesize(
        "Which day is the library closed?"
    )
    async with agent, asyncio.timeout(90):
        await agent.send(question, commit=True)
        return await agent.next_reply()


async def main(output: Path, clip: Path | None) -> None:
    if clip:
        reply = await GnaniVoiceAgent().respond_to_file(clip)
    else:
        reply = await library_demo()
    print("You:", reply.transcript)
    print("Agent:", reply.text)
    with wave.open(str(output), "wb") as wav:
        wav.setparams((1, 2, reply.sample_rate, 0, "NONE", ""))
        wav.writeframes(reply.audio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clip",
        type=Path,
        help="Use a short local recording instead of a generated question.",
    )
    parser.add_argument("--output", type=Path, default=Path("reply.wav"))
    args = parser.parse_args()
    asyncio.run(main(args.output, args.clip))
