"""Stream microphone audio to Gnani and play replies. Use headphones to avoid echo."""

import asyncio

from llama_index.voice_agents.gnani import AudioDevice, GnaniVoiceAgent


async def speak(agent: GnaniVoiceAgent, audio: AudioDevice) -> None:
    while True:
        await agent.send(await audio.read())


async def main() -> None:
    audio = AudioDevice()
    async with GnaniVoiceAgent(
        on_audio=audio.play, on_interrupt=audio.interrupt
    ) as agent:
        with audio:
            print("Streaming microphone audio to Gnani. Press Ctrl+C to stop.")
            async with asyncio.TaskGroup() as group:
                group.create_task(speak(agent, audio))
                while True:
                    reply = await agent.next_reply()
                    print("You:", reply.transcript)
                    print("Agent:", reply.text)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
