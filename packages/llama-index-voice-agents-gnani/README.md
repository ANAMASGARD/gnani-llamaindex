![Gnani.ai × LlamaIndex](https://raw.githubusercontent.com/ANAMASGARD/gnani-llamaindex/main/docs/assets/gnani-llamaindex.png)

# Gnani voice agents for LlamaIndex

`GnaniVoiceAgent` implements LlamaIndex’s `BaseVoiceAgent`. It combines Prisma v2.5 or v3.0 speech recognition, Evon v3.5 chat and tools, and Timbre v2.5 or v3.0 speech synthesis. Each agent keeps its own conversation history.

Set `GNANI_API_KEY` in the environment or pass `api_key` to the constructor. From a [source checkout](https://github.com/ANAMASGARD/gnani-llamaindex), run `uv sync --all-packages`. Requests consume Gnani credits and send the selected audio, messages and tool results to Gnani.

## Ask a question from a file

```python
import asyncio
import wave
from llama_index.voice_agents.gnani import GnaniVoiceAgent


async def main():
    agent = GnaniVoiceAgent(transport="sse")
    reply = await agent.respond_to_file("question.wav")
    print(reply.transcript, reply.text)
    with wave.open("answer.wav", "wb") as out:
        out.setparams((1, 2, reply.sample_rate, 0, "NONE", ""))
        out.writeframes(reply.audio)
    follow_up = await agent.respond("Summarize that in five words.")
    print(follow_up.text)


asyncio.run(main())
```

File input uses Prisma REST for clips up to 30 seconds. For longer recordings use `GnaniAudioReader.load_data(..., batch=True)` from the companion reader package. File and text turns do not require a live microphone session.

## Stream raw audio

```python
import asyncio
from pathlib import Path
from llama_index.voice_agents.gnani import GnaniVoiceAgent


async def main():
    async with GnaniVoiceAgent() as agent:
        await agent.send(Path("question.pcm").read_bytes(), commit=True)
        reply = await asyncio.wait_for(agent.next_reply(), timeout=90)
        print(reply.transcript, reply.text)
        Path("answer.pcm").write_bytes(reply.audio)


asyncio.run(main())
```

Input and output use mono signed 16-bit little-endian PCM at 16 kHz by default. Convert a file with `ffmpeg -i question.wav -ar 16000 -ac 1 -f s16le question.pcm`. For continuous input, send sample-aligned chunks as they arrive. Prisma detects pauses and the agent responds to final transcripts. Use `commit=True` to pad and flush a final partial frame. Silence may produce no transcript, so use an application timeout.

The async context calls `start()` and `stop()`. Read one `next_reply()` per completed turn. Supply an async `on_audio(chunk)` callback for playback during synthesis and a synchronous `on_interrupt()` callback to clear buffered output when new speech starts. Call `await agent.interrupt()` to cancel a reply explicitly. Interruption cannot undo an executed tool. Only completed user and assistant turns enter `export_messages()`. Use `export_events()` for transcript, tool, interruption and reply events. Create a new instance for each user.

## Models, voices and tools

- `stt_model` defaults to `prisma-v3.0` with `language_code="indic-auto"`. Prisma v2.5 defaults to `en-IN`. Adjust `min_silence_ms` for turn detection.
- `tts_model` defaults to `timbre-v3.0` with Shivani. Timbre v2.5 defaults to Devika. Select a [compatible voice](https://docs.gnani.ai/api/TTS/available-voices) using `voice` and a language using `tts_language` (default `auto`).
- Select `transport="websocket"` (default), `"sse"` or `"rest"` for synthesis. Evon completes its text response before synthesis begins. REST returns one audio buffer. SSE and WebSocket deliver chunks. Timbre accepts up to 2,048 characters per request.
- Override `system_prompt` and pass trusted LlamaIndex tools in `tools=[...]`. The agent executes selected tools automatically for up to three rounds. Set `tool_required=True` with one tool to require a lookup before answering. Set the tool’s `metadata.return_direct = True` to speak its result verbatim. The [retrieval example](https://github.com/ANAMASGARD/gnani-llamaindex/blob/main/examples/voice.py) uses a `RetrieverTool` over a local index.
- The standalone `PrismaStream` exposes `aconnect()`, `send()`, `receive()` and `close()`. The standalone `Timbre` exposes `await synthesize(text)` and `async for chunk in stream(text)`. Both read `GNANI_BASE_URL` (default `https://api.vachana.ai`) and their respective `GNANI_STT_MODEL` or `GNANI_TTS_MODEL` defaults.

## Local devices

The [microphone example](https://github.com/ANAMASGARD/gnani-llamaindex/blob/main/examples/microphone.py) uses `AudioDevice`, the optional `audio` extra and PortAudio. From a checkout, install PortAudio and run `uv sync --all-packages --all-extras` followed by `uv run --no-sync python examples/microphone.py`. Wear headphones to prevent feedback. Press Ctrl+C to stop streaming.
