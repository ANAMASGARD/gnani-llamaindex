![Gnani.ai × LlamaIndex](docs/assets/gnani-llamaindex.png)

# Gnani AI × LlamaIndex

Community-maintained Python integrations for chat, audio ingestion and conversational voice agents. The three packages share LlamaIndex’s namespace and use a single Gnani API key.

| Package | Import | Capabilities |
|---|---|---|
| [llama-index-llms-gnani](packages/llama-index-llms-gnani) | `llama_index.llms.gnani.Gnani` | Evon v3.5 chat, streaming, async requests and tool calling |
| [llama-index-readers-gnani](packages/llama-index-readers-gnani) | `llama_index.readers.gnani.GnaniAudioReader` | Prisma v2.5 and v3.0 REST and Batch STT, LlamaIndex documents and speaker segments |
| [llama-index-voice-agents-gnani](packages/llama-index-voice-agents-gnani) | `llama_index.voice_agents.gnani.GnaniVoiceAgent` | Realtime Prisma transcription, Evon with LlamaIndex tools, and Timbre v2.5 or v3.0 speech over REST, SSE or WebSocket |

## Try a voice conversation

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/). From the repository root, create a local environment and set `GNANI_API_KEY` in your shell. Get a key from the [Gnani dashboard](https://app.gnani.ai/voice). Live examples send audio, prompts and any retrieved context to Gnani and consume API credits.

```sh
uv sync --locked --all-packages
uv run --no-sync python examples/voice.py
```

The [voice example](examples/voice.py) generates a question about library hours, streams it to Prisma, requires Evon to retrieve a local LlamaIndex document and writes Timbre’s spoken rendition to `reply.wav`. To ask your own question, pass `--clip question.wav` with a recording up to 30 seconds. To change the destination, use `--output answer.wav`.

For a microphone session, install PortAudio (on Fedora, `sudo dnf install portaudio`), put on headphones and run the following. Audio streams to Gnani until you press Ctrl+C or the session ends.

```sh
uv sync --locked --all-packages --all-extras
uv run --no-sync python examples/microphone.py
```

## Development and testing

```sh
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
MYPYPATH=$(printf '%s:' packages/*gnani) uv run --no-sync mypy --check-untyped-defs packages/*/llama_index packages/*/tests examples
uv run --no-sync pytest
```

Offline tests use local fixtures. To run the full live suite, choose a short English recording you can send to Gnani, use FFmpeg to prepare the same clip as raw PCM, and supply a phrase it contains. Batch jobs can take several minutes. The voice tests also generate their own questions and transcribe a spoken answer.

```sh
ffmpeg -i english.wav -ar 16000 -ac 1 -f s16le english.pcm
GNANI_LIVE_TESTS=1 GNANI_TEST_AUDIO=english.wav GNANI_TEST_PCM=english.pcm \
  GNANI_EXPECT_TEXT="new delhi" uv run --no-sync pytest
```

See [API compatibility](docs/compatibility.md), [the CI workflow](.github/workflows/ci.yml) and [Gnani’s documentation](https://docs.gnani.ai/). This project uses the [MIT license](LICENSE).
