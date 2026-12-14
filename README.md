![Gnani.ai × LlamaIndex](docs/assets/gnani-llamaindex.png)

# Gnani AI x LlamaIndex

Community-maintained Python integrations for Gnani AI and LlamaIndex.

The [Evon integration](packages/llama-index-llms-gnani) supports synchronous and asynchronous chat, streaming and tool calls. The [Prisma reader](packages/llama-index-readers-gnani) turns short clips and batch recordings into documents. The voice agent package is a scaffold. See the [API compatibility notes](docs/compatibility.md) for speech interfaces.

## Packages

| Package | Capability |
|---|---|
| llama-index-llms-gnani | Evon LLM |
| llama-index-readers-gnani | Prisma Speech-to-Text |
| llama-index-voice-agents-gnani | End-to-end voice agents |

## Development

Requires Python 3.11+ and uv.

    uv sync --all-packages
    uv run --no-sync pytest

## Roadmap

- [x] Phase 1: Project initialization
- [x] Phase 2: Evon LLM integration
- [x] Phase 3: Prisma REST and Batch transcription
- [ ] Phase 4: Prisma realtime WebSocket STT
- [ ] Phase 5: Timbre REST, SSE and WebSocket TTS
- [ ] Phase 6: Complete LlamaIndex voice agent
- [ ] Phase 7: Integration tests and examples
- [ ] Phase 8: PyPI publication

## Documentation

- Gnani AI: https://docs.gnani.ai/
- LlamaIndex: https://developers.llamaindex.ai/

## License

MIT

This project is an independent community integration.
