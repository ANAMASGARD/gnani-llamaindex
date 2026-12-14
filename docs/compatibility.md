# Gnani and LlamaIndex API compatibility

These notes map the documented interfaces. They do not establish which features are implemented or tested live.

## Evon v3.5

Configure [LlamaIndex OpenAILike](https://github.com/run-llama/llama_index/blob/main/llama-index-integrations/llms/llama-index-llms-openai-like/llama_index/llms/openai_like/base.py) with `api_base="https://api.vachana.ai/v1"`, `model="evon-v3.5"`, `is_chat_model=True` and `is_function_calling_model=True`. Route plain prompts through chat too. [Evon](https://docs.gnani.ai/api/LLM/overview) accepts the Gnani key as a bearer token or in `X-API-Key-ID`. Its [only endpoint](https://docs.gnani.ai/api/LLM/openai-compatibility) is `POST /v1/chat/completions`.

- Budget for both input and output. Free and Pay-as-you-go allow 65,536 tokens combined and at most 16,384 output tokens. Enterprise supports a 128K context. [Plan limits](https://docs.gnani.ai/api/LLM/limits)
- Request one answer (`n=1`). With multiple tools, choose `auto` or name a function. Evon accepts `tool_choice="required"` only for a single tool. It also supports JSON objects and JSON schemas via `response_format`. [OpenAI compatibility](https://docs.gnani.ai/api/LLM/openai-compatibility)
- Thinking is enabled by default and counts toward the output budget. Set `reasoning_effort="none"` for faster voice replies. Forward only answer text from `delta.content` to speech synthesis. Ignore empty content and keep `delta.reasoning` separate. [Thinking](https://docs.gnani.ai/api/LLM/thinking) · [Streaming](https://docs.gnani.ai/api/LLM/streaming)

## Prisma speech recognition

For recordings, return a [LlamaIndex Document per transcript through BaseReader](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/readers/base.py). For conversations, pass each final utterance to [achat or astream_chat](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/base/llms/base.py).

| Input | Gnani API contract |
| --- | --- |
| Clip up to 30 seconds | [POST /stt/v3](https://docs.gnani.ai/api/STT/speech-to-text) takes multipart `audio_file` and returns `transcript`. Explicitly select `prisma-v3.0` for automatic language detection with `language_code=indic-auto`. [Prisma models](https://docs.gnani.ai/api/STT/overview) |
| Long or multiple recordings | [Batch jobs](https://docs.gnani.ai/api/STTBatch/Introduction) require a separate start call after creation. Poll status, list file results and download each completed file’s `transcript_url` for `full_transcript` and `segments`. |
| Live audio | [wss://api.vachana.ai/stt/v3/stream](https://docs.gnani.ai/api/STT/stt-websocket) takes settings in the handshake headers. Send exactly 1,024 bytes per binary frame of raw mono signed 16-bit little-endian PCM at the configured rate. Wait for `transcript` before answering. The earlier `processing` event only acknowledges speech. |

## Timbre speech synthesis

Choose the transport according to how the application consumes audio.

| Transport | Response handling |
| --- | --- |
| [POST /api/v1/tts/inference](https://docs.gnani.ai/api/TTS/tts-inference) | Read the binary response in the requested `audio_config.container` format. |
| [POST /api/v1/tts/sse](https://docs.gnani.ai/api/TTS/tts-sse) | Parse the JSON in each SSE data field, decode base64 `audio` chunks in order and stop at `complete`. |
| [wss://api.vachana.ai/api/v1/tts](https://docs.gnani.ai/api/TTS/tts-websocket) | Authenticate with `X-API-Key-ID` during the handshake. Decode base64 audio until `complete` or `is_final`. The adapter closes the socket after each utterance. |
