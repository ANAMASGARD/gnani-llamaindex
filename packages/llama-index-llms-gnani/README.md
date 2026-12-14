![Gnani.ai × LlamaIndex](https://raw.githubusercontent.com/ANAMASGARD/gnani-llamaindex/main/docs/assets/gnani-llamaindex.png)

# Gnani Evon for LlamaIndex

Use Evon v3.5 through LlamaIndex’s OpenAILike interface. From the repository root, run `uv sync --all-packages` and set `GNANI_API_KEY` in your shell. Run the examples with the workspace Python interpreter.

## Chat and streaming

```python
from llama_index.core.llms import ChatMessage
from llama_index.llms.gnani import Gnani

llm = Gnani(reasoning_effort="none")
messages = [ChatMessage(role="user", content="Say good morning in Hindi.")]
print(llm.chat(messages).message.content)

for chunk in llm.stream_chat(messages):
    print(chunk.delta or "", end="", flush=True)
```

For a single prompt, use `llm.complete(prompt)` or `llm.stream_complete(prompt)`. Both use Chat Completions. For async applications, await `achat`, `acomplete`, `astream_chat` or `astream_complete`.

```python
async def stream_reply():
    async for chunk in await llm.astream_chat(messages):
        yield chunk.delta or ""
```

## Tools

```python
from llama_index.core.tools import FunctionTool


def delivery_day(order_id: str) -> str:
    """Look up the delivery day for an order."""
    return {"ABC123": "Friday"}.get(order_id, "Unknown order")


tool = FunctionTool.from_defaults(fn=delivery_day)
response = llm.predict_and_call(
    [tool], user_msg="When will order ABC123 arrive?", tool_required=True
)
print(response.response)
```

Use `chat_with_tools` or `achat_with_tools` and `get_tool_calls_from_response` to review arguments before executing a tool yourself. Evon requires exactly one tool for `tool_choice="required"`. When offering multiple tools, use automatic selection or pass a function name as `tool_choice`.

## Configuration

- `api_key` overrides `GNANI_API_KEY`. The client uses bearer authentication. No OpenAI key is needed.
- `api_base` takes a full API base including `/v1`. By default the integration appends `/v1` to `GNANI_BASE_URL` (default `https://api.vachana.ai`) if missing. Only use trusted endpoints.
- `model` overrides `GNANI_LLM_MODEL` (default `evon-v3.5`). The default context window is 65,536 tokens. Set `context_window` to match your plan.
- [Thinking](https://docs.gnani.ai/api/LLM/thinking) is enabled by default and consumes output tokens. Pass `reasoning_effort="none"` for short, low-latency responses.

## Live verification

With the key exported, run the following from the workspace root. The tests consume API credits and exercise sync and async chat, streaming and a complete tool round trip.

```sh
GNANI_LIVE_TESTS=1 uv run --no-sync pytest packages/llama-index-llms-gnani/tests/test_live.py
```
