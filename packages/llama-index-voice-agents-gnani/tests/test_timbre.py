import asyncio
import json
import os
from unittest.mock import AsyncMock, patch

import pytest
import respx
from llama_index.voice_agents.gnani import Timbre

URL = "https://api.vachana.ai/api/v1/tts"


@respx.mock
async def test_rest():
    route = respx.post(URL + "/inference").respond(content=b"ab")
    assert await Timbre(api_key="key", transport="rest").synthesize("hello") == b"ab"
    request = route.calls.last.request
    assert request.headers["X-API-Key-ID"] == "key"
    assert json.loads(request.content)["audio_config"]["container"] == "raw"


@respx.mock
async def test_sse():
    route = respx.post(URL + "/sse")
    headers = {"content-type": "text/event-stream"}
    data = 'event: chunk\ndata: {"audio":"YWI="}\n\n'
    route.respond(
        text=data + 'event: complete\ndata: {"is_final":true}\n\n', headers=headers
    )
    tts = Timbre(api_key="key", transport="sse")
    assert await tts.synthesize("hello") == b"ab"
    route.respond(text=data, headers=headers)
    with pytest.raises(RuntimeError, match="before completion"):
        await tts.synthesize("hello")


async def test_websocket():
    with patch("llama_index.voice_agents.gnani.timbre.connect") as connect:
        ws = AsyncMock()
        connect.return_value.__aenter__.return_value = ws
        ws.recv.side_effect = [
            '{"type":"audio","data":{"audio":"YWI="}}',
            '{"type":"complete","data":{"audio":"Y2Q="}}',
            '{"type":"error","message":"invalid voice"}',
        ]
        tts = Timbre(api_key="key")
        assert await tts.synthesize("hello") == b"abcd"
        with pytest.raises(RuntimeError, match="invalid voice"):
            await tts.synthesize("hello")
        assert connect.return_value.__aexit__.await_count == 2


def test_voice_validation():
    with pytest.raises(ValueError, match="voice"):
        Timbre(api_key="test", model="timbre-v3.0", voice="Devika")


@pytest.mark.skipif(
    os.getenv("GNANI_LIVE_TESTS") != "1", reason="Requires Gnani credits"
)
@pytest.mark.parametrize("transport", ["rest", "sse", "websocket"])
@pytest.mark.parametrize("model", ["timbre-v2.5", "timbre-v3.0"])
async def test_live_timbre(model, transport):
    await asyncio.sleep(1.1)
    audio = await Timbre(model=model, transport=transport, language="en-IN").synthesize(
        "The capital of India is New Delhi."
    )
    assert len(audio) > 16000 and len(audio) % 2 == 0
    assert not audio.startswith(b"RIFF") and any(audio)
