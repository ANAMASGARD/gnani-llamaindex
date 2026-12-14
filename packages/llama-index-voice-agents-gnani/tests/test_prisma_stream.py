import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from llama_index.voice_agents.gnani import PrismaStream


async def test_pacing_and_commit():
    ws = AsyncMock()
    ws.recv.return_value = '{"type":"connected"}'
    with patch(
        "llama_index.voice_agents.gnani.prisma.connect", AsyncMock(return_value=ws)
    ) as connect:
        stream = PrismaStream(api_key="test")
        await stream.aconnect()
        headers = connect.call_args.kwargs["additional_headers"]
        assert headers["language_code"] == "indic-auto"
        await stream.send(b"a" * 100)
        ws.send.assert_not_awaited()
        await stream.send(b"b" * 1000, commit=True)
        first, last, commit = [c.args[0] for c in ws.send.await_args_list]
        assert first == b"a" * 100 + b"b" * 924
        assert last == b"b" * 76 + bytes(948)
        assert json.loads(commit) == {"type": "commit"}
        with pytest.raises(ValueError):
            await stream.send(b"x")
        await stream.close()
        ws.close.assert_awaited_once()


async def test_handshake_error():
    ws = AsyncMock()
    ws.recv.return_value = '{"type":"error","message":"bad language"}'
    with patch(
        "llama_index.voice_agents.gnani.prisma.connect", AsyncMock(return_value=ws)
    ):
        stream = PrismaStream(api_key="test")
        with pytest.raises(RuntimeError, match="bad language"):
            await stream.aconnect()
        ws.close.assert_awaited_once()
        assert stream.ws is None


@pytest.mark.skipif(
    os.getenv("GNANI_LIVE_TESTS") != "1" or not os.getenv("GNANI_TEST_PCM"),
    reason="Requires live PCM fixture",
)
@pytest.mark.parametrize("model", ["prisma-v2.5", "prisma-v3.0"])
async def test_live_stream(model):
    stream = PrismaStream(model=model)
    await stream.aconnect()
    try:
        async with asyncio.timeout(30):
            await stream.send(
                Path(os.environ["GNANI_TEST_PCM"]).read_bytes(), commit=True
            )
            while True:
                event = await stream.receive()
                if event["type"] == "transcript":
                    assert event["text"].strip()
                    assert (
                        os.getenv("GNANI_EXPECT_TEXT", "").casefold()
                        in event["text"].casefold()
                    )
                    break
    finally:
        await stream.close()
