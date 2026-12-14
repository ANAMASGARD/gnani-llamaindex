import asyncio
from unittest.mock import MagicMock, patch

from llama_index.voice_agents.gnani import AudioDevice


async def test_device_callback():
    sd = MagicMock()
    with patch.dict("sys.modules", {"sounddevice": sd}), AudioDevice() as device:
        callback = sd.RawStream.call_args.kwargs["callback"]
        await device.play(b"123456")
        out = bytearray(4)
        callback(b"abcd", out, 2, None, None)
        assert out == b"1234"
        assert await asyncio.wait_for(device.read(), 1) == b"abcd"
        device.interrupt()
        callback(b"efgh", out, 2, None, None)
        assert out == bytes(4)
    sd.RawStream.return_value.__exit__.assert_called_once()
