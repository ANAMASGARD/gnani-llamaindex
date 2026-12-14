import asyncio
import json
import os
from typing import Any

from llama_index.core.voice_agents.websocket import BaseVoiceAgentWebsocket
from websockets.asyncio.client import connect

from ._config import credentials

FRAME_BYTES = 1024


class PrismaStream(BaseVoiceAgentWebsocket):
    """One realtime Prisma session. Input is mono signed 16-bit little-endian PCM."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        language_code: str | None = None,
        sample_rate: int = 16000,
        min_silence_ms: int = 500,
    ) -> None:
        key, host = credentials(api_key, base_url)
        super().__init__(host.replace("http", "ws", 1) + "/stt/v3/stream")
        self.model = model or os.getenv("GNANI_STT_MODEL", "prisma-v3.0")
        if self.model not in ("prisma-v2.5", "prisma-v3.0"):
            raise ValueError("Expected prisma-v2.5 or prisma-v3.0")
        auto = self.model == "prisma-v3.0"
        self.language_code = language_code or ("indic-auto" if auto else "en-IN")
        if not auto and (
            self.language_code in ("indic-auto", "auto") or "," in self.language_code
        ):
            raise ValueError("Prisma v2.5 requires one explicit language")
        if (
            sample_rate not in (8000, 16000, 44100, 48000)
            or not 100 <= min_silence_ms <= 2000
        ):
            raise ValueError("Invalid sample rate or silence duration")
        self.sample_rate = sample_rate
        self._headers = {
            "X-API-Key-ID": key,
            "model": self.model,
            "language_code": self.language_code,
            "x-sample-rate": str(sample_rate),
            "x-min-silence-ms": str(min_silence_ms),
        }
        self._buffer = bytearray()
        self._lock = asyncio.Lock()
        self._next_frame = 0.0

    async def aconnect(self) -> None:
        if self.ws is not None:
            raise RuntimeError("Prisma is already connected")
        self.ws = await connect(self.uri, additional_headers=self._headers)
        try:
            event = await asyncio.wait_for(self.receive(), 15)
            if event.get("type") != "connected":
                raise RuntimeError("Expected Prisma connection acknowledgement")
        except BaseException:
            await self.close()
            raise

    async def receive(self) -> dict[str, Any]:
        if self.ws is None:
            raise RuntimeError("Connect Prisma first")
        event = json.loads(await self.ws.recv())
        if event["type"] == "error":
            raise RuntimeError(event.get("message", "Prisma stream error"))
        return event

    async def send(self, data: bytes, *, commit: bool = False) -> None:
        """Pace complete frames and retain the tail until more audio or a commit."""
        async with self._lock:
            if self.ws is None:
                raise RuntimeError("Connect Prisma first")
            if len(data) % 2:
                raise ValueError("PCM must contain whole 16-bit samples")
            pcm = bytes(self._buffer) + data
            if commit and len(pcm) % FRAME_BYTES:
                pcm += bytes(FRAME_BYTES - len(pcm) % FRAME_BYTES)
            end = len(pcm) // FRAME_BYTES * FRAME_BYTES
            self._buffer.clear()
            loop = asyncio.get_running_loop()
            ws = self.ws
            interval = FRAME_BYTES / (2 * self.sample_rate)
            for i in range(0, end, FRAME_BYTES):
                # Correct scheduler jitter without sending bursts after a pause.
                self._next_frame = max(self._next_frame, loop.time() - interval / 4)
                await asyncio.sleep(max(0, self._next_frame - loop.time()))
                if self.ws is not ws:
                    raise RuntimeError("Prisma closed during send")
                await ws.send(pcm[i : i + FRAME_BYTES])
                self._next_frame += interval
            self._buffer.extend(pcm[end:])
            if commit:
                await ws.send(json.dumps({"type": "commit"}))

    async def close(self) -> None:
        ws, self.ws = self.ws, None
        self._buffer.clear()
        self._next_frame = 0
        if ws is not None:
            await ws.close()
