import asyncio
import base64
import json
import os
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any, Literal

import httpx
from httpx_sse import aconnect_sse
from websockets.asyncio.client import connect

from gnani.tts import (
    SUPPORTED_SAMPLE_RATES,
    SUPPORTED_TTS_LANGUAGES,
    TIMBRE_V25_VOICES,
    TIMBRE_V30_VOICES,
)

from ._config import credentials

Transport = Literal["rest", "sse", "websocket"]


class Timbre:
    """Async Timbre synthesizer. All transports return mono signed 16-bit PCM."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        language: str = "auto",
        speed: float = 1.0,
        sample_rate: int = 16000,
        transport: Transport = "websocket",
        timeout: float = 60,
    ) -> None:
        key, host = credentials(api_key, base_url)
        self._headers = {"X-API-Key-ID": key}
        self._url = host + "/api/v1/tts"
        self.model = model or os.getenv("GNANI_TTS_MODEL", "timbre-v3.0")
        if self.model not in ("timbre-v2.5", "timbre-v3.0"):
            raise ValueError("Expected timbre-v2.5 or timbre-v3.0")
        v3 = self.model == "timbre-v3.0"
        self.voice = voice or ("Shivani" if v3 else "Devika")
        if self.voice not in (TIMBRE_V30_VOICES if v3 else TIMBRE_V25_VOICES):
            raise ValueError(f"Unknown voice {self.voice} for {self.model}")
        if language not in SUPPORTED_TTS_LANGUAGES and (v3 or language != "hi-en"):
            raise ValueError(f"Invalid language for {self.model}")
        if (v3 and speed not in (0.8, 1.0, 1.2)) or (
            not v3 and not 0.85 <= speed <= 1.15
        ):
            raise ValueError(f"Invalid speed for {self.model}")
        if sample_rate not in SUPPORTED_SAMPLE_RATES or timeout <= 0:
            raise ValueError("Invalid sample rate or timeout")
        if transport not in ("rest", "sse", "websocket"):
            raise ValueError("Expected rest, sse or websocket")
        self.language = language
        self.speed = speed
        self.sample_rate = sample_rate
        self.transport = transport
        self.timeout = timeout

    async def _events(
        self, body: dict[str, Any]
    ) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
        if self.transport == "websocket":
            async with connect(
                self._url.replace("http", "ws", 1), additional_headers=self._headers
            ) as ws:
                await ws.send(json.dumps(body))
                while True:
                    event = json.loads(await asyncio.wait_for(ws.recv(), self.timeout))
                    yield event["type"], event.get("data") or event
        else:
            async with httpx.AsyncClient(
                headers=self._headers, timeout=self.timeout
            ) as client:
                async with aconnect_sse(
                    client, "POST", self._url + "/sse", json=body
                ) as source:
                    source.response.raise_for_status()
                    async for item in source.aiter_sse():
                        yield item.event, item.json()
            raise RuntimeError("Timbre stream ended before completion")

    async def stream(self, text: str) -> AsyncGenerator[bytes, None]:
        if not text.strip() or len(text) > 2048:
            raise ValueError("Timbre requires 1–2048 characters")
        body = {
            "text": text,
            "model": self.model,
            "voice": self.voice,
            "speed": self.speed,
            "language": self.language,
            "audio_config": {
                "sample_rate": self.sample_rate,
                "encoding": "linear_pcm",
                "container": "raw",
            },
        }
        if self.transport == "rest":
            async with httpx.AsyncClient(
                headers=self._headers, timeout=self.timeout
            ) as client:
                response = await client.post(self._url + "/inference", json=body)
                response.raise_for_status()
                if not response.content or len(response.content) % 2:
                    raise RuntimeError("Invalid Timbre PCM response")
                yield response.content
            return
        received = False
        async with aclosing(self._events(body)) as events:
            async for kind, data in events:
                if kind == "error":
                    raise RuntimeError(data.get("message", "Timbre synthesis failed"))
                if data.get("audio"):
                    chunk = base64.b64decode(data["audio"], validate=True)
                    if len(chunk) % 2:
                        raise RuntimeError("Invalid Timbre PCM chunk")
                    received = True
                    yield chunk
                if kind == "complete" or data.get("is_final"):
                    if not received:
                        raise RuntimeError("Timbre returned no audio")
                    return

    async def synthesize(self, text: str) -> bytes:
        return b"".join([chunk async for chunk in self.stream(text)])
