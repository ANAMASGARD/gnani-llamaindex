"""Optional local audio I/O. Importing this module never opens a device."""

import asyncio
import threading
from typing import Any, Self


class AudioDevice:
    """Duplex PCM adapter for GnaniVoiceAgent. Use within a running asyncio loop."""

    def __init__(self, sample_rate: int = 16000, device: int | str | None = None):
        self.sample_rate = sample_rate
        self.device = device
        self._input: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)
        self._output = bytearray()
        self._lock = threading.Lock()

    def __enter__(self) -> Self:
        try:
            import sounddevice
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "Install the audio extra and PortAudio for microphone use"
            ) from exc
        self._loop = asyncio.get_running_loop()
        self._stream = sounddevice.RawStream(
            samplerate=self.sample_rate,
            device=self.device,
            channels=1,
            dtype="int16",
            blocksize=512,
            callback=self._callback,
        )
        self._stream.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stream.__exit__(*args)
        self.interrupt()
        while not self._input.empty():
            self._input.get_nowait()

    def _enqueue(self, frame: bytes) -> None:
        if self._input.full():
            self._input.get_nowait()
        self._input.put_nowait(frame)

    def _callback(
        self, incoming: Any, outgoing: Any, frames: int, time: Any, status: Any
    ) -> None:
        self._loop.call_soon_threadsafe(self._enqueue, bytes(incoming))
        size = frames * 2
        with self._lock:
            outgoing[:] = bytes(self._output[:size]).ljust(size, b"\0")
            del self._output[:size]

    async def read(self) -> bytes:
        return await self._input.get()

    async def play(self, pcm: bytes) -> None:
        with self._lock:
            self._output.extend(pcm)

    def interrupt(self) -> None:
        with self._lock:
            self._output.clear()
