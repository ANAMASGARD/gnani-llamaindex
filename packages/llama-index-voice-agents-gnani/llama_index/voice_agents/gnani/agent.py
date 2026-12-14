import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from llama_index.core.llms import ChatMessage
from llama_index.core.tools import BaseTool
from llama_index.core.tools.calling import acall_tool_with_selection
from llama_index.core.voice_agents import BaseVoiceAgent, BaseVoiceAgentEvent
from llama_index.llms.gnani import Gnani
from llama_index.readers.gnani import GnaniAudioReader

from ._config import credentials
from .prisma import PrismaStream
from .timbre import Timbre, Transport


@dataclass(frozen=True)
class VoiceReply:
    """One completed turn, with mono signed 16-bit little-endian PCM."""

    transcript: str
    text: str
    audio: bytes = field(repr=False)
    sample_rate: int


class VoiceEvent(BaseVoiceAgentEvent):
    text: str = ""


class GnaniVoiceAgent(BaseVoiceAgent):
    """Conversational Prisma → Evon → Timbre pipeline for one user session."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        stt_model: str | None = None,
        language_code: str | None = None,
        tts_model: str | None = None,
        voice: str | None = None,
        tts_language: str = "auto",
        transport: Transport = "websocket",
        sample_rate: int = 16000,
        min_silence_ms: int = 500,
        system_prompt: str = "Give brief, conversational answers in the user's language. Use plain text.",
        tools: Sequence[BaseTool] = (),
        tool_required: bool = False,
        on_audio: Callable[[bytes], Awaitable[None]] | None = None,
        on_interrupt: Callable[[], None] | None = None,
    ) -> None:
        key, host = credentials(api_key, base_url)
        self.prisma = PrismaStream(
            api_key=key,
            base_url=host,
            model=stt_model,
            language_code=language_code,
            sample_rate=sample_rate,
            min_silence_ms=min_silence_ms,
        )
        super().__init__(ws=self.prisma, ws_url=self.prisma.uri, tools=list(tools))
        self.reader = GnaniAudioReader(
            api_key=key,
            base_url=host,
            model=self.prisma.model,
            language_code=self.prisma.language_code,
        )
        self.llm = Gnani(
            api_key=key, api_base=host + "/v1", reasoning_effort="none", max_tokens=384
        )
        self.tts = Timbre(
            api_key=key,
            base_url=host,
            model=tts_model,
            voice=voice,
            language=tts_language,
            transport=transport,
            sample_rate=sample_rate,
        )
        if tool_required and len(tools) != 1:
            raise ValueError("Evon requires exactly one tool for tool_required=True")
        self.tool_required = tool_required
        self.system_prompt = system_prompt
        self.on_audio = on_audio
        self.on_interrupt = on_interrupt
        self._listener: asyncio.Task[None] | None = None
        self._turn: asyncio.Task[VoiceReply] | None = None
        self._replies: asyncio.Queue[VoiceReply | BaseException] = asyncio.Queue()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.stop()

    async def start(self) -> None:
        """Start a realtime session. Use send() for PCM and next_reply() for results."""
        if self._listener is not None:
            raise RuntimeError("Stop the current session before restarting")
        await self.prisma.aconnect()
        self._replies = asyncio.Queue()
        self._listener = asyncio.create_task(self._listen())

    async def send(self, audio: bytes, *, commit: bool = False) -> None:
        await self.prisma.send(audio, commit=commit)

    async def next_reply(self) -> VoiceReply:
        if self._listener is None or (self._listener.done() and self._replies.empty()):
            raise RuntimeError("Start the realtime session first")
        result = await self._replies.get()
        if isinstance(result, BaseException):
            raise result
        return result

    async def _listen(self) -> None:
        try:
            while True:
                await self.handle_message(await self.prisma.receive())
        except Exception as exc:
            try:
                await self.interrupt()
            finally:
                await self.prisma.close()
                self._replies.put_nowait(exc)

    async def handle_message(self, message: dict[str, Any]) -> None:
        """Start a reply only on a final transcript. Speech onset interrupts playback."""
        kind = message["type"]
        text = (message.get("text") or "").strip()
        self._events.append(VoiceEvent(type_t=kind, text=text))
        if kind == "speech_start":
            await self.interrupt()
        elif kind == "transcript" and text:
            if self._turn and not self._turn.done():
                await self.interrupt()
            self._turn = asyncio.create_task(self._reply(text))
            self._turn.add_done_callback(self._deliver)

    def _deliver(self, task: asyncio.Task[VoiceReply]) -> None:
        if not task.cancelled():
            self._replies.put_nowait(task.exception() or task.result())

    async def interrupt(self) -> None:
        """Cancel the active reply without disconnecting the microphone."""
        if self._turn and not self._turn.done():
            self._turn.cancel()
            with suppress(asyncio.CancelledError):
                await self._turn
            self._events.append(VoiceEvent(type_t="interrupted"))
        if self.on_interrupt:
            self.on_interrupt()

    async def stop(self) -> None:
        if self._listener:
            self._listener.cancel()
            with suppress(asyncio.CancelledError):
                await self._listener
            self._listener = None
            self._replies.put_nowait(RuntimeError("Session stopped"))
        try:
            await self.interrupt()
        finally:
            await self.prisma.close()

    async def respond_to_file(self, file: str | Path) -> VoiceReply:
        """Transcribe a short clip via REST and respond without opening a live session."""
        (doc,) = await self.reader.aload_data(file)
        return await self.respond(doc.text)

    async def respond(self, text: str) -> VoiceReply:
        """Run a standalone text-to-speech turn with conversation history."""
        if not text.strip():
            raise ValueError("Expected a nonempty utterance")
        if self._turn and not self._turn.done():
            raise RuntimeError("A reply is already in progress")
        self._turn = asyncio.create_task(self._reply(text))
        return await self._turn

    async def _answer(self, messages: list[ChatMessage]) -> str:
        if self.tools:
            tools_by_name = {tool.metadata.get_name(): tool for tool in self.tools}
            for step in range(3):
                response = await self.llm.achat_with_tools(
                    self.tools,
                    chat_history=messages,
                    tool_required=self.tool_required and step == 0,
                )
                calls = self.llm.get_tool_calls_from_response(
                    response, error_on_no_tool_call=False
                )
                if not calls:
                    if self.tool_required and step == 0:
                        raise RuntimeError("Evon skipped a required tool")
                    return response.message.content or ""
                messages.append(response.message)
                for call in calls:
                    output = await acall_tool_with_selection(call, self.tools)
                    if output.is_error:
                        raise RuntimeError(
                            f"Tool {call.tool_name} failed"
                        ) from getattr(output, "exception", None)
                    self._events.append(VoiceEvent(type_t="tool", text=call.tool_name))
                    if tools_by_name[call.tool_name].metadata.return_direct:
                        return output.content
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=output.content,
                            additional_kwargs={"tool_call_id": call.tool_id},
                        )
                    )
        return (await self.llm.achat(messages)).message.content or ""

    async def _reply(self, text: str) -> VoiceReply:
        user = ChatMessage(role="user", content=text)
        messages = [
            ChatMessage(role="system", content=self.system_prompt),
            *self._messages,
            user,
        ]
        answer = (await self._answer(messages)).strip()
        if not answer:
            raise RuntimeError("Evon returned no spoken answer")
        audio = bytearray()
        async with aclosing(self.tts.stream(answer)) as chunks:
            async for chunk in chunks:
                if self.on_audio:
                    await self.on_audio(chunk)
                audio.extend(chunk)
        self._messages.extend([user, ChatMessage(role="assistant", content=answer)])
        self._events.append(VoiceEvent(type_t="reply", text=answer))
        return VoiceReply(text, answer, bytes(audio), self.tts.sample_rate)
