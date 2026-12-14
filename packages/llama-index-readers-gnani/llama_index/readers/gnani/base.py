import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document

from gnani.stt import BatchFile, GnaniSTTBatchClient, GnaniSTTClient


class GnaniAudioReader(BaseReader):
    """Transcribe short clips with Prisma REST or submit recordings as one Batch job."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        language_code: str | None = None,
        base_url: str | None = None,
        timeout: int = 60,
        batch_timeout: float = 1800,
    ) -> None:
        key = api_key if api_key is not None else os.getenv("GNANI_API_KEY", "")
        if not key.strip():
            raise ValueError("Pass api_key or set GNANI_API_KEY")
        self.model = model or os.getenv("GNANI_STT_MODEL", "prisma-v3.0")
        if self.model not in ("prisma-v2.5", "prisma-v3.0"):
            raise ValueError("Expected prisma-v2.5 or prisma-v3.0")
        auto = self.model == "prisma-v3.0"
        self.language_code = language_code or ("indic-auto" if auto else "en-IN")
        if not auto and self.language_code in ("auto", "indic-auto"):
            raise ValueError("indic-auto requires prisma-v3.0")
        if timeout <= 0 or batch_timeout <= 0:
            raise ValueError("Timeouts must be positive")
        self.batch_timeout = batch_timeout
        host = base_url or os.getenv("GNANI_BASE_URL") or "https://api.vachana.ai"
        self._rest = GnaniSTTClient(key.strip(), base_url=host, timeout=timeout)
        self._batch = GnaniSTTBatchClient(key.strip(), base_url=host, timeout=timeout)

    def lazy_load_data(
        self,
        file: str | Path | Sequence[str | Path],
        extra_info: dict[str, Any] | None = None,
        *,
        batch: bool = False,
        diarization: bool = False,
        split_segments: bool = False,
    ) -> Iterator[Document]:
        """Read a local clip, or use batch=True for files or public HTTPS URLs."""
        metadata = {**(extra_info or {}), "model": self.model}
        if not batch:
            if diarization or split_segments or not isinstance(file, (str, Path)):
                raise ValueError(
                    "Multiple files and speaker segments require batch=True"
                )
            result = self._rest.transcribe(
                file, language_code=self.language_code, model=self.model
            )
            if result.get("truncated"):
                raise ValueError("Prisma truncated the clip. Retry with batch=True")
            if result.get("success") is False or not isinstance(
                result.get("transcript"), str
            ):
                raise RuntimeError("Prisma did not return a transcript")
            metadata.update(
                file_name=Path(file).name,
                language_code=result.get("detected_language_code")
                or self.language_code,
            )
            yield Document(text=result["transcript"], metadata=metadata)
            return

        files = [file] if isinstance(file, (str, Path)) else list(file)
        if not files:
            raise ValueError("Provide at least one recording")
        response = self._batch.transcribe(
            files,
            language_code=self.language_code,
            model=self.model,
            diarization=diarization,
            timeout=self.batch_timeout,
            progress=False,
        )
        if response.failed or not response or response.job.status == "PARTIAL_FAILURE":
            raise RuntimeError(
                f"Prisma job {response.job.id} returned {len(response)} files, {len(response.failed)} failed"
            )
        for recording in response:
            yield from self._documents(
                recording,
                {**metadata, "job_id": response.job.id},
                split_segments or diarization,
            )

    def _documents(
        self, recording: BatchFile, metadata: dict[str, Any], split_segments: bool
    ) -> Iterator[Document]:
        # The original path can include a signed URL query string.
        info = {
            **metadata,
            "file_name": urlsplit(recording.name).path,
            "file_id": recording.file_id,
            "language_code": recording.language or self.language_code,
        }
        if recording.duration is not None:
            info["duration_seconds"] = recording.duration
        if not split_segments:
            yield Document(text=recording.text, metadata=info)
            return
        segments = [segment for segment in recording.segments if segment.text.strip()]
        if not segments and recording.text.strip():
            raise RuntimeError(
                f"Prisma returned text without segments for {recording.file_id}"
            )
        for segment in segments:
            details = {
                **info,
                "start_time": segment.start,
                "end_time": segment.end,
                "language_code": segment.language or info["language_code"],
            }
            if segment.speaker is not None:
                details["speaker_id"] = segment.speaker
            yield Document(text=segment.text, metadata=details)
