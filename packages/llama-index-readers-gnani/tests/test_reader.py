from unittest.mock import Mock, patch

import pytest
from gnani.stt import (
    BatchFile,
    BatchJob,
    BatchResult,
    GnaniSTTBatchClient,
    GnaniSTTClient,
)
from llama_index.core import Document
from llama_index.core.readers.base import BaseReader
from llama_index.readers.gnani import GnaniAudioReader


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("GNANI_API_KEY", "GNANI_STT_MODEL", "GNANI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def test_configuration(monkeypatch):
    with pytest.raises(ValueError, match="GNANI_API_KEY"):
        GnaniAudioReader()
    monkeypatch.setenv("GNANI_API_KEY", "secret")
    monkeypatch.setenv("GNANI_STT_MODEL", "prisma-v2.5")
    reader = GnaniAudioReader()
    assert isinstance(reader, BaseReader)
    assert reader.language_code == "en-IN"
    assert "secret" not in repr(reader)
    with pytest.raises(ValueError, match="indic-auto"):
        GnaniAudioReader(language_code="indic-auto")
    with pytest.raises(ValueError, match="prisma"):
        GnaniAudioReader(model="unknown")
    with pytest.raises(ValueError, match="positive"):
        GnaniAudioReader(batch_timeout=0)
    with pytest.raises(ValueError, match="batch=True"):
        reader.load_data(["file.wav"])
    with pytest.raises(ValueError, match="at least one"):
        reader.load_data([], batch=True)


async def test_rest_document(tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(b"audio")
    response = Mock(status_code=200)
    response.json.return_value = {
        "transcript": "नमस्ते",
        "detected_language_code": "hi-IN",
    }
    info = {"source": "meeting"}
    with patch("requests.post", return_value=response) as post:
        (doc,) = await GnaniAudioReader(api_key="test").aload_data(
            path, extra_info=info
        )
    assert post.call_args.args == ("https://api.vachana.ai/stt/v3",)
    kwargs = post.call_args.kwargs
    assert kwargs["headers"]["X-API-Key-ID"] == "test"
    assert kwargs["data"]["language_code"] == "indic-auto"
    assert kwargs["data"]["model"] == "prisma-v3.0"
    assert "audio_file" in kwargs["files"]
    assert isinstance(doc, Document)
    assert doc.text == "नमस्ते"
    assert doc.metadata == {
        "source": "meeting",
        "file_name": "clip.wav",
        "model": "prisma-v3.0",
        "language_code": "hi-IN",
    }
    assert info == {"source": "meeting"}


def test_rest_incomplete():
    reader = GnaniAudioReader(api_key="test")
    with patch.object(GnaniSTTClient, "transcribe", return_value={"truncated": True}):
        with pytest.raises(ValueError, match="batch=True"):
            reader.load_data("long.wav")
    with patch.object(GnaniSTTClient, "transcribe", return_value={}):
        with pytest.raises(RuntimeError, match="transcript"):
            reader.load_data("bad.wav")


def test_batch_documents():
    reader = GnaniAudioReader(api_key="test", model="prisma-v2.5", batch_timeout=120)
    urls = ["https://example.org/a.wav?token=private", "https://example.org/b.wav"]
    files = [
        BatchFile(
            str(i),
            url.split("/")[-1],
            "COMPLETED",
            duration=4.5,
            transcript_url=f"https://storage.example/{i}",
        )
        for i, url in enumerate(urls)
    ]
    result = BatchResult(BatchJob("job1", "COMPLETED"), files)
    download = Mock(status_code=200)
    download.json.return_value = {"language_code": "en-IN", "full_transcript": "hello"}
    with (
        patch.object(GnaniSTTBatchClient, "transcribe", return_value=result) as submit,
        patch("requests.get", return_value=download) as get,
    ):
        docs = reader.load_data(urls, batch=True)
    submit.assert_called_once_with(
        urls,
        model="prisma-v2.5",
        language_code="en-IN",
        diarization=False,
        timeout=120,
        progress=False,
    )
    assert get.call_count == 2
    assert [d.metadata["file_name"] for d in docs] == ["a.wav", "b.wav"]
    assert all(
        d.text == "hello" and d.metadata["duration_seconds"] == 4.5 for d in docs
    )
    assert "private" not in str(docs)


def test_speaker_segments():
    reader = GnaniAudioReader(api_key="test")
    recording = BatchFile(
        "f", "meeting.wav", "COMPLETED", transcript_url="https://storage.example/f"
    )
    result = BatchResult(BatchJob("job1", "COMPLETED"), [recording])
    download = Mock(status_code=200)
    download.json.return_value = {
        "language_code": "en-IN",
        "segments": [
            {"text": " "},
            {
                "text": "नमस्ते",
                "start_time": 1,
                "end_time": 2,
                "speaker_id": 0,
                "language_detected": "hi-IN",
            },
        ],
    }
    with (
        patch.object(GnaniSTTBatchClient, "transcribe", return_value=result) as submit,
        patch("requests.get", return_value=download),
    ):
        (doc,) = reader.load_data("meeting.wav", batch=True, diarization=True)
    assert submit.call_args.kwargs["diarization"]
    assert doc.text == "नमस्ते"
    assert doc.metadata == {
        "model": "prisma-v3.0",
        "language_code": "hi-IN",
        "file_name": "meeting.wav",
        "job_id": "job1",
        "file_id": "f",
        "speaker_id": 0,
        "start_time": 1,
        "end_time": 2,
    }


def test_partial_batch_raises_before_yielding():
    result = BatchResult(
        BatchJob("job2", "PARTIAL_FAILURE"),
        [
            BatchFile("a", "first.wav", "COMPLETED"),
            BatchFile("b", "second.wav", "FAILED"),
        ],
    )
    with patch.object(GnaniSTTBatchClient, "transcribe", return_value=result):
        with pytest.raises(RuntimeError, match="job2"):
            next(
                GnaniAudioReader(api_key="test").lazy_load_data(
                    ["first.wav", "second.wav"], batch=True
                )
            )
