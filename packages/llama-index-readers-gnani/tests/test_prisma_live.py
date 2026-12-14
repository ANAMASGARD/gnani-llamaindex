"""Live Prisma tests consume credits and upload the explicitly selected recording."""

import os
from pathlib import Path

import pytest
from llama_index.readers.gnani import GnaniAudioReader

pytestmark = pytest.mark.skipif(
    os.getenv("GNANI_LIVE_TESTS") != "1" or not os.getenv("GNANI_TEST_AUDIO"),
    reason="Set GNANI_LIVE_TESTS=1 and GNANI_TEST_AUDIO",
)


@pytest.mark.parametrize("model", ["prisma-v2.5", "prisma-v3.0"])
@pytest.mark.parametrize("batch", [False, True])
async def test_transcription(model: str, batch: bool) -> None:
    clip = Path(os.environ["GNANI_TEST_AUDIO"])
    reader = GnaniAudioReader(model=model)
    docs = await reader.aload_data(
        clip, batch=batch, diarization=batch, split_segments=batch
    )
    text = " ".join(doc.text for doc in docs)
    assert text.strip()
    assert os.getenv("GNANI_EXPECT_TEXT", "").casefold() in text.casefold()
    for doc in docs:
        assert doc.metadata["file_name"] == clip.name
        assert doc.metadata["language_code"] == "en-IN"
        if batch:
            assert doc.metadata["end_time"] > doc.metadata["start_time"]
            assert "speaker_id" in doc.metadata
