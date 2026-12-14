![Gnani.ai × LlamaIndex](https://raw.githubusercontent.com/ANAMASGARD/gnani-llamaindex/main/docs/assets/gnani-llamaindex.png)

# Gnani Prisma audio reader for LlamaIndex

Turn recorded speech into LlamaIndex documents for indexing and retrieval. Run `uv sync --all-packages` from the repository root and export `GNANI_API_KEY` in your shell. Audio is sent to Gnani for transcription.

## Short clips

Use [REST](https://docs.gnani.ai/api/STT/speech-to-text) for a single local clip up to 30 seconds. The default Prisma v3.0 reader detects the language. Prisma v2.5 defaults to Indian English (`en-IN`).

```python
from llama_index.readers.gnani import GnaniAudioReader

reader = GnaniAudioReader()
docs = reader.load_data("question.wav", extra_info={"collection": "support"})
print(docs[0].text, docs[0].metadata["language_code"])

hindi = GnaniAudioReader(model="prisma-v2.5", language_code="hi-IN")
docs = hindi.load_data("question-hi.wav")
```

A truncated REST response raises an error so you can resend the recording using Batch. The reader also works as a local `SimpleDirectoryReader` file extractor for short clips.

## Batch transcription

Use [Batch](https://docs.gnani.ai/api/STTBatch/Introduction) for longer recordings or multiple files. The reader submits one job, starts it, waits for completion and downloads each transcript through [gnani-vachana](https://pypi.org/project/gnani-vachana/). Pass local files or public HTTPS URLs in separate jobs. Direct uploads support up to 100 audio files, 10 MB each. For larger recordings use a URL accessible to Gnani. Each recording can be up to four hours long.

```python
docs = reader.load_data(["morning.wav", "afternoon.mp3"], batch=True)
for doc in docs:
    print(doc.metadata["file_name"], doc.text)

turns = reader.load_data("interview.wav", batch=True, diarization=True)
for turn in turns:
    print(turn.metadata["start_time"], turn.metadata.get("speaker_id"), turn.text)
```

- By default each file produces a document with its transcript, file name, model and language code. Batch adds job and file IDs and duration when available.
- `diarization=True` requests speaker labels and returns one document per nonempty segment. Use `split_segments=True` for segments without requiring diarization. Segment metadata includes start and end times in seconds, language and speaker ID when available.
- Supply `extra_info` for your own metadata. Reader fields take precedence. Pass the resulting documents to your LlamaIndex ingestion pipeline.
- Use `await reader.aload_data(...)` to run the blocking reader in a worker thread. `lazy_load_data` yields documents after the Batch job finishes. A partial failure raises before any documents are yielded.

## Configuration

Constructor arguments `api_key`, `model` and `base_url` take precedence over `GNANI_API_KEY`, `GNANI_STT_MODEL` and `GNANI_BASE_URL`. The default host is `https://api.vachana.ai`. Use only a trusted host.

`timeout` defaults to 60 seconds for REST and Batch status requests. `batch_timeout` defaults to 1,800 seconds of polling, excluding uploads. A local timeout leaves the remote job running. Check its status before resubmitting to avoid duplicate charges.

## Live verification

Choose a short English recording that you can share with Gnani. The following tests upload it once per model and interface and consume credits. Set `GNANI_EXPECT_TEXT` to an optional phrase to check in the transcript.

```sh
GNANI_LIVE_TESTS=1 GNANI_TEST_AUDIO=/path/to/english.wav \
  uv run --no-sync pytest packages/llama-index-readers-gnani/tests/test_prisma_live.py
```
