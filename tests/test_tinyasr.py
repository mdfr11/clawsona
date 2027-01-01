import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from clawsona.config import Settings
from clawsona.local_speech import open_stt
from clawsona.orchestrator import Orchestrator
from clawsona.vad import CHUNK_SIZE

tinyasr = pytest.importorskip("tinyasr")


@pytest.fixture
def recognizer(mocker):
    model = mocker.patch("tinyasr.Model").return_value
    stream = model.stream.return_value.__enter__.return_value
    stream.push.return_value = ()
    stream.finish.return_value = ()
    return model, stream


def settings():
    return Settings(
        _env_file=None,
        stt_provider="tinyasr",
        stt_language="ru",
        vad_adaptive_pause=True,
    )


def committed(text):
    return tinyasr.Commit((tinyasr.Word(text, 0, 0.4, False),))


async def test_stream_keeps_preroll_and_continuation_across_pause(recognizer):
    model, stream = recognizer
    first_push = threading.Event()

    def push(pcm):
        if not first_push.is_set():
            first_push.set()
            return (committed("Покажи"),)
        return (tinyasr.Partial((tinyasr.Word("черновик", 0, 0.1, False),), ()),)

    stream.push.side_effect = push
    stream.finish.return_value = (committed("пример."),)
    events = [
        None,
        "speech_start",
        None,
        None,
        "speech_pause",
        None,
        "speech_resume",
        "speech_end",
    ]
    frames = [np.full(CHUNK_SIZE, i, dtype=np.int16) for i in range(len(events))]
    audio = MagicMock()

    async def read():
        if audio.read_async.await_count == 6:
            assert await asyncio.to_thread(first_push.wait, 1)
        return frames[audio.read_async.await_count - 1]

    audio.read_async = AsyncMock(side_effect=read)
    vad = MagicMock()
    vad.process_chunk.side_effect = events
    config = settings()
    async with open_stt(config) as stt:
        orch = Orchestrator(config, audio, None, vad, stt, None, None)
        assert await orch._listen_and_transcribe(active=True) == "Покажи пример."
    model.stream.assert_called_once_with(language="ru")
    assert (
        b"".join(call.args[0] for call in stream.push.call_args_list)
        == np.concatenate(frames).tobytes()
    )
    stream.finish.assert_called_once()
    audio.stop.assert_called_once()


async def test_retry_is_limited_to_short_confirmed_speech(recognizer, mocker):
    model, stream = recognizer
    regions = mocker.patch("faster_whisper.vad.get_speech_timestamps")
    regions.side_effect = [
        [],
        [{"start": 0, "end": 16000}],
        [{"start": 0, "end": 5600}],
    ]
    pcm = np.ones(16000, dtype=np.int16).tobytes()
    stream.finish.side_effect = [(), (), (committed("Да."),)]
    async with open_stt(settings()) as stt:
        assert await stt.transcribe_buffer(pcm, confirmation_only=True) == ""
        model.stream.assert_not_called()
        assert await stt.transcribe_buffer(pcm) == ""
        assert model.stream.call_count == 1
        assert await stt.transcribe_buffer(pcm) == "Да."
        assert model.stream.call_count == 3
    assert sum(len(call.args[0]) for call in stream.push.call_args_list) > len(pcm) * 3


async def test_cancelled_capture_does_not_flush_partial_words(recognizer):
    model, stream = recognizer
    async with open_stt(settings()) as stt:
        async with stt.stream() as capture:
            capture.feed(b"\0" * 5120)
        stream.finish.assert_not_called()
        model.stream.return_value.__exit__.assert_called_once()
        stream.finish.return_value = (committed("Привет."),)
        async with stt.stream() as capture:
            capture.feed(b"\0" * 5120)
            assert await capture.finish() == "Привет."
    tinyasr.Model.assert_called_once_with("en-ru-uk", threads=4, offline=True)
