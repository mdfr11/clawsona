import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from clawsona.config import Settings
from clawsona.local_speech import open_stt
from clawsona.openclaw_client import OpenClawClient
from clawsona.orchestrator import Orchestrator
from clawsona.timing import trace_turn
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


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("direct", [False, True])
async def test_early_reply_waits_for_the_endpoint_and_discards_on_resume(
    recognizer, resume, direct
):
    _, decoder = recognizer
    decoder.finish.side_effect = [
        (committed("Покажи пример."),),
        (committed("Покажи пример из книги."),),
    ]
    config = settings().model_copy(
        update={
            "vad_early_reply": True,
            "deepseek_direct_chat": direct,
            "deepseek_api_key": "test",
        }
    )
    chat = OpenClawClient("http://127.0.0.1:1/v1", "test")
    original = chat._session_id
    requests = []
    started = asyncio.Event()
    closed = asyncio.Event()
    audio = MagicMock()
    tts = MagicMock(speak=AsyncMock())
    vad = MagicMock(short_pause=True)
    events = [
        "speech_start",
        "speech_pause",
        "speech_resume" if resume else "speech_end",
    ]
    if resume:
        events.append("speech_end")
    vad.process_chunk.side_effect = events

    async def read():
        if audio.read_async.await_count == 3:
            await asyncio.wait_for(started.wait(), 1)
            assert chat._session_id == original
            tts.speak.assert_not_awaited()
        return np.full(CHUNK_SIZE, 100, dtype=np.int16)

    async def reply(messages, *, stream=True, draft=None):
        requests.append((messages[-1]["content"], draft))
        if draft or (direct and len(requests) == 1):
            started.set()
            try:
                yield "Предварительный ответ."
            finally:
                closed.set()
        else:
            assert closed.is_set()
            yield "Полный ответ."

    audio.read_async = AsyncMock(side_effect=read)
    chat.chat_stream = reply
    async with open_stt(config) as stt:
        orch = Orchestrator(config, audio, None, vad, stt, chat, tts)
        if direct:
            orch._direct.chat_stream = reply
        with trace_turn() as turn:
            await orch._handle_turn(True, 0, True, turn)
    text, draft = requests[0]
    assert text == "Покажи пример."
    assert (draft is None) == direct
    if direct:
        assert chat._pending_direct_turns == 1
    else:
        assert draft.approved is not resume
    if resume:
        assert requests[1] == ("Покажи пример из книги.", None)
        assert chat._session_id == original
        assert orch._conversation_history[0]["content"] == requests[1][0]
        tts.speak.assert_awaited_once_with("Полный ответ.")
    else:
        assert len(requests) == 1
        assert chat._session_id == (original if direct else draft.id)
        tts.speak.assert_awaited_once_with("Предварительный ответ.")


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
