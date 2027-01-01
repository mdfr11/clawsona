import asyncio
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from clawsona.barge_in import (
    BargeInListener,
    addressed_interruption,
    interruption_follow_up,
    is_reply_echo,
)
from clawsona.config import Settings
from clawsona.stop_word import StopWordDetector
from clawsona.vad import CHUNK_SIZE, FRAME_MS
from clawsona.wakeword import WakeWordDetector


@pytest.mark.parametrize(
    "heard,reply,echo",
    [
        ("Мира, привет!", "Мира, привет! Давай поговорим.", True),
        ("Мира", "Я Мира, твой помощник.", True),
        ("Мира, другой вопрос", "Привет, я Мира.", False),
        ("Mira, wait, another question", "Welcome back to our lesson.", False),
        ("", "Привет!", False),
    ],
)
def test_reply_echo_guard(heard, reply, echo):
    assert is_reply_echo(heard, reply) is echo


def test_only_a_known_echo_prefix_can_be_removed_before_a_direct_address():
    wake = WakeWordDetector("Мира")
    assert (
        addressed_interruption(
            "Объясняю дроби. Мира, другой вопрос", "Объясняю дроби на примерах.", wake
        )
        == "Мира, другой вопрос"
    )
    assert (
        addressed_interruption("Мы вчера видели Мира на улице", "Объясняю дроби.", wake)
        is None
    )


def test_named_stop_after_garbled_echo_requires_a_sentence_boundary():
    wake = WakeWordDetector("Мира", ["Mira"])
    mixed = "I've been told along the valley's river in the 1600s. Mira stop please."
    reply = (
        "The settlement stood near the valley and grew through the seventeenth century."
    )
    assert addressed_interruption(mixed, reply, wake) == "Mira stop please."
    assert addressed_interruption(mixed.replace("1600s.", "1600s"), reply, wake) is None
    assert (
        addressed_interruption(
            mixed.replace("stop please", "tell me more"), reply, wake
        )
        is None
    )
    assert addressed_interruption(mixed, reply + " Mira, stop please.", wake) is None


def test_echo_guard_normalizes_configured_aliases_across_languages():
    assert is_reply_echo("Mira", "Я Мира.", ["Мира", "Mira"])


def test_pause_prefix_keeps_real_follow_up_questions():
    assert (
        interruption_follow_up("Wait, what about tomorrow?") == "what about tomorrow?"
    )
    assert (
        interruption_follow_up("Wait for the next track.") == "Wait for the next track."
    )


def test_bare_stop_requires_a_complete_command_and_checks_for_echo():
    wake = WakeWordDetector("Мира")
    reply = "The city grew from a small settlement. Here is why."
    assert addressed_interruption("Stop please.", reply, wake) == "Stop please."
    assert addressed_interruption("Stop at the next street.", reply, wake) is None
    assert addressed_interruption("Why not stop in the city?", reply, wake) is None
    assert addressed_interruption("Stop please.", "Now say stop clearly.", wake) is None
    assert (
        addressed_interruption(
            "The city grew from a small settlement. Cancel.", reply, wake
        )
        == "Cancel."
    )
    assert addressed_interruption("Traditional Lecy. Stop.", reply, wake) == "Stop."
    assert addressed_interruption("Traditional Lecy stop.", reply, wake) is None


def listener(mocker, *, mode="name", texts=(), frames=25, events=None, **overrides):
    config = Settings(
        _env_file=None,
        assistant_name="Мира",
        assistant_aliases=["Mira"],
        barge_in_mode=mode,
        **({"barge_in_check_interval_ms": 500} | overrides),
    )
    vad = mocker.patch("clawsona.barge_in.VADDetector").return_value
    events = events or {1: "speech_start", frames: "speech_end"}
    counter = 0

    async def read():
        nonlocal counter
        await asyncio.sleep(0)
        counter += 1
        if counter > frames:
            await asyncio.Event().wait()
        return (
            np.full((CHUNK_SIZE, 1), counter, dtype=np.int16),
            counter * FRAME_MS / 1000,
        )

    vad.process_chunk.side_effect = lambda chunk: events.get(int(chunk[0, 0]))
    audio = MagicMock(read_timed_async=read)
    stt = MagicMock(transcribe_buffer=AsyncMock(side_effect=texts))
    return BargeInListener(config, audio, stt), audio, stt


@pytest.mark.parametrize(
    "command", ["Стоп.", "Отмена.", "Please cancel.", "Мира, отмени ответ."]
)
async def test_short_cancel_stops_without_waiting_for_more_speech(mocker, command):
    watch, audio, stt = listener(mocker, texts=[command], events={1: "speech_start"})
    notify = MagicMock()
    assert (
        await asyncio.wait_for(
            watch.listen(notify, lambda: "История началась много веков назад."), 1
        )
        == "Мира"
    )
    notify.assert_called_once()
    stt.transcribe_buffer.assert_awaited_once()
    assert len(stt.transcribe_buffer.await_args.args[0]) // (2 * CHUNK_SIZE) == 12
    audio.stop.assert_called_once()


async def test_acoustic_stop_interrupts_even_with_an_unfinished_transcript(mocker):
    watch, audio, stt = listener(
        mocker, stt_provider="tinyasr", stt_language="ru", events={1: "speech_start"}
    )
    mocker.patch.object(
        StopWordDetector, "detect", side_effect=lambda *args: len(args[0]) == 16
    )
    stt.transcribe_buffer.side_effect = lambda *_args, **_kwargs: ""
    notify = MagicMock()
    result = await asyncio.wait_for(
        watch.listen(notify, lambda: "Продолжаю рассказ."), 1
    )
    assert result == "Мира"
    notify.assert_called_once()
    audio.stop.assert_called_once()


async def test_acoustic_stop_is_vetoed_by_the_current_playback(mocker):
    watch, audio, stt = listener(
        mocker, stt_provider="tinyasr", stt_language="ru", events={1: "speech_start"}
    )
    tested = asyncio.Event()

    def match(*args):
        tested.set()
        return True

    mocker.patch.object(StopWordDetector, "detect", side_effect=match)
    stt.transcribe_buffer.return_value = "Стоп."
    stt.transcribe_buffer.side_effect = None
    notify = MagicMock()
    task = asyncio.create_task(
        watch.listen(notify, lambda: "Скажи «стоп» в любой момент.")
    )
    await asyncio.wait_for(tested.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    notify.assert_not_called()
    audio.stop.assert_called_once()


def test_stop_detector_waits_for_the_end_of_the_short_word(mocker):
    detect = mocker.patch("clawsona.stop_word._matches_stop", return_value=True)
    detector = StopWordDetector()
    recent = []
    for probability in [0.1] * 4 + [0.9] * 10 + [0.1] * 3 + [0.9] * 3 + [0.1] * 4:
        recent.append(np.ones(CHUNK_SIZE, dtype=np.int16))
        assert not detector.detect(recent, probability)
    detect.assert_not_called()
    recent.append(np.zeros(CHUNK_SIZE, dtype=np.int16))
    assert detector.detect(recent, 0.1)
    detect.assert_called_once()


@pytest.mark.asyncio
async def test_name_confirmation_stops_early_but_keeps_full_question_and_onset(mocker):
    watch, audio, stt = listener(
        mocker, texts=["Мира, объясни", "Мира, объясни другой пример"]
    )
    on_interrupt = MagicMock()
    result = await asyncio.wait_for(
        watch.listen(on_interrupt, lambda: "Старый ответ", preferred_language="en"), 1
    )
    assert result == "Мира, объясни другой пример"
    on_interrupt.assert_called_once()
    assert stt.transcribe_buffer.await_count == 2
    assert [call.kwargs for call in stt.transcribe_buffer.call_args_list] == [
        {"confirmation_only": True},
        {"preferred_language": "en"},
    ]
    partial, full = [
        np.frombuffer(c.args[0], dtype=np.int16)
        for c in stt.transcribe_buffer.call_args_list
    ]
    assert partial.size < full.size
    assert full[0] == 1 and full[-1] == 25
    audio.stop.assert_called_once()


@pytest.mark.asyncio
async def test_echo_and_unaddressed_speech_cannot_interrupt(mocker):
    watch, audio, stt = listener(
        mocker,
        frames=60,
        texts=[
            "Мира, привет",
            "фоновый разговор",
            "Mira, another question",
            "Mira, another question please",
        ],
    )
    on_interrupt = MagicMock()
    result = await asyncio.wait_for(
        watch.listen(on_interrupt, lambda: "Мира, привет! Чем помочь?"), 1
    )
    assert result == "Mira, another question please"
    on_interrupt.assert_called_once()
    assert stt.transcribe_buffer.await_count == 4


@pytest.mark.asyncio
async def test_headphone_mode_interrupts_on_vad_and_transcribes_once(mocker):
    watch, audio, stt = listener(mocker, mode="speech", texts=["Another question"])
    on_interrupt = MagicMock()
    assert (
        await asyncio.wait_for(watch.listen(on_interrupt, lambda: "Old answer"), 1)
        == "Another question"
    )
    on_interrupt.assert_called_once()
    stt.transcribe_buffer.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancellation_stops_capture_and_pending_recognition(mocker):
    watch, audio, stt = listener(mocker, frames=1000)
    started, closed = asyncio.Event(), asyncio.Event()

    async def blocked(data, **options):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    stt.transcribe_buffer.side_effect = blocked
    task = asyncio.create_task(watch.listen(MagicMock(), lambda: "Old answer"))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    audio.stop.assert_called_once()


@pytest.mark.asyncio
async def test_maximum_recording_length_is_respected(mocker):
    watch, audio, stt = listener(
        mocker,
        mode="speech",
        texts=["Full phrase"],
        frames=1000,
        max_utterance_s=1,
        events={1: "speech_start"},
    )
    await asyncio.wait_for(watch.listen(MagicMock(), lambda: "Old answer"), 1)
    assert len(stt.transcribe_buffer.call_args.args[0]) <= 16000 * 2


@pytest.mark.asyncio
async def test_rejected_final_recognition_does_not_forward_a_partial_question(mocker):
    watch, audio, stt = listener(mocker, texts=["Мира, объясни", ""])
    assert (
        await asyncio.wait_for(watch.listen(MagicMock(), lambda: "Old answer"), 1)
        == "Мира"
    )


async def test_confirmed_pause_does_not_forward_unaddressed_echo(mocker):
    watch, _, _ = listener(
        mocker,
        texts=[
            "I was somewhere in that valley. Mira stop please.",
            "The valley was inhabited in the seventeenth century.",
        ],
    )
    on_interrupt = MagicMock()
    result = await asyncio.wait_for(
        watch.listen(
            on_interrupt, lambda: "The town started as a settlement by the river."
        ),
        1,
    )
    assert result == "Мира"
    on_interrupt.assert_called_once()


async def test_conflicting_mixed_transcript_does_not_send_the_assistants_reply(mocker):
    watch, _, stt = listener(
        mocker,
        frames=50,
        texts=[
            "Mira, make it possible.",
            "Mira, 1,122 and picked off a golden age in one.",
            "Could you explain that more slowly?",
        ],
    )
    result = await asyncio.wait_for(
        watch.listen(
            MagicMock(),
            lambda: "He took it in 1122 and kicked off a golden age.",
            playback_stopped_at=lambda: 0.65,
        ),
        1,
    )
    assert result == "Could you explain that more slowly?"
    assert stt.transcribe_buffer.await_count == 3


@pytest.mark.parametrize(
    "tail_text,expected",
    [("", "Мира"), ("А какая погода завтра?", "А какая погода завтра?")],
)
async def test_name_only_uses_clean_audio_after_speaker_echo(
    mocker, tail_text, expected
):
    watch, _, stt = listener(
        mocker,
        frames=50,
        texts=["Мира.", tail_text],
    )
    result = await asyncio.wait_for(
        watch.listen(
            MagicMock(),
            lambda: (
                "It's three degrees in Tbilisi, feeling like zero. There is light rain."
            ),
            playback_stopped_at=lambda: 0.65,
        ),
        1,
    )
    assert result == expected
    _, tail = (
        np.frombuffer(call.args[0], dtype=np.int16)
        for call in stt.transcribe_buffer.call_args_list
    )
    assert tail[0] == 29 and tail[-1] == 50


@pytest.mark.asyncio
async def test_name_checks_work_when_max_utterance_is_shorter_than_check_interval(
    mocker,
):
    watch, audio, stt = listener(
        mocker,
        texts=["Мира, другой", "Мира, другой вопрос"],
        frames=1000,
        events={1: "speech_start"},
        max_utterance_s=1,
        barge_in_check_interval_ms=3000,
    )
    on_interrupt = MagicMock()
    result = await asyncio.wait_for(
        watch.listen(on_interrupt, lambda: "Старый ответ"), 1
    )
    assert result == "Мира, другой вопрос"
    on_interrupt.assert_called_once()
    assert len(stt.transcribe_buffer.call_args.args[0]) <= 16000 * 2


@pytest.mark.asyncio
async def test_name_spoken_during_slow_check_is_not_lost_in_a_cadence_gap(mocker):
    watch, audio, stt = listener(
        mocker, frames=140, events={1: "speech_start", 70: "speech_end"}
    )
    original_read = audio.read_timed_async
    latest, calls = 0, 0

    async def read():
        nonlocal latest
        chunk, captured_at = await original_read()
        latest = int(chunk[0, 0])
        return chunk, captured_at

    async def recognize(data, **options):
        nonlocal calls
        calls += 1
        if calls == 1:
            while latest < 90:
                await asyncio.sleep(0)
            return "фоновая речь"
        if calls == 2:
            # The name and its endpoint both arrived during a slower check.
            # Marker 20 has already fallen out of the usual 32-frame window.
            if 20 in np.frombuffer(data, dtype=np.int16):
                return "Мира, другой вопрос"
            return "другой вопрос"
        return "Мира, другой вопрос целиком"

    audio.read_timed_async = read
    stt.transcribe_buffer.side_effect = recognize
    on_interrupt = MagicMock()
    result = await asyncio.wait_for(
        watch.listen(on_interrupt, lambda: "Старый ответ"), 1
    )
    assert result == "Мира, другой вопрос целиком"
    on_interrupt.assert_called_once()
