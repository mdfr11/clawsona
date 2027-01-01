"""Bounded microphone monitoring during speech, with optional name confirmation."""

import asyncio
import re
import time
from collections import deque
from difflib import SequenceMatcher

import numpy as np

from clawsona.timing import log_dialogue, log_timing, stage_timer
from clawsona.vad import CHUNK_SIZE, FRAME_MS, SHORT_COMMAND_SPEECH_MS, VADDetector
from clawsona.wakeword import WakeWordDetector

NAME_CHECK_BUFFER_MS = 8000
ECHO_TAIL_S = 0.25
FIRST_CHECK_MS = 384
_PAUSE_CUE = re.compile(
    r"^(?:(?:пожалуйста|please)[ ,]+)?"
    r"(?P<cue>отмена(?: ответа)?|отмени(?: ответ)?|остановись|стоп|хватит|замолчи|подожди|погоди|помолчи"
    r"|cancel(?: (?:that|this(?: reply)?|the reply))?|stop(?: talking)?|wait|hold on|be quiet|quiet)(?!\w)",
    re.IGNORECASE,
)
_PAUSE_CUE_IN_REPLY = re.compile(r"(?<!\w)" + _PAUSE_CUE.pattern[1:], re.IGNORECASE)
_PAUSE_FILLER = re.compile(
    r"(?:(?:пожалуйста|извини(?:те)?|сорри|please|sorry|i m sorry|i am sorry)(?: |$))*"
)


def interruption_follow_up(text: str) -> str:
    """Keep a new question, without treating a pause or apology as a request."""
    text = text.strip()
    cue = _PAUSE_CUE.match(text)
    if cue is None:
        return text
    suffix = text[cue.end() :].lstrip()
    words = " ".join(re.findall(r"\w+", suffix.casefold()))
    if _PAUSE_FILLER.fullmatch(words):
        return ""
    # "Wait, what about tomorrow?" is a new request. "Wait for the
    # next track" is a complete sentence and retains its verb.
    separators = ",.!?;:—–-"
    if suffix.startswith(tuple(separators)):
        return suffix.lstrip(separators + " ")
    return text


def contains_pause_cue(text: str) -> bool:
    return bool(_PAUSE_CUE_IN_REPLY.search(text))


def is_reply_echo(transcript, reply, names=()):
    """Conservative text guard, not acoustic echo cancellation."""
    if names:
        pattern = (
            r"(?<!\w)(?:"
            + "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
            + r")(?!\w)"
        )
        transcript = re.sub(pattern, "__assistant__", transcript, flags=re.IGNORECASE)
        reply = re.sub(pattern, "__assistant__", reply, flags=re.IGNORECASE)
    heard = re.findall(r"\w+", transcript.casefold().replace("ё", "е"))
    spoken = re.findall(r"\w+", reply.casefold().replace("ё", "е"))
    if not heard or not spoken:
        return False
    match = SequenceMatcher(None, heard, spoken, autojunk=False).find_longest_match()
    return match.size / len(heard) >= 0.8


def _can_stop_without_name(transcript, reply, names):
    cue = _PAUSE_CUE.match(transcript)
    return (
        cue is not None
        and not interruption_follow_up(transcript)
        and not is_reply_echo(cue["cue"], reply, names)
    )


def addressed_interruption(transcript, reply, wake, names=()):
    names = names or (wake.name,)
    if not is_reply_echo(transcript, reply, names) and (
        wake.extract(transcript) is not None
        or _can_stop_without_name(transcript, reply, names)
    ):
        return transcript
    # A microphone may hear the tail of playback before the direct address.
    for word in re.finditer(r"\b\w+", transcript):
        suffix = transcript[word.start() :]
        command = wake.extract(suffix)
        prefix = transcript[: word.start()].rstrip()
        if command is None:
            if prefix.endswith((".", "!", "?", "…")) and _can_stop_without_name(
                suffix, reply, names
            ):
                return suffix
            continue
        if is_reply_echo(suffix, reply, names):
            continue
        if is_reply_echo(prefix, reply, names):
            return suffix
        # If Whisper garbles the echo before a separate, named stop command,
        # allow only that command. An arbitrary question still needs a known
        # echo prefix, and the assistant's own stop cue must never trigger it.
        if (
            prefix.endswith((".", "!", "?", "…"))
            and command
            and not interruption_follow_up(command)
        ):
            return suffix
    return None


def _agrees_with_confirmation(request, confirmed_request):
    # The full buffer still contains audio recorded while the speakers were
    # active. A different request can be the reply with the name prepended by STT.
    first_words = re.findall(r"\w+", confirmed_request.casefold().replace("ё", "е"))[:3]
    words = re.findall(r"\w+", request.casefold().replace("ё", "е"))
    return bool(first_words) and words[: len(first_words)] == first_words


class BargeInListener:
    def __init__(self, config, audio, stt):
        self._config, self._audio, self._stt = config, audio, stt
        self._wake = WakeWordDetector(config.assistant_name, config.assistant_aliases)
        self._names = [config.assistant_name, *config.assistant_aliases]
        by_name = config.barge_in_mode == "name"
        self._check_stop_word = (
            by_name and config.stt_provider == "tinyasr" and config.stt_language == "ru"
        )
        self._vad = VADDetector(
            config.vad_silence_duration_ms,
            min(SHORT_COMMAND_SPEECH_MS, config.barge_in_min_speech_ms)
            if by_name
            else config.barge_in_min_speech_ms,
            config.vad_threshold if by_name else max(0.7, config.vad_threshold),
        )

    async def _transcribe(self, chunks, stage, *, preferred_language=None):
        options = (
            {"preferred_language": preferred_language} if preferred_language else {}
        )
        if stage == "barge_in_check" and self._config.stt_provider in (
            "local",
            "tinyasr",
        ):
            options["confirmation_only"] = True
        with stage_timer(
            stage,
            provider=self._config.stt_provider,
            window_audio_ms=len(chunks) * FRAME_MS,
        ):
            return (
                await self._stt.transcribe_buffer(
                    np.concatenate(chunks).tobytes(), **options
                )
            ).strip()

    async def listen(
        self, notify, reply_text, *, playback_stopped_at=None, preferred_language=None
    ):
        """Notify promptly on confirmation; keep recording the rest of the phrase."""
        config = self._config
        maximum = int(config.max_utterance_s * config.sample_rate / CHUNK_SIZE)
        interval = min(maximum, max(1, config.barge_in_check_interval_ms // FRAME_MS))
        first_window = min(interval, FIRST_CHECK_MS // FRAME_MS)
        regular_window = max(interval * 2, 32)
        recent = deque(
            maxlen=min(maximum, max(regular_window, NAME_CHECK_BUFFER_MS // FRAME_MS))
        )
        self._vad.reset()
        stop_word = None
        if self._check_stop_word:
            from clawsona.stop_word import StopWordDetector

            stop_word = StopWordDetector()
        check = None
        snapshot, tail, recorded = [], [], []
        confirmed = speaking = False
        confirmed_request = ""
        clean_tail_start = None
        speech_finished = False
        frames, next_check = 0, first_window
        last_check_frame = None
        check_started = None
        spoken = ""
        try:
            self._audio.start()
            while True:
                # Unlike wait_for on Python 3.11, timeout does not lose an
                # external cancellation racing with a completed audio read.
                async with asyncio.timeout(config.audio_read_timeout_s):
                    chunk, captured_at = await self._audio.read_timed_async()
                event = self._vad.process_chunk(chunk)
                frames += 1
                recent.append(chunk)
                if (
                    not confirmed
                    and stop_word is not None
                    and stop_word.detect(recent, self._vad.last_probability)
                    and _can_stop_without_name("стоп", reply_text(), self._names)
                ):
                    notify()
                    log_timing("barge_in_confirm", 0, mode="stop", detector="acoustic")
                    return config.assistant_name
                if check is not None:
                    tail.append(chunk)
                    if len(snapshot) + len(tail) >= maximum and not check.done():
                        # Never grow a recording while a slow recognizer catches up.
                        await check
                if confirmed:
                    if clean_tail_start is None and playback_stopped_at is not None:
                        stopped_at = playback_stopped_at()
                        if (
                            stopped_at is not None
                            and captured_at >= stopped_at + ECHO_TAIL_S
                        ):
                            clean_tail_start = len(recorded)
                    recorded.append(chunk)
                if event == "speech_start":
                    speaking = True
                    if config.barge_in_mode == "speech" and not confirmed:
                        recorded = list(recent)
                        confirmed = True
                        notify()
                        log_timing(
                            "barge_in_detect",
                            config.barge_in_min_speech_ms / 1000,
                            mode="speech",
                            estimated=True,
                        )
                    elif not confirmed and check is None:
                        # Wait for the rest of a short word when speech starts
                        # after the listener has already been open for a while.
                        next_check = max(next_check, frames + first_window // 2)
                elif event == "speech_end":
                    speaking = False
                    speech_finished = True
                if check is not None and check.done():
                    candidate = check.result()
                    addressed = addressed_interruption(
                        candidate, spoken, self._wake, self._names
                    )
                    decision = (
                        "accepted"
                        if addressed is not None
                        else "echo"
                        if is_reply_echo(candidate, spoken, self._names)
                        else "not_addressed"
                    )
                    if config.log_transcripts:
                        log_dialogue(
                            "BARGE_IN_TRANSCRIPT", text=candidate, decision=decision
                        )
                    check = None
                    if decision == "accepted":
                        request = self._wake.extract(addressed)
                        if request is None:
                            request = addressed
                        confirmed_request = interruption_follow_up(request)
                        stop_only = bool(request) and not confirmed_request
                        notify()
                        log_timing(
                            "barge_in_confirm",
                            time.perf_counter() - check_started,
                            mode="stop" if stop_only else "name",
                            window_audio_ms=len(snapshot) * FRAME_MS,
                        )
                        if stop_only:
                            return config.assistant_name
                        recorded = (snapshot + tail)[:maximum]
                        confirmed = True
                    snapshot, tail = [], []
                if confirmed and (not speaking or len(recorded) >= maximum):
                    break
                if (
                    not confirmed
                    and config.barge_in_mode == "name"
                    and check is None
                    and len(recent) >= first_window
                    and (speaking and frames >= next_check or speech_finished)
                ):
                    window = regular_window
                    if last_check_frame is not None:
                        # Scan the audio that arrived during a slower check, plus
                        # overlap for a name split across the two windows.
                        window = max(window, frames - last_check_frame + interval)
                    snapshot, tail = list(recent)[-window:], []
                    last_check_frame = frames
                    speech_finished = False
                    check_started = time.perf_counter()
                    # Count recognition time toward the cadence. Adding another
                    # whole interval afterwards creates gaps in rolling windows
                    # and can lose a name spoken while Whisper was busy.
                    next_check = frames + interval
                    spoken = reply_text()
                    check = asyncio.create_task(
                        self._transcribe(snapshot, "barge_in_check")
                    )
        finally:
            self._audio.stop()
            if check is not None:
                check.cancel()
                await asyncio.gather(check, return_exceptions=True)
        # Full endpointing remains the usual conversation silence setting. A
        # partial name check must never become a truncated question to the model.
        if config.barge_in_mode == "speech":
            return await self._transcribe(
                recorded, "barge_in_stt", preferred_language=preferred_language
            )

        if confirmed_request:
            latest = reply_text()
            if latest != spoken:
                spoken = f"{spoken} {latest}"
            text = await self._transcribe(
                recorded, "barge_in_stt", preferred_language=preferred_language
            )
            addressed = addressed_interruption(text, spoken, self._wake, self._names)
            request = self._wake.extract(addressed) if addressed is not None else None
            if (
                request
                and _agrees_with_confirmation(
                    interruption_follow_up(request), confirmed_request
                )
                and not is_reply_echo(request, spoken, self._names)
            ):
                return addressed
            if text and config.log_transcripts:
                log_dialogue(
                    "BARGE_IN_TRANSCRIPT", text=text, decision="discarded_overlap"
                )

        # A bare name or a conflicting decode confirms only the interruption.
        # Use the question captured after playback and its acoustic tail.
        if clean_tail_start is not None:
            tail_text = await self._transcribe(
                recorded[clean_tail_start:],
                "barge_in_tail_stt",
                preferred_language=preferred_language,
            )
            if tail_text and not is_reply_echo(tail_text, spoken, self._names):
                return tail_text
        return config.assistant_name
