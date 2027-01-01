import asyncio
import enum
import logging
import re
import time
from collections import deque
from contextlib import AsyncExitStack, aclosing, nullcontext

import numpy as np

from clawsona.deepseek_chat import DeepSeekChat, needs_openclaw
from clawsona.languages import requested_conversation_language, transcript_language
from clawsona.music_commands import music_reply, parse_music_command
from clawsona.prompts import VOICE_INPUT_INSTRUCTIONS, build_system_prompt
from clawsona.timing import (
    log_dialogue,
    log_timing,
    mark_capture_complete,
    observe_audio_start,
    stage_timer,
    timing_context,
    trace_turn,
)
from clawsona.vad import CHUNK_SIZE, FRAME_MS

logger = logging.getLogger(__name__)
STOP_PHRASES = {
    "стоп",
    "хватит",
    "спасибо пока",
    "до свидания",
    "пока",
    "bye",
    "goodbye",
    "see you",
}
RESET_PHRASES = {"новый разговор", "забудь разговор", "начнём заново", "начнем заново"}


class _EarlyReply:
    """Prime the first chunk without speaking or committing the turn."""

    def __init__(self):
        self.session = None
        self.text = ""
        self.chunks = None
        self.first = None

    def start(self, text, chunks):
        self.text = text
        self.chunks = chunks
        self.first = asyncio.create_task(anext(chunks))

    def matches(self, transcript):
        return (
            self.text == transcript
            and self.first is not None
            and (
                not self.first.done()
                or not self.first.cancelled()
                and self.first.exception() is None
            )
        )

    async def close(self):
        self.text = ""
        if self.session is not None:
            self.session.discard()
        if self.first is not None:
            self.first.cancel()
            await asyncio.gather(self.first, return_exceptions=True)
            # The first chunk may already be buffered. Close the HTTP stream now.
            await self.chunks.aclose()
            self.first = None

    async def confirmed_chunks(self):
        yield await self.first
        async for chunk in self.chunks:
            yield chunk


class State(enum.Enum):
    IDLE = "IDLE"
    WAKE = "WAKE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"


class Orchestrator:
    def __init__(
        self,
        config,
        audio,
        wakeword,
        vad,
        stt,
        chat,
        tts,
        *,
        music=None,
        display=None,
        files=None,
    ):
        self._config = config
        self._audio = audio
        self._wakeword = wakeword
        self._vad = vad
        self._stt = stt
        self._chat = chat
        self._direct = (
            DeepSeekChat(config)
            if config.deepseek_direct_chat
            and config.openclaw_streaming
            and audio is not None
            else None
        )
        self._tts = tts
        self._music = music if "music" in config.enabled_modules else None
        self._display = display
        self._files = files
        self._state = State.IDLE
        self._conversation_history: list[dict] = []
        self._conversation_language = None
        self._pending_transcript = None
        self._visible_reply = None
        self._screen_stop_requested = False
        self._interrupted_reply = False
        self._interruption_context = False
        self._barge_listener = None
        self._mic_enabled = asyncio.Event()
        self._mic_enabled.set()
        self._mic_capture = None
        self._mic_generation = 0

    def _transition(self, new_state: State) -> None:
        logger.debug("State: %s → %s", self._state.value, new_state.value)
        self._state = new_state

    def _show_phase(self, phase, caption=""):
        if self._display is not None:
            self._display.update(phase, caption)

    def interrupt_reply(self) -> None:
        reply = self._visible_reply
        if reply is not None and not reply.done() and not reply.cancelling():
            self._screen_stop_requested = True
            self._show_phase("stopping")
            reply.cancel()

    async def set_microphone_muted(self, muted: bool) -> None:
        if muted == (not self._mic_enabled.is_set()):
            return
        if self._display is not None:
            self._display.muted = muted
        if not muted:
            self._mic_enabled.set()
            return
        self._mic_enabled.clear()
        self._mic_generation += 1
        self._pending_transcript = None
        capture = self._mic_capture
        if capture is not None and not capture.done():
            capture.cancel()
            await asyncio.gather(capture, return_exceptions=True)

    async def _capture_from_microphone(self, capture, *args, **kwargs):
        if self._display is None:
            return await capture(*args, **kwargs)
        if not self._mic_enabled.is_set():
            return None
        generation = self._mic_generation
        self._mic_capture = task = asyncio.create_task(capture(*args, **kwargs))
        try:
            result = await task
            return result if generation == self._mic_generation else None
        except asyncio.CancelledError:
            if (
                generation == self._mic_generation
                or asyncio.current_task().cancelling()
            ):
                raise
            return None
        finally:
            self._mic_capture = None

    def _music_requires_address(self) -> bool:
        return bool(
            self._music is not None
            and self._music.is_audible
            and self._config.music_follow_up != "all"
        )

    def reset_conversation(self) -> None:
        self._conversation_history.clear()
        if self._files is not None:
            self._files.reset()
        if self._display is not None:
            self._display.clear_file()
        self._conversation_language = None
        self._interruption_context = False
        self._chat.reset_session()

    def _remember_conversation_language(self, transcript: str) -> None:
        if self._config.stt_provider != "local" or self._config.stt_language != "auto":
            return
        if requested := requested_conversation_language(transcript):
            self._conversation_language = requested
        elif language := transcript_language(transcript):
            confident = getattr(self._stt, "last_confident_language", None)
            decoded = getattr(self._stt, "last_language", None)
            # A coherent transcription can start the dialogue even when
            # the language detector assigned a low probability to the audio.
            if confident == language or (
                self._conversation_language is None and decoded == language
            ):
                self._conversation_language = language

    @staticmethod
    def command(text: str) -> str | None:
        normalized = re.sub(r"[^\w\s]", "", text.lower()).strip()
        normalized = " ".join(normalized.split())
        if normalized in STOP_PHRASES:
            return "stop"
        if normalized in RESET_PHRASES:
            return "reset"
        return None

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        active_until = 0.0
        continuous = self._config.activation == "continuous"
        try:
            while True:
                await self._mic_enabled.wait()
                active = continuous or loop.time() < active_until
                self._transition(State.LISTENING if active else State.IDLE)
                self._show_phase("ready" if active else "idle")
                with trace_turn() as turn:
                    try:
                        active_until = await self._handle_turn(
                            active, active_until, continuous, turn
                        )
                    except Exception:
                        turn.result = "error"
                        self._conversation_language = None
                        logger.exception("Ошибка реплики; возвращаюсь к ожиданию")
                        self._show_phase("error")
                        try:
                            await self._speak(
                                "Не получилось ответить. Попробуй ещё раз."
                            )
                        except Exception:
                            logger.warning("Не удалось озвучить сообщение об ошибке")
                        active_until = 0.0
                        self._show_phase("error")
                        await asyncio.sleep(self._config.error_retry_delay_s)
        finally:
            if self._direct is not None:
                await self._direct.close()
            self._audio.stop()
            stop_tts = getattr(self._tts, "stop", None)
            if stop_tts:
                stop_tts()

    async def _handle_turn(self, active, active_until, continuous, turn) -> float:
        async with AsyncExitStack() as pending:
            return await self._process_turn(
                active, active_until, continuous, turn, pending
            )

    async def _process_turn(self, active, active_until, continuous, turn, pending):
        loop = asyncio.get_running_loop()
        self._interrupted_reply = False
        early = None
        timeout = self._config.conversation_timeout_s
        if active and not continuous:
            timeout = max(0.001, active_until - loop.time())
        confirmed_interruption = self._pending_transcript is not None
        if not active and not confirmed_interruption:
            self._conversation_language = None
        if confirmed_interruption:
            transcript, self._pending_transcript = self._pending_transcript, None
            active = True  # The interruption has already passed activation.
        else:
            generation = self._mic_generation
            if (
                active
                and self._config.vad_early_reply
                and self._config.vad_adaptive_pause
                and self._config.stt_provider == "tinyasr"
                and (self._direct is not None or self._streaming_allowed())
                and not self._music_requires_address()
            ):
                early = _EarlyReply()
                pending.push_async_callback(early.close)
            transcript = await self._capture_from_microphone(
                self._listen_and_transcribe,
                timeout_s=timeout,
                active=active,
                early=early,
            )
            if generation != self._mic_generation:
                turn.result = "muted"
                self._conversation_language = None
                return 0.0
        if transcript is None:
            self._conversation_language = None
            if active and not continuous:
                logger.info(
                    "Пауза диалога превысила %g с; снова жду обращение по имени",
                    self._config.conversation_timeout_s,
                )
            turn.result = "timeout"
            return 0.0
        if not transcript:
            # Rejected noise must neither invoke the model nor extend a window.
            turn.result = "rejected_audio"
            if self._config.log_transcripts:
                candidate = getattr(self._stt, "last_transcript", "")
                reason = getattr(self._stt, "last_rejection_reason", None)
                log_dialogue(
                    "TRANSCRIPT",
                    text=candidate if isinstance(candidate, str) else "",
                    decision="rejected",
                    reason=reason if isinstance(reason, str) else "empty_transcript",
                )
            return active_until
        music_restricted = self._music_requires_address() and not confirmed_interruption
        bare_control = (
            parse_music_command(transcript) if self._music is not None else None
        )
        music_control_active = bool(
            music_restricted
            and self._config.music_follow_up == "commands"
            and bare_control is not None
        )
        require_music_name = music_restricted and not music_control_active
        wake = self._wakeword
        if require_music_name and wake is None:
            from clawsona.wakeword import WakeWordDetector

            wake = WakeWordDetector(
                self._config.assistant_name, self._config.assistant_aliases
            )
        with stage_timer("activation") as metrics:
            addressed = wake.extract(transcript) if wake else None
            metrics["result"] = (
                "addressed"
                if addressed is not None
                else "ignored_music"
                if require_music_name
                else "follow_up"
                if active or music_control_active
                else "ignored"
            )
        if self._config.log_transcripts:
            log_dialogue("TRANSCRIPT", text=transcript, decision=metrics["result"])
        if addressed is None and (
            not (active or music_control_active) or require_music_name
        ):
            turn.result = "not_addressed"
            return active_until
        name_only = addressed == ""
        if addressed is not None:
            self._transition(State.WAKE)
            logger.info("Распознано обращение по имени")
            transcript = addressed or self._config.assistant_name
        control = bare_control
        if self._music is not None and addressed is not None:
            control = parse_music_command(transcript)
        if control is not None and not (
            self._music.has_playback_context
            or re.search(
                r"\b(?:музык\w*|трек\w*|песн\w*|music|song|track)\b",
                transcript.casefold(),
            )
        ):
            # An enabled integration alone must not turn a lesson's "continue"
            # or "next" into a music action when no track has been selected.
            control = None
        if control is not None:
            self._show_phase("thinking", transcript)
            await self._control_music(control, transcript)
            turn.result = "music_control"
            if self._interrupted_reply:
                return loop.time() + self._config.conversation_timeout_s
            # A playback acknowledgment is not a conversational reply. In
            # particular, pausing music must not invite TV/background speech
            # into a freshly opened (and then endlessly renewed) chat window.
            return active_until if self._config.follow_up_without_name else 0.0
        command = self.command(transcript)
        if transcript.lower().strip(" .!?") in {"стоп", "хватит"}:
            command = None
        if command == "stop":
            self._conversation_language = None
            self._show_phase("thinking", transcript)
            await self._speak(
                "See you." if re.search(r"[A-Za-z]", transcript) else "До встречи."
            )
            turn.result = "stop"
            return 0.0
        if command == "reset":
            self.reset_conversation()
            await self._think_and_speak("Давай начнём новый разговор.")
            turn.result = "reset"
            return loop.time() + self._config.conversation_timeout_s
        if not name_only:
            self._remember_conversation_language(transcript)
        if early is not None and early.matches(transcript):
            await self._think_and_speak(transcript, early=early)
        else:
            if early is not None:
                await early.close()
            await self._think_and_speak(transcript)
        turn.result = "interrupted" if self._interrupted_reply else "reply"
        return (
            loop.time() + self._config.conversation_timeout_s
            if name_only
            or self._config.follow_up_without_name
            or self._interrupted_reply
            else 0.0
        )

    async def _speak(self, text, *, interruptible=True, on_start=None):
        async def speak():
            async with self._pause_music():
                with stage_timer(
                    "tts_total", provider=self._config.tts_provider, chars=len(text)
                ):
                    if self._display is None and on_start is None:
                        await self._tts.speak(text)
                        return
                    loop = asyncio.get_running_loop()
                    delivering = True

                    def show_speaking():
                        if delivering:
                            self._show_phase("speaking", text)

                    def on_audio():
                        if on_start is not None:
                            on_start()
                        if self._display is not None:
                            # Piper reports its first PCM from a worker thread.
                            loop.call_soon_threadsafe(show_speaking)

                    try:
                        with observe_audio_start(on_audio):
                            await self._tts.speak(text)
                    finally:
                        delivering = False

        if interruptible:
            await self._with_barge_in(speak, lambda: text)
        else:
            await speak()

    async def _with_barge_in(self, deliver, reply_text, speaking=None):
        if self._display is None:
            return await self._monitor_reply(deliver, reply_text, speaking)
        reply = asyncio.create_task(self._monitor_reply(deliver, reply_text, speaking))
        self._visible_reply = reply
        try:
            return await reply
        except asyncio.CancelledError:
            if not self._screen_stop_requested or asyncio.current_task().cancelling():
                raise
            self._interrupted_reply = self._interruption_context = True
            logger.info("Ответ прерван с экрана; жду следующую реплику")
            return True
        finally:
            self._visible_reply = None
            self._screen_stop_requested = False

    async def _monitor_reply(self, deliver, reply_text, speaking):
        if (
            not self._config.barge_in_enabled
            or self._audio is None
            or not self._mic_enabled.is_set()
        ):
            await deliver()
            return False
        if self._barge_listener is None:
            from clawsona.barge_in import BargeInListener

            try:
                self._barge_listener = BargeInListener(
                    self._config, self._audio, self._stt
                )
            except Exception:
                logger.warning(
                    "Не удалось включить прерывание голосом для этого ответа"
                )
                await deliver()
                return False
        interrupted = asyncio.Event()
        playback_stopped_at = None

        async def listen():
            if speaking is not None:
                await speaking.wait()
            options = (
                {"preferred_language": self._conversation_language}
                if self._conversation_language
                else {}
            )
            return await self._capture_from_microphone(
                self._barge_listener.listen,
                interrupted.set,
                reply_text,
                playback_stopped_at=lambda: playback_stopped_at,
                **options,
            )

        reply = asyncio.create_task(deliver())
        listener = asyncio.create_task(listen())
        signal = asyncio.create_task(interrupted.wait())
        try:
            done, _ = await asyncio.wait(
                {reply, listener, signal}, return_when=asyncio.FIRST_COMPLETED
            )
            if interrupted.is_set():
                self._interrupted_reply = self._interruption_context = True
                logger.info("Ответ прерван пользователем; дослушиваю новую реплику")
                async with self._pause_music():
                    with stage_timer("barge_in_stop"):
                        reply.cancel()
                        await asyncio.gather(reply, return_exceptions=True)
                        playback_stopped_at = time.perf_counter()
                    self._transition(State.LISTENING)
                    self._show_phase("listening")
                    try:
                        transcript = await listener
                    except Exception:
                        logger.warning(
                            "Не удалось распознать прерывание; жду следующую реплику"
                        )
                        transcript = ""
                if transcript:
                    from clawsona.barge_in import interruption_follow_up, is_reply_echo
                    from clawsona.wakeword import WakeWordDetector

                    wake = WakeWordDetector(
                        self._config.assistant_name, self._config.assistant_aliases
                    )
                    addressed = wake.extract(transcript)
                    request = addressed if addressed is not None else transcript
                    follow_up = interruption_follow_up(request)
                    pending = transcript if follow_up == request else follow_up
                    if follow_up and (
                        self._config.barge_in_mode == "speech"
                        or not is_reply_echo(
                            follow_up,
                            reply_text(),
                            [
                                self._config.assistant_name,
                                *self._config.assistant_aliases,
                            ],
                        )
                    ):
                        self._pending_transcript = pending
                    if self._config.log_transcripts:
                        log_dialogue("BARGE_IN_INPUT", text=transcript)
                return True
            if listener in done:
                # A broken monitoring microphone must not discard a valid reply.
                try:
                    listener.result()
                except Exception:
                    logger.warning("Прерывание голосом недоступно для этого ответа")
            await reply
            return False
        finally:
            for task in (reply, listener, signal):
                if not task.done():
                    task.cancel()
            await asyncio.gather(reply, listener, signal, return_exceptions=True)

    async def _control_music(self, command, transcript):
        from clawsona.music import MusicControlError
        from clawsona.music_playback import PlaybackError

        english = bool(re.search(r"[a-zA-Z]", transcript))
        previous_reply = next(
            (
                message["content"]
                for message in reversed(self._conversation_history)
                if message["role"] == "assistant"
            ),
            "",
        )
        if re.search(r"[a-zA-Z]", previous_reply) and not re.search(
            r"[а-яА-ЯёЁ]", previous_reply
        ):
            english = True
        async with self._pause_music():
            try:
                with stage_timer("music_control", action=command.action):
                    async with asyncio.timeout(40):
                        result = await self._music.command(
                            command.action, **command.options()
                        )
                reply = music_reply(command, result, english=english)
            except (MusicControlError, PlaybackError, TimeoutError) as exc:
                if english:
                    reply = "I couldn't complete the music command. Please try again."
                else:
                    reply = (
                        str(exc)
                        or "Музыкальная команда не завершилась вовремя. Попробуй ещё раз."
                    )
            await self._speak(reply)

    def _pause_music(self):
        if self._music is not None and self._config.music_pause_during_speech:
            return self._music.pause_for_speech()
        return nullcontext()

    async def _listen_and_transcribe(
        self, timeout_s: float | None = None, *, active: bool = False, early=None
    ) -> str | None:
        async with AsyncExitStack() as pending:
            return await self._capture_and_transcribe(timeout_s, active, pending, early)

    async def _capture_and_transcribe(
        self, timeout_s, active, pending, early
    ) -> str | None:
        self._transition(State.LISTENING)
        adaptive_pause = (
            self._config.vad_adaptive_pause
            and active
            and not self._music_requires_address()
        )
        self._vad.reset(adaptive_pause=adaptive_pause)
        pre_roll_ms = max(
            self._config.vad_pre_roll_ms, self._config.vad_min_speech_ms + 4 * FRAME_MS
        )
        pre_roll = deque(maxlen=(pre_roll_ms + FRAME_MS - 1) // FRAME_MS)
        chunks = []
        speech_started = False
        show_capture = False
        speech_started_at = None
        capture_started = time.perf_counter()
        vad_s = 0.0
        frames = 0
        end_reason = "interrupted"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (
            self._config.conversation_timeout_s if timeout_s is None else timeout_s
        )
        recorded_samples = 0
        preview = None
        preview_current = False
        preview_requested = False
        stream = None

        async def transcribe(parts):
            options = (
                {"preferred_language": self._conversation_language}
                if active
                and self._conversation_language
                and not self._music_requires_address()
                else {}
            )
            text = await self._stt.transcribe_buffer(
                np.concatenate(parts).tobytes(), **options
            )
            return text.strip()

        async def transcribe_preview(parts):
            with stage_timer("stt_preview", provider=self._config.stt_provider):
                return await transcribe(parts)

        async def prepare_reply(capture, draft):
            with stage_timer("stt_preview", provider="tinyasr"):
                text = (await capture.finish()).strip()
            if not text or self.command(text) or self._name_only(text):
                return text
            if self._wakeword and self._wakeword.extract(text) is not None:
                return text
            if self._music is not None and parse_music_command(text):
                return text
            _, messages, direct = self._model_input(text)
            if not direct:
                if not self._streaming_allowed():
                    return text
                draft.session = self._chat.new_draft()
            draft.start(
                text,
                self._model_chunks(
                    messages, stream=True, draft=draft.session, direct=direct
                ),
            )
            log_timing("early_reply_started", 0)
            return text

        async def settle_preview(task):
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        with stage_timer("capture_total") as metrics:
            try:
                with stage_timer("audio_open"):
                    self._audio.start()
                while True:
                    if not speech_started and loop.time() >= deadline:
                        metrics["result"] = "timeout"
                        return None
                    timeout = self._config.audio_read_timeout_s
                    if not speech_started:
                        timeout = min(timeout, max(0.001, deadline - loop.time()))
                    try:
                        async with asyncio.timeout(timeout):
                            chunk = await self._audio.read_async()
                    except TimeoutError as exc:
                        if not speech_started and loop.time() >= deadline:
                            metrics["result"] = "timeout"
                            return None
                        raise RuntimeError("Микрофон перестал передавать звук") from exc
                    before = time.perf_counter()
                    event = self._vad.process_chunk(chunk)
                    vad_s += time.perf_counter() - before
                    frames += 1
                    if not speech_started:
                        pre_roll.append(chunk)
                        if event != "speech_start":
                            continue
                        speech_started = True
                        # The recognizer checks the name after capture. Keep
                        # unconfirmed background speech off the display.
                        show_capture = (
                            self._display is not None
                            and active
                            and not self._music_requires_address()
                        )
                        if show_capture:
                            self._show_phase("listening")
                        speech_started_at = time.perf_counter()
                        chunks.extend(pre_roll)
                        recorded_samples = len(pre_roll) * CHUNK_SIZE
                        if self._config.stt_provider == "tinyasr":
                            stream = await pending.enter_async_context(
                                self._stt.stream()
                            )
                            stream.feed(np.concatenate(chunks).tobytes())
                    else:
                        chunks.append(chunk)
                        recorded_samples += chunk.size
                        if stream is not None:
                            stream.feed(chunk.tobytes())
                    if event == "speech_end":
                        metrics["result"] = "speech"
                        end_reason = metrics["end_reason"] = "silence"
                        for field in ("end_silence_ms", "end_silence_target_ms"):
                            value = getattr(self._vad, f"last_{field}", None)
                            if isinstance(value, (int, float)):
                                metrics[field] = value
                        break
                    if (
                        recorded_samples
                        >= self._config.max_utterance_s * self._config.sample_rate
                    ):
                        metrics["result"] = "max_length"
                        end_reason = metrics["end_reason"] = "max_length"
                        logger.info("Достигнута максимальная длина реплики")
                        break
                    if event == "speech_pause":
                        preview_requested = self._config.stt_provider == "local"
                        if (
                            early is not None
                            and self._vad.short_pause
                            and stream is not None
                        ):
                            preview = asyncio.create_task(prepare_reply(stream, early))
                            pending.push_async_callback(settle_preview, preview)
                            preview_current = True
                            stream = None
                    elif event == "speech_resume":
                        preview_requested = False
                        preview_current = False
                        if early is not None and stream is None:
                            preview.cancel()
                            preview = None
                            await early.close()
                            log_timing("early_reply_cancelled", 0)
                            stream = await pending.enter_async_context(
                                self._stt.stream()
                            )
                            stream.feed(np.concatenate(chunks).tobytes())
                    if preview_requested and (preview is None or preview.done()):
                        preview = asyncio.create_task(transcribe_preview(tuple(chunks)))
                        pending.push_async_callback(settle_preview, preview)
                        preview_requested = False
                        preview_current = True
            finally:
                with stage_timer("audio_close"):
                    self._audio.stop()
                finished = time.perf_counter()
                log_timing(
                    "capture_wait", (speech_started_at or finished) - capture_started
                )
                log_timing("vad_stream", vad_s, processed_audio_ms=frames * FRAME_MS)
                if speech_started_at is not None:
                    mark_capture_complete()
                    log_timing(
                        "capture_record",
                        finished - speech_started_at,
                        audio_ms=round(recorded_samples / 16, 1),
                        end_silence_config_ms=self._config.vad_silence_duration_ms,
                        adaptive_pause=adaptive_pause,
                        preroll_config_ms=self._config.vad_pre_roll_ms,
                        end_reason=end_reason,
                        **{
                            field: metrics[field]
                            for field in ("end_silence_ms", "end_silence_target_ms")
                            if field in metrics
                        },
                    )
        if not chunks:
            return None
        self._transition(State.TRANSCRIBING)
        if show_capture:
            self._show_phase("transcribing")
        with stage_timer("stt_total", provider=self._config.stt_provider) as metrics:
            if stream is not None:
                return await stream.finish()
            if preview is not None:
                metrics["preview_used"] = False
                try:
                    # The local recognizer must finish before it can decode again.
                    text = await asyncio.shield(preview)
                except Exception:
                    logger.debug("Не удалось распознать реплику до конца паузы")
                else:
                    if preview_current and end_reason == "silence" and text:
                        metrics["preview_used"] = True
                        return text
            return await transcribe(chunks)

    async def _model_chunks(self, messages, *, stream, draft=None, direct=False):
        started = time.perf_counter()
        provider_wait = 0.0
        chars = 0
        first = True
        with stage_timer(
            "llm",
            provider="deepseek" if direct else "openclaw",
            model=self._direct.model if direct else self._config.chat_model,
        ) as metrics:
            if direct:
                chunks = self._direct.chat_stream(messages)
            elif draft is not None:
                chunks = self._chat.chat_stream(messages, stream=True, draft=draft)
            elif stream:
                chunks = self._chat.chat_stream(messages, stream=True)
            else:
                chunks = self._chat.chat_stream(messages)
            async with aclosing(chunks):
                try:
                    while True:
                        before = time.perf_counter()
                        try:
                            chunk = await anext(chunks)
                        except StopAsyncIteration:
                            break
                        finally:
                            provider_wait += time.perf_counter() - before
                        chars += len(chunk)
                        if first and chunk.strip():
                            first = False
                            log_timing(
                                "llm_first_text",
                                time.perf_counter() - started,
                            )
                        yield chunk
                finally:
                    metrics["provider_wait_ms"] = round(provider_wait * 1000, 3)
                    metrics["chars"] = chars

    def _streaming_allowed(self):
        modules = self._config.openclaw_tool_modules
        return (
            self._config.openclaw_streaming
            and self._audio is not None
            and (not modules or "search" in modules)
        )

    def _name_only(self, transcript):
        return transcript.strip().casefold() == self._config.assistant_name.casefold()

    def _model_input(self, transcript):
        tool_modules = self._config.openclaw_tool_modules
        direct = (
            self._direct is not None
            and not self._name_only(transcript)
            and not needs_openclaw(transcript, self._conversation_history)
        )
        reply_language = None
        if self._audio is not None:
            if not self._name_only(transcript):
                reply_language = requested_conversation_language(
                    transcript
                ) or transcript_language(transcript)
            reply_language = reply_language or self._conversation_language
        history = (
            self._conversation_history[-2 * (self._config.max_history_turns - 1) :]
            if self._config.max_history_turns > 1
            else []
        )
        user_message = {"role": "user", "content": transcript}
        messages = [
            {
                "role": "system",
                "content": build_system_prompt(
                    self._config.assistant_name,
                    agent=not direct,
                    reply_language=reply_language,
                    tool_modules=tool_modules,
                ),
            },
            *history,
            user_message,
        ]
        if self._audio is not None:
            messages.insert(1, {"role": "system", "content": VOICE_INPUT_INSTRUCTIONS})
        if self._interruption_context:
            messages.insert(
                1,
                {
                    "role": "system",
                    "content": (
                        "The user interrupted the previous spoken answer and may not "
                        "have heard it in full. Respond to the new request; do not resume "
                        "the interrupted answer unless asked."
                    ),
                },
            )
        return reply_language, messages, direct

    async def _think_and_speak(self, transcript: str, *, early=None) -> None:
        self._transition(State.THINKING)
        self._show_phase("thinking", transcript)
        name_only = self._name_only(transcript)
        reply_language, messages, direct = self._model_input(transcript)
        stream_reply = direct or (self._streaming_allowed() and not name_only)
        if self._config.log_transcripts:
            log_dialogue(
                "MODEL_INPUT",
                text=transcript,
                input_mode="voice" if self._audio is not None else "text",
                reply_language=reply_language,
            )
        reply_started = time.perf_counter()
        user_message = messages[-1]
        history = [m for m in messages[:-1] if m["role"] != "system"]
        if self._files is not None:
            self._files.record_message(user_message)
        if early is not None:
            if early.session is not None:
                early.session.confirm()
            log_timing("early_reply_confirmed", 0)
        sentences: asyncio.Queue = asyncio.Queue(maxsize=4)
        response = []
        completed_speech = []
        speaking = asyncio.Event()
        active_clip = ""
        recent_clips = deque()
        first_sentence = True
        guard_echo = (
            self._audio is not None
            and self._config.barge_in_enabled
            and self._config.barge_in_mode == "name"
            and self._mic_enabled.is_set()
        )
        # Send most cloud replies in one call to avoid pauses between sentences.
        whole_reply = self._config.tts_provider == "elevenlabs" and not stream_reply

        async def enqueue(sentence):
            nonlocal first_sentence
            if first_sentence:
                first_sentence = False
                log_timing("reply_first_sentence", time.perf_counter() - reply_started)
            await sentences.put(sentence)

        async def send_sentences(buffer):
            parts = re.split(r"(?<=[.!?…])\s+", buffer)
            for sentence in parts[:-1]:
                if sentence.strip():
                    await enqueue(sentence.strip())
            buffer = parts[-1]
            while len(buffer) > 240:
                cut = buffer.rfind(" ", 0, 240)
                cut = cut if cut > 0 else 240
                await enqueue(buffer[:cut].strip())
                buffer = buffer[cut:].lstrip()
            return buffer

        async def produce():
            buffer = ""
            chunks = (
                early.confirmed_chunks()
                if early is not None
                else self._model_chunks(messages, stream=stream_reply, direct=direct)
            )
            async with aclosing(chunks) as stream:
                async for chunk in stream:
                    response.append(chunk)
                    buffer += chunk
                    if name_only or whole_reply:
                        continue
                    buffer = await send_sentences(buffer)
            if name_only and buffer.strip():
                acknowledgment = re.split(
                    r"(?<=[.!?…])\s+", buffer.strip(), maxsplit=1
                )[0]
                if len(acknowledgment) > 160:
                    cut = acknowledgment.rfind(" ", 0, 160)
                    acknowledgment = acknowledgment[: cut if cut > 0 else 160].rstrip()
                response[:] = [acknowledgment]
                buffer = acknowledgment
            elif whole_reply and guard_echo:
                from clawsona.barge_in import contains_pause_cue

                # Delay the echo reference for cancellation cues until their clip starts.
                if contains_pause_cue(buffer):
                    buffer = await send_sentences(buffer)
            if buffer.strip():
                await enqueue(buffer.strip())
            if not "".join(response).strip():
                raise RuntimeError("Модель вернула пустой ответ")
            await sentences.put(None)

        async def consume():
            nonlocal active_clip

            def start_clip():
                nonlocal active_clip
                active_clip = sentence

            async with AsyncExitStack() as speech:
                started = False
                while (sentence := await sentences.get()) is not None:
                    if not started:
                        await speech.enter_async_context(self._pause_music())
                        started = True
                    self._transition(State.SPEAKING)
                    speaking.set()
                    try:
                        await self._speak(
                            sentence,
                            interruptible=False,
                            on_start=start_clip if guard_echo else None,
                        )
                    finally:
                        if active_clip:
                            recent_clips.append((time.perf_counter(), active_clip))
                            active_clip = ""
                    completed_speech.append(sentence)
            self._transition(State.THINKING)

        def spoken_text():
            # Keep the text for the microphone window that the recognizer uses.
            window_s = 2 * self._config.barge_in_check_interval_ms / 1000
            cutoff = time.perf_counter() - window_s
            while recent_clips and recent_clips[0][0] < cutoff:
                recent_clips.popleft()
            return " ".join([*(clip for _, clip in recent_clips), active_clip]).strip()

        async def deliver():
            async with AsyncExitStack() as stack:
                prepare = getattr(self._tts, "prepare_reply", None)
                if prepare is not None:
                    await stack.enter_async_context(prepare())
                async with asyncio.TaskGroup() as group:
                    group.create_task(produce())
                    group.create_task(consume())

        with (
            timing_context(response_mode="sse" if stream_reply else "final"),
            stage_timer("reply_total"),
        ):
            interrupted = await self._with_barge_in(deliver, spoken_text, speaking)
        if not interrupted:
            self._interruption_context = False
        assistant_message = {
            "role": "assistant",
            "content": (
                " ".join(
                    [*completed_speech, "[Spoken answer interrupted by the user.]"]
                )
                if interrupted
                else "".join(response)
            ),
        }
        self._conversation_history = [*history, user_message, assistant_message]
        if direct:
            self._chat.record_direct_turn()
        if self._files is not None:
            self._files.record_message(assistant_message)
