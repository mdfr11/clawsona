import asyncio
import logging
import threading
import time
import wave
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import sounddevice as sd

from clawsona.echo_filter import finish_playback, note_playback
from clawsona.speech_recognition import choose_language, segment_rejection
from clawsona.timing import log_timing, mark_first_audio, stage_timer
from clawsona.vad import SHORT_COMMAND_SPEECH_MS

logger = logging.getLogger(__name__)


class LocalSTT:
    def __init__(
        self,
        model_path,
        cpu_threads=4,
        wake_word="",
        name_aliases=(),
        hotwords="",
        beam_size=5,
        min_logprob=-1.0,
        max_no_speech_prob=0.5,
        max_compression_ratio=2.4,
        vad_threshold=0.6,
        min_speech_ms=180,
        language="auto",
    ):
        if not (model_path / "model.bin").is_file():
            raise FileNotFoundError(
                f"Нет модели Whisper {model_path.name}. Выполните clawsona setup --only stt"
            )
        from clawsona.whisper_encoder import SharedEncoderWhisper

        self._model = SharedEncoderWhisper(
            str(model_path),
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            num_workers=1,
            local_files_only=True,
        )
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self._speech_timestamps = get_speech_timestamps
        self._vad_options = VadOptions(
            threshold=vad_threshold,
            min_speech_duration_ms=min_speech_ms,
            min_silence_duration_ms=250,
            speech_pad_ms=120,
        )
        self._confirmation_vad_options = replace(
            self._vad_options,
            threshold=min(vad_threshold, 0.5),
            min_speech_duration_ms=min(min_speech_ms, SHORT_COMMAND_SPEECH_MS),
        )
        # Used only after the independent acoustic speech check below.
        names = [name for name in [wake_word, *name_aliases] if name]
        self._wake_prompt = f"{wake_word}." if wake_word else None
        english_name = next((name for name in names if name.isascii()), None)
        self._english_wake_prompt = f"{english_name}." if english_name else None
        self._hotwords = hotwords.strip() or None
        self._min_logprob = min_logprob
        self._max_no_speech_prob = max_no_speech_prob
        self._max_compression_ratio = max_compression_ratio
        self.last_rejection_reason = None
        self.last_transcript = ""
        self._beam_size = beam_size
        self._model_name = model_path.name
        self._language = language
        self.last_language = None
        self.last_language_probability = None
        self.last_confident_language = None

    def _transcribe(
        self, audio_data: bytes, *, preferred_language=None, confirmation_only=False
    ) -> str:
        audio = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        self.last_rejection_reason = None
        self.last_transcript = ""
        self.last_language = None
        self.last_language_probability = None
        self.last_confident_language = None
        beam_size = 1 if confirmation_only else self._beam_size
        with stage_timer(
            "stt",
            audio_ms=round(len(audio) / 16, 1),
            model=self._model_name,
            beam_size=beam_size,
        ) as metrics:
            with stage_timer("stt_vad"):
                regions = self._speech_timestamps(
                    audio,
                    self._confirmation_vad_options
                    if confirmation_only
                    else self._vad_options,
                )
            if not regions:
                text = self._reject("no_speech")
            else:
                # The recorder keeps silence before and after the utterance.
                # Keep the original PCM for decoding, including the wake word.
                speech = audio[regions[0]["start"] : regions[-1]["end"]]
                shared_encoder = (
                    self._language == "auto"
                    and not confirmation_only
                    and self._model.model.is_multilingual
                )
                language = select_language = None
                if shared_encoder:
                    select_language = partial(
                        self._select_encoded_language,
                        speech,
                        preferred_language,
                        metrics,
                    )
                else:
                    language = self._select_language(
                        speech, preferred_language, metrics
                    )
                # Decoding is lazy: consume segments inside the measured scope.
                with stage_timer("stt_decode", shared_encoder=shared_encoder):
                    text = self._decode(
                        audio,
                        language,
                        select_language=select_language,
                        beam_size=beam_size,
                        max_new_tokens=64 if confirmation_only else None,
                        without_timestamps=confirmation_only,
                    )
            metrics["result"] = self.last_rejection_reason or "accepted"
            if self.last_language:
                metrics["language"] = self.last_language
                metrics["language_probability"] = self.last_language_probability
            return text

    def _select_language(self, audio: np.ndarray, preferred_language, metrics) -> str:
        language = self._language
        probability = 1.0
        metrics["language_source"] = "configured"
        if language == "auto":
            with stage_timer("stt_language"):
                detected, probability, alternatives = self._model.detect_language(
                    audio=audio
                )
            language, probability, self.last_confident_language = choose_language(
                detected, probability, alternatives, preferred_language, metrics
            )
        self.last_language = language
        self.last_language_probability = round(probability, 3)
        return language

    def _select_encoded_language(
        self, speech, preferred_language, metrics, alternatives
    ):
        detected, probability = alternatives[0]
        encoded_metrics = {}
        language, probability, confident = choose_language(
            detected, probability, alternatives, preferred_language, encoded_metrics
        )
        if confident is None:
            metrics["language_fallback"] = True
            language = self._select_language(speech, preferred_language, metrics)
        else:
            metrics.update(encoded_metrics)
            self.last_confident_language = confident
            self.last_language = language
            self.last_language_probability = probability
        return language, self._prompt_for_language(language)

    def _prompt_for_language(self, language):
        return self._wake_prompt if language == "ru" else self._english_wake_prompt

    def _decode(
        self,
        audio,
        language,
        *,
        select_language,
        beam_size,
        max_new_tokens,
        without_timestamps,
    ) -> str:
        # Retain the recorder's pre-roll and pauses: trimming to exact VAD
        # boundaries can lose a short name or destabilize Whisper's decoding.
        options = dict(
            task="transcribe",
            beam_size=beam_size,
            max_new_tokens=max_new_tokens,
            without_timestamps=without_timestamps,
            condition_on_previous_text=False,
            temperature=0.0,
            no_speech_threshold=self._max_no_speech_prob,
            log_prob_threshold=self._min_logprob,
            compression_ratio_threshold=self._max_compression_ratio,
            vad_filter=False,
            hotwords=self._hotwords,
        )
        if select_language is None:
            segments, _ = self._model.transcribe(
                audio,
                language=language,
                initial_prompt=self._prompt_for_language(language),
                **options,
            )
        else:
            segments = self._model.transcribe_with_shared_encoder(
                audio, select_language=select_language, **options
            )
        accepted = []
        for segment in segments:
            self.last_transcript = " ".join([*accepted, segment.text.strip()]).strip()
            reason = segment_rejection(
                segment.avg_logprob,
                segment.no_speech_prob,
                segment.compression_ratio,
                min_logprob=self._min_logprob,
                max_silence=self._max_no_speech_prob,
                max_compression=self._max_compression_ratio,
            )
            if reason:
                return self._reject(reason)
            accepted.append(segment.text.strip())
        text = " ".join(accepted).strip()
        return text if text else self._reject("empty_transcript")

    def _reject(self, reason):
        self.last_rejection_reason = reason
        logger.debug("Speech candidate ignored: %s", reason)
        return ""

    async def transcribe_buffer(
        self, audio_data: bytes, *, preferred_language=None, confirmation_only=False
    ) -> str:
        if not audio_data:
            self.last_transcript = ""
            self.last_rejection_reason = "empty_audio"
            self.last_language = None
            self.last_language_probability = None
            self.last_confident_language = None
            return ""
        worker = asyncio.create_task(
            asyncio.to_thread(
                self._transcribe,
                audio_data,
                preferred_language=preferred_language,
                confirmation_only=confirmation_only,
            )
        )
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            # Whisper's CPU work cannot be cancelled. Join it before a subsequent
            # recording can reuse the model or its recognition diagnostics.
            await asyncio.gather(worker, return_exceptions=True)
            raise


class LocalPCMVoice:
    """Local synthesis with interruptible PCM playback and echo tracking."""

    def __init__(self, provider, voice_name, sample_rate, device=None, *, speed=1.0):
        self._provider = provider
        self._voice_name = voice_name
        self.sample_rate = sample_rate
        self._device = device
        self._speed = speed
        self._cancelled = threading.Event()
        self._output_lock = threading.Lock()
        self._output = None

    def _speak(self, text: str) -> None:
        # Streaming PCM: no FFmpeg, MP3 conversion, temporary file or cloud call.
        started = time.perf_counter()
        synthesis_s = write_s = 0.0
        samples = 0
        first_pcm_s = None
        drain_started = None
        completed = False
        with stage_timer(
            self._provider, voice=self._voice_name, chars=len(text), speed=self._speed
        ) as metrics:
            try:
                with sd.OutputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="int16",
                    device=self._device,
                ) as stream:
                    metrics["device_open_ms"] = round(
                        (time.perf_counter() - started) * 1000, 3
                    )
                    with self._output_lock:
                        self._output = stream
                    chunks = self._pcm_chunks(text)
                    try:
                        while not self._cancelled.is_set():
                            before = time.perf_counter()
                            try:
                                pcm = next(chunks)
                            except StopIteration:
                                break
                            finally:
                                synthesis_s += time.perf_counter() - before
                            if self._cancelled.is_set():
                                break
                            if not pcm.size:
                                continue
                            if first_pcm_s is None:
                                first_pcm_s = time.perf_counter() - started
                                log_timing(
                                    "tts_first_pcm", first_pcm_s, voice=self._voice_name
                                )
                                mark_first_audio()
                            before = time.perf_counter()
                            try:
                                note_playback(pcm, self.sample_rate)
                                stream.write(pcm)
                            finally:
                                write_s += time.perf_counter() - before
                            samples += pcm.size
                    finally:
                        chunks.close()
                        # OutputStream.__exit__ drains remaining buffered PCM.
                        drain_started = time.perf_counter()
                completed = True
            finally:
                finish_playback()
                with self._output_lock:
                    self._output = None
                metrics.update(
                    synthesis_ms=round(synthesis_s * 1000, 3),
                    output_write_ms=round(write_s * 1000, 3),
                    output_drain_ms=round(
                        (time.perf_counter() - drain_started) * 1000, 3
                    )
                    if drain_started is not None
                    else 0.0,
                    audio_ms=round(samples / self.sample_rate * 1000, 3),
                    result="cancelled"
                    if self._cancelled.is_set()
                    else "completed"
                    if completed
                    else "failed",
                )

    async def save_wav(self, text: str, path: Path) -> None:
        """Export a voice sample without opening a speaker or starting an LLM."""

        def synthesize():
            with stage_timer("tts_export", voice=self._voice_name, chars=len(text)):
                path.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(path), "wb") as wav:
                    self.synthesize_wav(text, wav)

        await asyncio.to_thread(synthesize)

    async def speak(self, text: str) -> None:
        self._cancelled.clear()
        worker = asyncio.create_task(asyncio.to_thread(self._speak, text))
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            self.stop()
            await asyncio.gather(worker, return_exceptions=True)
            raise

    def stop(self) -> None:
        self._cancelled.set()
        with self._output_lock:
            if self._output is not None:
                self._output.abort()


class PiperTTS(LocalPCMVoice):
    def __init__(self, model_path, device=None, *, speed=1.0):
        from piper import PiperVoice, SynthesisConfig

        if (
            not model_path.is_file()
            or not model_path.with_suffix(".onnx.json").is_file()
        ):
            raise FileNotFoundError(
                f"Нет голоса Piper {model_path.stem}. "
                f"Выполните clawsona setup --only tts --voice {model_path.stem}"
            )
        self._voice = PiperVoice.load(str(model_path), use_cuda=False)
        super().__init__(
            "piper",
            model_path.stem,
            self._voice.config.sample_rate,
            device,
            speed=speed,
        )
        self._synthesis = (
            SynthesisConfig(length_scale=self._voice.config.length_scale / speed)
            if speed != 1.0
            else None
        )

    def _pcm_chunks(self, text):
        for chunk in self._voice.synthesize(text, syn_config=self._synthesis):
            yield np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16)

    def synthesize_wav(self, text: str, wav: wave.Wave_write) -> None:
        self._voice.synthesize_wav(text, wav, syn_config=self._synthesis)


@asynccontextmanager
async def open_stt(config):
    if config.stt_provider == "local" and config.whisper_backend == "whisper_cpp":
        from clawsona.whisper_cpp import serve_whisper_cpp

        async with serve_whisper_cpp(config) as stt:
            yield stt
    else:
        stt = create_stt(config)
        try:
            yield stt
        finally:
            if config.stt_provider == "tinyasr":
                stt.close()


def create_stt(config):
    if config.stt_provider == "tinyasr":
        from clawsona.tinyasr_stt import TinyASR

        return TinyASR(config)
    if config.stt_provider == "local":
        return LocalSTT(
            config.whisper_model_path,
            cpu_threads=config.whisper_cpu_threads,
            wake_word=config.assistant_name,
            name_aliases=config.assistant_aliases,
            hotwords=config.stt_hotwords,
            beam_size=config.whisper_beam_size,
            min_logprob=config.stt_min_logprob,
            max_no_speech_prob=config.stt_max_no_speech_prob,
            max_compression_ratio=config.stt_max_compression_ratio,
            vad_threshold=config.vad_threshold,
            min_speech_ms=config.vad_min_speech_ms,
            language=config.stt_language,
        )
    if not config.deepgram_api_key:
        raise ValueError("Для STT_PROVIDER=deepgram задайте DEEPGRAM_API_KEY")
    from clawsona.stt import DeepgramSTT

    return DeepgramSTT(api_key=config.deepgram_api_key)


def create_tts(config):
    def local_piper():
        from clawsona.multilingual_tts import MultilingualPiperTTS

        return MultilingualPiperTTS(
            config.piper_model_path,
            config.piper_english_model_path,
            device=config.output_device,
            english_speed=config.piper_english_speed,
        )

    if config.tts_provider == "elevenlabs":
        from clawsona.elevenlabs_tts import ElevenLabsTTS

        return ElevenLabsTTS(
            config.elevenlabs_api_key,
            config.elevenlabs_voice_id,
            model=config.elevenlabs_model,
            device=config.output_device,
            timeout_s=config.elevenlabs_timeout_s,
            start_timeout_s=config.elevenlabs_start_timeout_s,
            fallback_factory=local_piper if config.elevenlabs_fallback else None,
        )
    if config.tts_provider == "piper":
        return local_piper()
    if config.tts_provider == "loudkit":
        from clawsona.loudkit_tts import LoudKitTTS
        from clawsona.multilingual_tts import MultilingualTTS

        return MultilingualTTS(
            config.piper_model_path,
            partial(
                LoudKitTTS,
                config.loudkit_model_path,
                config.loudkit_voice,
                device=config.output_device,
                backend=config.loudkit_backend,
            ),
            device=config.output_device,
        )
    from clawsona.tts import TTSClient

    return TTSClient(voice=config.tts_voice, device=config.output_device)
