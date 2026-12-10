"""Local whisper.cpp inference over a private loopback endpoint."""

import asyncio
import io
import secrets
import shutil
import socket
import wave
import zlib
from contextlib import asynccontextmanager, suppress

import aiohttp
import numpy as np

from clawsona.speech_recognition import choose_language, segment_rejection
from clawsona.timing import stage_timer

_LANGUAGE_CODES = {"russian": "ru", "english": "en"}
_ENCODER_FRAME_BYTES = 640  # 20 ms of 16 kHz mono PCM16.


def _wav(pcm):
    with io.BytesIO() as output:
        with wave.open(output, "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            file.writeframes(pcm)
        return output.getvalue()


class WhisperCppSTT:
    def __init__(self, config, session, url):
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self._config = config
        self._session = session
        self._url = url
        self._speech_timestamps = get_speech_timestamps
        self._vad_options = VadOptions(
            threshold=config.vad_threshold,
            min_speech_duration_ms=config.vad_min_speech_ms,
            min_silence_duration_ms=250,
            speech_pad_ms=120,
        )
        self._english_name = next(
            (
                name
                for name in [config.assistant_name, *config.assistant_aliases]
                if name.isascii()
            ),
            "",
        )
        self._clear_diagnostics()

    def _clear_diagnostics(self):
        self.last_rejection_reason = None
        self.last_transcript = ""
        self.last_language = None
        self.last_language_probability = None
        self.last_confident_language = None

    async def transcribe_buffer(
        self, audio_data, *, preferred_language=None, confirmation_only=False
    ):
        worker = asyncio.create_task(
            self._transcribe(audio_data, preferred_language, confirmation_only)
        )
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            # The server cannot cancel an inference already in progress.
            await asyncio.gather(worker, return_exceptions=True)
            raise

    async def _transcribe(self, audio_data, preferred_language, confirmation_only):
        self._clear_diagnostics()
        if not audio_data:
            return self._reject("empty_audio")
        beam = 1 if confirmation_only else self._config.whisper_beam_size
        with stage_timer(
            "stt",
            audio_ms=len(audio_data) / 32,
            model=self._config.whisper_cpp_model,
            backend="whisper_cpp",
            beam_size=beam,
        ) as metrics:
            audio = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768
            with stage_timer("stt_vad"):
                regions = await asyncio.to_thread(
                    self._speech_timestamps, audio, self._vad_options
                )
            if not regions:
                text = self._reject("no_speech")
            else:
                # The speech gate must leave quiet beginnings and endings intact.
                data = _wav(audio_data)
                frames = (
                    len(audio_data) + _ENCODER_FRAME_BYTES - 1
                ) // _ENCODER_FRAME_BYTES
                # Keep a margin beyond the utterance without encoding 30 seconds of padding.
                context = min(1500, max(512, ((frames + 32 + 63) // 64) * 64))
                with stage_timer("stt_decode"):
                    text = await self._decode(
                        data, beam, context, preferred_language, metrics
                    )
            metrics["result"] = self.last_rejection_reason or "accepted"
            if self.last_language:
                metrics["language"] = self.last_language
                metrics["language_probability"] = self.last_language_probability
            return text

    async def _decode(self, data, beam, context, preferred_language, metrics):
        language = self._config.stt_language
        payload = await self._request(data, language, beam, context)
        metrics["language_source"] = "configured"
        probability = 1.0
        if language == "auto":
            reported = payload.get("language", "")
            reported = _LANGUAGE_CODES.get(reported, reported)
            scores = payload.get("language_probabilities") or {}
            detected = max(scores, key=scores.get, default=reported)
            language, probability, self.last_confident_language = choose_language(
                detected,
                scores.get(detected, 0.0),
                scores.items(),
                preferred_language,
                metrics,
            )
            if language not in {"ru", "en"}:
                return self._reject("unknown_language")
            if language != reported:
                payload = await self._request(data, language, beam, context)
        self.last_language = language
        self.last_language_probability = probability
        return self._accept_segments(payload.get("segments", []))

    async def _request(self, data, language, beam, context):
        form = aiohttp.FormData()
        form.add_field("file", data, filename="speech.wav", content_type="audio/wav")
        name = self._config.assistant_name
        if language == "en":
            name = self._english_name
        elif language == "auto" and self._english_name and self._english_name != name:
            name = f"{name}, {self._english_name}"
        prompt = ". ".join(filter(None, (name, self._config.stt_hotwords)))
        for key, value in {
            "language": language,
            "response_format": "verbose_json",
            "beam_size": str(beam),
            "audio_ctx": str(context),
            "no_timestamps": "true",
            "best_of": "1",
            "temperature": "0",
            "temperature_inc": "0",
            "prompt": prompt,
            "no_language_probabilities": "true" if language != "auto" else "false",
        }.items():
            form.add_field(key, value)
        try:
            async with self._session.post(
                f"{self._url}/inference", data=form
            ) as response:
                response.raise_for_status()
                return await response.json()
        except (aiohttp.ClientError, TimeoutError, ValueError):
            raise RuntimeError(
                "Локальный whisper.cpp не смог обработать запись"
            ) from None

    def _accept_segments(self, segments):
        accepted = []
        for segment in segments:
            text = segment["text"].strip()
            self.last_transcript = " ".join([*accepted, text]).strip()
            if not text:
                continue
            encoded = text.encode("utf-8")
            reason = segment_rejection(
                segment.get("avg_logprob", float("nan")),
                segment.get("no_speech_prob", float("nan")),
                len(encoded) / len(zlib.compress(encoded)),
                min_logprob=self._config.stt_min_logprob,
                max_silence=self._config.stt_max_no_speech_prob,
                max_compression=self._config.stt_max_compression_ratio,
            )
            if reason:
                return self._reject(reason)
            accepted.append(text)
        return " ".join(accepted) or self._reject("empty_transcript")

    def _reject(self, reason):
        self.last_rejection_reason = reason
        return ""


@asynccontextmanager
async def serve_whisper_cpp(config):
    binary = shutil.which("whisper-server")
    if not binary:
        raise FileNotFoundError(
            "Установите whisper-server. На macOS: brew install whisper-cpp"
        )
    model = config.whisper_cpp_model_path
    if not model.is_file():
        raise FileNotFoundError(
            f"Нет модели {model.name}. Выполните clawsona setup --only stt"
        )
    host = "127.0.0.1"
    with socket.socket() as reserve:
        reserve.bind((host, 0))
        port = reserve.getsockname()[1]
    prefix = "/" + secrets.token_urlsafe(24)
    url = f"http://{host}:{port}{prefix}"
    process = await asyncio.create_subprocess_exec(
        binary,
        "--model",
        str(model),
        "--host",
        host,
        "--port",
        str(port),
        "--request-path",
        prefix,
        "--threads",
        str(config.whisper_cpu_threads),
        "--no-fallback",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30, connect=1)
        ) as session:
            try:
                async with asyncio.timeout(30):
                    while True:
                        if process.returncode is not None:
                            raise RuntimeError("whisper-server завершился при запуске")
                        try:
                            async with session.get(f"{url}/health") as response:
                                if response.ok:
                                    break
                        except (aiohttp.ClientError, TimeoutError):
                            pass
                        await asyncio.sleep(0.1)
            except TimeoutError:
                raise RuntimeError(
                    "whisper-server не запустился за 30 секунд"
                ) from None
            yield WhisperCppSTT(config, session, url)
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 3)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
