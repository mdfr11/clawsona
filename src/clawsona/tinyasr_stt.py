"""Local streaming recognition using TinyASR's committed words."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import replace
from queue import SimpleQueue

import numpy as np

from clawsona.timing import stage_timer
from clawsona.vad import SAMPLE_RATE, SHORT_COMMAND_SPEECH_MS

MODEL_ID = "en-ru-uk"
BLOCK_BYTES = SAMPLE_RATE * 2 * 160 // 1000
SHORT_RETRY_MS = 600
SHORT_RETRY_SPEED = 0.7


def load_model(threads, *, offline=True):
    try:
        import tinyasr
    except ImportError as exc:
        raise RuntimeError(
            "Для TinyASR нужен Python 3.12 или 3.13 на macOS Apple Silicon "
            "или Linux x86-64. Установите зависимости через uv sync --frozen."
        ) from exc
    try:
        return tinyasr.Model(MODEL_ID, threads=threads, offline=offline)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Нет модели TinyASR. Выполните clawsona setup --only stt"
        ) from exc


async def _wait(job):
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        await asyncio.gather(job, return_exceptions=True)
        raise


class _Stream:
    def __init__(self, submit):
        self._queue = SimpleQueue()
        self._job = submit(iter(self._queue.get, None))

    def feed(self, pcm):
        self._queue.put(pcm)

    async def finish(self):
        self._queue.put(None)
        return await _wait(self._job)

    async def close(self):
        if not self._job.done():
            # Abort without flushing an incomplete utterance.
            self._queue.put(b"")
        await asyncio.gather(self._job, return_exceptions=True)


class TinyASR:
    def __init__(self, config):
        from faster_whisper.vad import VadOptions

        self._language = config.stt_language
        self._vad = VadOptions(
            threshold=config.vad_threshold,
            min_speech_duration_ms=config.vad_min_speech_ms,
            min_silence_duration_ms=250,
            speech_pad_ms=0,
        )
        self._confirmation_vad = replace(
            self._vad,
            threshold=min(config.vad_threshold, 0.5),
            min_speech_duration_ms=min(
                config.vad_min_speech_ms, SHORT_COMMAND_SPEECH_MS
            ),
        )
        self.last_transcript = ""
        self.last_rejection_reason = None
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tinyasr")
        try:
            self._model = self._worker.submit(
                load_model, config.whisper_cpu_threads
            ).result()
        except BaseException:
            self._worker.shutdown()
            raise

    def close(self):
        # Native models and streams must be used and released on their owner thread.
        self._worker.submit(setattr, self, "_model", None).result()
        self._worker.shutdown()

    def _submit(self, chunks, *, vad=None):
        return asyncio.get_running_loop().run_in_executor(
            self._worker, copy_context().run, self._recognize, chunks, vad
        )

    async def transcribe_buffer(
        self, audio_data: bytes, *, preferred_language=None, confirmation_only=False
    ) -> str:
        # Interruption checks and diagnostics receive a complete PCM buffer.
        vad = self._confirmation_vad if confirmation_only else self._vad
        return await _wait(self._submit((audio_data,), vad=vad))

    @asynccontextmanager
    async def stream(self):
        # Let the microphone keep capturing while the native worker decodes.
        stream = _Stream(self._submit)
        try:
            yield stream
        finally:
            await stream.close()

    def _recognize(self, chunks, vad):
        from faster_whisper.vad import get_speech_timestamps

        self.last_transcript = ""
        self.last_rejection_reason = None
        with stage_timer(
            "stt", backend="tinyasr", model=MODEL_ID, language=self._language
        ) as metrics:
            pcm = bytearray()
            regions = None
            if vad is not None:
                # The normal capture has already passed VAD. Raw buffers need
                # their own speech check before a name or command can be accepted.
                (data,) = chunks
                if not data:
                    self.last_rejection_reason = "empty_audio"
                    return ""
                regions = get_speech_timestamps(
                    np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768, vad
                )
                if not regions:
                    self.last_rejection_reason = "no_speech"
                    return ""
            text = self._decode(chunks, pcm)
            metrics["audio_ms"] = len(pcm) / 32
            if text is None:
                return ""
            if not text:
                samples = np.frombuffer(pcm, dtype=np.int16)
                if regions is None:
                    regions = get_speech_timestamps(
                        samples.astype(np.float32) / 32768, self._vad
                    )
                if (
                    regions
                    and regions[-1]["end"] - regions[0]["start"]
                    <= SHORT_RETRY_MS * SAMPLE_RATE // 1000
                ):
                    # A very short word can disappear in TinyASR's internal VAD.
                    # Retry only confirmed speech and keep its original context.
                    metrics["short_retry"] = True
                    slower = np.interp(
                        np.arange(0, len(samples), SHORT_RETRY_SPEED),
                        np.arange(len(samples)),
                        samples,
                    ).astype(np.int16)
                    text = self._decode((slower.tobytes(),), bytearray())
            self.last_transcript = text
            if not text:
                self.last_rejection_reason = "empty_transcript"
            return text

    def _decode(self, chunks, pcm):
        from tinyasr import Commit, Piece, Result

        words = []

        def append_commits(events):
            for event in events:
                if isinstance(event, Commit):
                    words.extend(event.words)

        offset = 0
        with self._model.stream(language=self._language) as stream:
            for chunk in chunks:
                if not chunk:
                    return None
                pcm.extend(chunk)
                while len(pcm) - offset >= BLOCK_BYTES:
                    end = offset + BLOCK_BYTES
                    append_commits(stream.push(bytes(pcm[offset:end])))
                    offset = end
            if offset < len(pcm):
                append_commits(stream.push(bytes(pcm[offset:])))
            append_commits(stream.finish())
        return Result((Piece(self._language, tuple(words)),)).text.strip()
