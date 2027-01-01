import asyncio
import logging
import queue
import threading
from time import perf_counter

import numpy as np
import sounddevice as sd

from clawsona.echo_filter import finish_playback, note_playback
from clawsona.timing import log_timing

logger = logging.getLogger(__name__)
CHANNELS = 1


def decode_wav(source, sample_rate: int) -> np.ndarray:
    """Resample Piper WAVs without faster-whisper's legacy av.open arguments."""
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    samples = []
    with av.open(source, format="wav") as container:
        for frame in container.decode(audio=0):
            samples.extend(
                block.to_ndarray().reshape(-1) for block in resampler.resample(frame)
            )
        samples.extend(
            block.to_ndarray().reshape(-1) for block in resampler.resample(None)
        )
    return np.concatenate(samples) if samples else np.empty(0, dtype=np.int16)


class AudioCapture:
    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_size: int = 480,
        device=None,
        *,
        echo_filter=None,
    ):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.device = device
        self._echo_filter = echo_filter
        self._echo_frames = 0
        self._echo_seconds = 0.0
        self._q: queue.Queue = queue.Queue(
            maxsize=max(2, sample_rate * 2 // chunk_size)
        )
        self._stream = None
        self._loop = None
        self._ready = None

    def _sd_callback(self, indata, frames, time, status) -> None:
        if status:
            logger.debug("Audio input: %s", status)
        offset = -frames / self.sample_rate
        if time is not None:
            # Translate PortAudio's ADC clock to the clock used by playback.
            adc_offset = time.inputBufferAdcTime - time.currentTime
            if -1.0 <= adc_offset <= 0.05:
                offset = adc_offset
        captured_at = perf_counter() + offset
        block = indata.copy(), captured_at
        try:
            self._q.put_nowait(block)
        except queue.Full:
            # A slow consumer must not block PortAudio or grow memory indefinitely.
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(block)
            except queue.Full:
                pass
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._ready.set)
            except RuntimeError:
                pass  # The loop can close between the check and the callback.

    def _clear_queue(self) -> None:
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

    def start(self) -> None:
        if self._stream is not None:
            return
        self._clear_queue()
        kwargs = {
            "samplerate": self.sample_rate,
            "channels": CHANNELS,
            "dtype": "int16",
            "blocksize": self.chunk_size,
            "callback": self._sd_callback,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        stream = sd.InputStream(**kwargs)
        try:
            stream.start()
        except BaseException:
            stream.close()
            raise
        self._stream = stream

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
        self._clear_queue()
        if self._echo_frames:
            log_timing(
                "audio_echo_filter",
                self._echo_seconds,
                suppressed_frames=self._echo_frames,
            )
        self._echo_frames = 0
        self._echo_seconds = 0.0

    def _samples(self, block) -> np.ndarray:
        pcm, captured_at = block
        if self._echo_filter is None:
            return pcm
        started = perf_counter()
        clean = self._echo_filter.clean(pcm, captured_at)
        self._echo_seconds += perf_counter() - started
        self._echo_frames += clean is not pcm
        return clean

    def read_sync(self, timeout=None) -> np.ndarray:
        return self._samples(self._q.get(timeout=timeout))

    async def read_async(self) -> np.ndarray:
        samples, _ = await self.read_timed_async()
        return samples

    async def read_timed_async(self) -> tuple[np.ndarray, float]:
        # The callback wakes the event loop; cancellation leaves no queue reader
        # in a worker thread that could steal audio from the next recording.
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._ready = asyncio.Event()
            self._loop = loop
        while True:
            self._ready.clear()
            try:
                block = self._q.get_nowait()
                return self._samples(block), block[1]
            except queue.Empty:
                await self._ready.wait()

    async def stream(self):
        while True:
            yield await self.read_async()


def _play_sync(
    audio_data: bytes, sample_rate: int = 44100, device=None, cancelled=None
) -> None:
    if cancelled is not None and cancelled.is_set():
        return
    pcm = np.frombuffer(audio_data, dtype=np.int16)
    note_playback(pcm, sample_rate)
    try:
        sd.play(pcm, samplerate=sample_rate, device=device)
        if cancelled is not None and cancelled.is_set():
            sd.stop()
        sd.wait()
    finally:
        finish_playback()


async def play_audio_async(
    audio_data: bytes, sample_rate: int = 44100, device=None
) -> None:
    cancelled = threading.Event()
    worker = asyncio.create_task(
        asyncio.to_thread(_play_sync, audio_data, sample_rate, device, cancelled)
    )
    try:
        await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancelled.set()
        sd.stop()
        await asyncio.gather(worker, return_exceptions=True)
        raise
