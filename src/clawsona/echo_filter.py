"""Suppress microphone audio that matches the local TTS playback."""

import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_reference: ContextVar["PlaybackEchoFilter | None"] = ContextVar(
    "clawsona_playback_reference", default=None
)


@contextmanager
def observe_playback(reference):
    token = _reference.set(reference)
    try:
        yield
    finally:
        _reference.reset(token)


def note_playback(pcm, sample_rate):
    if reference := _reference.get():
        reference.add(pcm, sample_rate, time.perf_counter())


def finish_playback():
    if reference := _reference.get():
        reference.finish(time.perf_counter())


def _echo_match(signal: np.ndarray, reference: np.ndarray, threshold: float):
    """Find a delayed, scaled copy of a reference waveform in one mic frame."""
    centered = signal - signal.mean()
    signal_energy = float(np.dot(centered, centered))
    count = len(signal)
    if signal_energy < count * 30**2 or len(reference) < count:
        return None

    totals = np.concatenate(([0.0], np.cumsum(reference, dtype=np.float64)))
    squares = np.concatenate(([0.0], np.cumsum(reference**2, dtype=np.float64)))
    window_sum = totals[count:] - totals[:-count]
    energy = squares[count:] - squares[:-count] - window_sum**2 / count
    # A quiet reference is weak evidence, even if a coincidental match is strong.
    valid = energy >= count * 30**2
    if not valid.any():
        return None
    correlation = np.correlate(reference, centered, mode="valid")
    score = np.zeros(len(correlation))
    score[valid] = np.abs(correlation[valid]) / np.sqrt(signal_energy * energy[valid])
    index = int(np.argmax(score))
    if score[index] < threshold:
        return None
    waveform = reference[index : index + count]
    gain = correlation[index] / energy[index]
    return index, (waveform - waveform.mean()) * gain


class PlaybackEchoFilter:
    """Align the sent PCM to the mic, then subtract correlated playback."""

    def __init__(self, sample_rate, *, frame_size=None):
        self._rate = sample_rate
        self._epoch = time.perf_counter()
        self._lock = threading.Lock()
        self._chunks = deque()
        self._playback_end = 0
        self._search_back = int(sample_rate * 0.5)
        self._search_ahead = int(sample_rate * 0.04)
        self._reflection_span = int(sample_rate * 0.025)
        self._native = None
        self._frame_size = frame_size
        if frame_size is not None:
            from clawsona.speex_echo import load_echo_canceller

            self._native = load_echo_canceller(sample_rate, frame_size)
        self._delay = None
        self._last_frame = None
        self._paths = []
        self._alignment_checks = 0
        self._consistent_matches = 0

    @property
    def backend(self):
        return "SpeexDSP" if self._native is not None else "PCM"

    def close(self):
        if self._native is not None:
            self._native.close()
            self._native = None
        self._delay = None

    def _reset_adaptive(self):
        self._native.reset()
        self._delay = None
        self._last_frame = None
        self._paths.clear()
        self._alignment_checks = 0
        self._consistent_matches = 0

    def _index(self, timestamp):
        return round((timestamp - self._epoch) * self._rate)

    def add(self, pcm, sample_rate, timestamp):
        source = (
            np.frombuffer(pcm, dtype=np.int16)
            if isinstance(pcm, bytes)
            else np.asarray(pcm).reshape(-1)
        )
        if not len(source):
            return
        if sample_rate != self._rate:
            samples = round(len(source) * self._rate / sample_rate)
            source = np.interp(
                np.arange(samples) * sample_rate / self._rate,
                np.arange(len(source)),
                source,
            )
        reference = source.astype(np.float32)
        index = self._index(timestamp)
        with self._lock:
            start = max(index, self._playback_end)
            self._chunks.append((start, reference))
            self._playback_end = start + len(reference)
            while self._chunks and (
                self._chunks[0][0] + len(self._chunks[0][1]) < index - 3 * self._rate
            ):
                self._chunks.popleft()

    def finish(self, timestamp):
        """Drop queued samples after the backend has stopped or drained."""
        end = self._index(timestamp)
        with self._lock:
            while self._chunks and self._chunks[-1][0] >= end:
                self._chunks.pop()
            if self._chunks:
                start, reference = self._chunks[-1]
                if start + len(reference) > end:
                    self._chunks[-1] = (start, reference[: end - start].copy())
            self._playback_end = end

    def _window(self, start, end):
        with self._lock:
            chunks = tuple(self._chunks)
        reference = None
        for offset, chunk in chunks:
            left = max(start, offset)
            right = min(end, offset + len(chunk))
            if left < right:
                if reference is None:
                    reference = np.zeros(end - start, dtype=np.float32)
                reference[left - start : right - start] = chunk[
                    left - offset : right - offset
                ]
        return reference

    def clean(self, pcm: np.ndarray, timestamp: float) -> np.ndarray:
        if not pcm.size:
            return pcm
        index = self._index(timestamp)
        reference = self._window(
            index - self._search_back, index + pcm.size + self._search_ahead
        )
        if reference is None:
            if self._delay is not None:
                self._reset_adaptive()
            return pcm
        signal = pcm.reshape(-1).astype(np.float32)
        native = self._native is not None and pcm.size == self._frame_size
        if native and self._last_frame is not None:
            if abs(index - self._last_frame - pcm.size) > pcm.size // 2:
                self._reset_adaptive()
        match = None
        if not native or self._delay is None or self._alignment_checks < 4:
            match = _echo_match(signal, reference, threshold=0.43)
        if native:
            if match is not None:
                # Another reflection can briefly correlate better than the
                # direct path. Keep the alignment while both streams run.
                self._delay = self._search_back - match[0]
            if self._delay is not None:
                # The adaptive filter needs a reference that leads the mic
                # slightly. Leave room for audio clock jitter and reflections.
                offset = self._search_back - self._delay + self._rate // 50
                offset = min(max(offset, 0), len(reference) - pcm.size)
                clean = self._native.process(pcm, reference[offset : offset + pcm.size])
                self._last_frame = index
                if match is None:
                    if self._consistent_matches >= 2:
                        residual = signal.copy()
                        for offset, gain in self._paths:
                            residual -= gain * reference[offset : offset + pcm.size]
                        return (
                            np.clip(np.rint(residual), -32768, 32767)
                            .astype(np.int16)
                            .reshape(pcm.shape)
                        )
                    return clean
        if match is None:
            return pcm
        peak, echo = match
        residual = signal - echo
        # A nearby delayed copy may be a reflection from the same speaker.
        left = max(0, peak - self._reflection_span)
        around_peak = reference[left : peak + len(signal) + self._reflection_span]
        paths = [(peak, echo)]
        if reflection := _echo_match(residual, around_peak, threshold=0.48):
            residual -= reflection[1]
            paths.append((left + reflection[0], reflection[1]))
        if native:
            # A short prompt may finish before Speex converges. Retain the
            # direct path and a strong reflection only after a close match,
            # so a simultaneous user's voice cannot set the echo gain.
            self._alignment_checks += 1
            if np.linalg.norm(residual) < 0.12 * np.linalg.norm(signal):
                offsets = [offset for offset, _ in paths]
                waves = np.column_stack(
                    [reference[offset : offset + pcm.size] for offset in offsets]
                )
                gains = np.linalg.lstsq(waves, signal, rcond=None)[0]
                if offsets == [offset for offset, _ in self._paths]:
                    self._consistent_matches += 1
                else:
                    self._consistent_matches = 1
                self._paths = list(zip(offsets, gains, strict=True))
            else:
                self._consistent_matches = 0
        return (
            np.clip(np.rint(residual), -32768, 32767)
            .astype(np.int16)
            .reshape(pcm.shape)
        )
