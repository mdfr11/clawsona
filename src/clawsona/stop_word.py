"""Local acoustic check for a short Russian stop command during playback."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from clawsona.vad import SAMPLE_RATE

# These are the analysis parameters used to train the bundled classifier.
_FRAME = 400
_HOP = 160
_FFT = 512
_BANDS = 24
_STEPS = 32
_WINDOW = np.hanning(_FRAME).astype(np.float32)
_PRE_ROLL = 10
_QUIET_FRAMES = 5
_MAX_FRAMES = 42
_THRESHOLD = 1.5


def _mel_bands():
    def mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    points = np.linspace(mel(80), mel(7600), _BANDS + 2)
    bins = mel(np.fft.rfftfreq(_FFT, 1 / SAMPLE_RATE))
    distance = np.abs(points[1:-1] - bins[:, None])
    return np.maximum(0, 1 - distance / (points[1] - points[0])).astype(np.float32)


_FILTERS = _mel_bands()


@lru_cache(maxsize=1)
def _weights():
    with np.load(Path(__file__).with_name("stop_ru.npz"), allow_pickle=False) as model:
        return tuple(model[key] for key in ("weight", "bias", "out", "offset"))


def _score(pcm):
    # Keep the weak initial and final consonants. Only score one short word.
    frames = np.lib.stride_tricks.sliding_window_view(pcm.astype(np.float32), _FRAME)[
        ::_HOP
    ]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = np.flatnonzero(rms > max(rms.max() * 0.025, 25))
    if not active.size or not 8 <= active[-1] - active[0] <= 85:
        return -np.inf
    segment = frames[max(0, active[0] - 3) : active[-1] + 4]
    spectrum = np.fft.rfft(segment * _WINDOW, n=_FFT, axis=1)
    power = (spectrum.real**2 + spectrum.imag**2) @ _FILTERS
    peak = power.max()
    bands = np.log(np.maximum(power, peak * 1e-7)) - np.log(peak)
    # Map variable speaking rates to the same temporal grid.
    times = np.linspace(0, len(segment) - 1, _STEPS)
    left = times.astype(int)
    right = np.minimum(left + 1, len(segment) - 1)
    values = bands[left] + (bands[right] - bands[left]) * (times - left)[:, None]
    values -= values.mean(axis=0, keepdims=True) * 0.45
    values -= values.mean(axis=1, keepdims=True) * 0.25
    weight, bias, out, offset = _weights()
    features = (values.astype(np.float32).ravel() + 8) * 0.25
    hidden = np.maximum(features @ weight + bias, 0)
    return hidden @ out + offset.item()


def _matches_stop(pcm):
    # Check that the result survives a small change in speaking rate.
    # This reduces accidental matches on similar short words.
    samples = np.arange(len(pcm))
    scores = [_score(pcm)]
    for speed in (0.92, 1.08):
        shifted = np.interp(np.arange(0, len(pcm), speed), samples, pcm)
        scores.append(_score(shifted))
    return np.mean(scores) > _THRESHOLD


class StopWordDetector:
    """Wait for a short gap to distinguish a complete word from a prefix."""

    def __init__(self):
        self._start = None
        self._quiet = 0

    def detect(self, recent, probability):
        if probability >= 0.45:
            if self._start is None:
                self._start = min(len(recent), _PRE_ROLL + 1)
            else:
                self._start += 1
            self._quiet = 0
        elif self._start is not None:
            self._start += 1
            self._quiet += 1
            if self._quiet == _QUIET_FRAMES:
                size = self._start
                self._start = None
                if size <= _MAX_FRAMES:
                    return _matches_stop(np.concatenate(list(recent)[-size:]).ravel())
        return False
