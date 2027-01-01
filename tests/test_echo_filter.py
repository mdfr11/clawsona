import time

import numpy as np
import pytest

from clawsona import echo_filter
from clawsona.echo_filter import (
    PlaybackEchoFilter,
    finish_playback,
    note_playback,
    observe_playback,
)


def test_suppresses_delayed_playback_and_leaves_overlapping_user_audio():
    rate = 16000
    random = np.random.default_rng(42)
    playback = random.integers(-4500, 4500, size=8192, dtype=np.int16)
    user = random.integers(-1300, 1300, size=512, dtype=np.int16)
    start = time.perf_counter()
    filter_ = PlaybackEchoFilter(rate)
    filter_.add(playback, rate, start + 0.01)

    position = 4096
    direct = playback[position - 976 : position - 976 + 512] * 0.7
    reflection = playback[position - 1170 : position - 1170 + 512] * 0.24
    microphone = np.rint(user + direct + reflection).astype(np.int16).reshape(-1, 1)
    filtered = filter_.clean(microphone, start + 0.01 + position / rate)
    error = np.linalg.norm(filtered.ravel().astype(float) - user)
    assert error < np.linalg.norm(direct + reflection) * 0.2
    assert filtered.shape == microphone.shape


def test_leaves_unrelated_microphone_audio_intact():
    rate = 16000
    random = np.random.default_rng(13)
    filter_ = PlaybackEchoFilter(rate)
    start = time.perf_counter()
    filter_.add(random.integers(-3000, 3000, size=8192), rate, start)
    voice = random.integers(-3000, 3000, size=(512, 1), dtype=np.int16)
    assert filter_.clean(voice, start + 0.25) is voice


def test_stopped_output_does_not_expose_unplayed_samples_as_echo(mocker):
    rate = 16000
    filter_ = PlaybackEchoFilter(rate)
    playback = np.random.default_rng(24).integers(
        -4500, 4500, size=2 * rate, dtype=np.int16
    )
    start = time.perf_counter()
    mocker.patch(
        "clawsona.echo_filter.time.perf_counter", side_effect=[start, start + 0.2]
    )
    with observe_playback(filter_):
        note_playback(playback.tobytes(), rate)
        finish_playback()
    unplayed = playback[rate : rate + 512].copy()
    assert filter_.clean(unplayed, start + 1.08) is unplayed


def test_short_playback_keeps_overlapping_voice_before_adaptive_filter_converges(
    mocker,
):
    # Simulate the cold start of a native filter that still passes through echo.
    native = mocker.patch("clawsona.speex_echo.load_echo_canceller").return_value
    native.process.side_effect = lambda mic, reference: mic
    rng = np.random.default_rng(42)
    playback = rng.integers(-6000, 6000, size=8192, dtype=np.int16)
    echo = np.pad(playback.astype(float), (700, 512))
    echo[172:] += 0.25 * echo[:-172]
    near = rng.integers(-1200, 1200, size=2048, dtype=np.int16)
    mic = 0.5 * echo
    mic[4096:6144] += near
    filter_ = PlaybackEchoFilter(16000, frame_size=512)
    start = time.perf_counter()
    filter_.add(playback, 16000, start)
    try:
        clean = np.concatenate(
            [
                filter_.clean(
                    np.rint(mic[i : i + 512]).astype(np.int16), start + i / 16000
                )
                for i in range(0, 8192, 512)
            ]
        )
    finally:
        filter_.close()
    assert np.std(clean[3072:4096]) < 30
    assert np.std(clean[4096:6144] - near) < 30


def test_speex_tracks_reflections_with_quieter_speech_over_playback(mocker):
    rate, block = 16000, 512
    rng = np.random.default_rng(42)
    playback = rng.integers(-4500, 4500, size=6 * rate, dtype=np.int16)
    impulse = np.zeros(5400)
    impulse[[940, 997, 1126, 1973, 2810, 3854]] = [0.82, 0.33, -0.29, 0.24, -0.18, 0.16]
    echo = np.convolve(playback.astype(float), impulse)
    near = np.zeros_like(echo)
    overlap = slice(4 * rate, 5 * rate)
    near[overlap] = rng.integers(-850, 850, size=rate)
    filter_ = PlaybackEchoFilter(rate, frame_size=block)
    if filter_.backend != "SpeexDSP":
        pytest.skip("SpeexDSP is optional")
    search = mocker.spy(echo_filter, "_echo_match")
    start = time.perf_counter()
    filter_.add(playback, rate, start)
    try:
        clean = np.concatenate(
            [
                filter_.clean(
                    np.rint(
                        echo[index : index + block] + near[index : index + block]
                    ).astype(np.int16),
                    start + index / rate,
                )
                for index in range(0, len(echo) - block, block)
            ]
        )
    finally:
        filter_.close()
    assert search.call_count < 10
    assert (
        np.linalg.norm(clean[overlap] - near[overlap])
        < np.linalg.norm(echo[overlap]) / 3
    )
