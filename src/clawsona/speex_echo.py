"""Optional local SpeexDSP echo cancellation through its C API."""

import ctypes
import ctypes.util

import numpy as np

_SET_SAMPLE_RATE = 24
_SET_NOISE_SUPPRESS = 18
_SET_ECHO_STATE = 24


def load_echo_canceller(sample_rate, frame_size):
    candidates = (
        ctypes.util.find_library("speexdsp"),
        "/opt/homebrew/opt/speexdsp/lib/libspeexdsp.dylib",
        "/usr/local/opt/speexdsp/lib/libspeexdsp.dylib",
        "libspeexdsp.so.1",
    )
    for candidate in filter(None, candidates):
        try:
            return _EchoCanceller(ctypes.CDLL(candidate), sample_rate, frame_size)
        except (OSError, AttributeError):
            continue
    return None


class _EchoCanceller:
    def __init__(self, library, sample_rate, frame_size):
        self._lib = library
        self._sample_rate = sample_rate
        self._frame_size = frame_size
        self._preprocess = None
        pointer = ctypes.c_void_p
        library.speex_echo_state_init.argtypes = (ctypes.c_int, ctypes.c_int)
        library.speex_echo_state_init.restype = pointer
        library.speex_echo_state_destroy.argtypes = (pointer,)
        library.speex_echo_state_destroy.restype = None
        library.speex_echo_state_reset.argtypes = (pointer,)
        library.speex_echo_state_reset.restype = None
        library.speex_echo_cancellation.argtypes = (pointer, pointer, pointer, pointer)
        library.speex_echo_cancellation.restype = None
        library.speex_echo_ctl.argtypes = (pointer, ctypes.c_int, pointer)
        library.speex_echo_ctl.restype = ctypes.c_int
        library.speex_preprocess_state_init.argtypes = (ctypes.c_int, ctypes.c_int)
        library.speex_preprocess_state_init.restype = pointer
        library.speex_preprocess_state_destroy.argtypes = (pointer,)
        library.speex_preprocess_state_destroy.restype = None
        library.speex_preprocess_ctl.argtypes = (pointer, ctypes.c_int, pointer)
        library.speex_preprocess_ctl.restype = ctypes.c_int
        library.speex_preprocess_run.argtypes = (pointer, pointer)
        library.speex_preprocess_run.restype = ctypes.c_int
        self._state = library.speex_echo_state_init(frame_size, frame_size * 8)
        if not self._state:
            raise OSError("SpeexDSP could not create an echo filter")
        rate = ctypes.c_int(sample_rate)
        if library.speex_echo_ctl(self._state, _SET_SAMPLE_RATE, ctypes.byref(rate)):
            self.close()
            raise OSError("SpeexDSP rejected the capture sample rate")
        self._init_preprocess()

    def _init_preprocess(self):
        state = self._lib.speex_preprocess_state_init(
            self._frame_size, self._sample_rate
        )
        if not state:
            return
        if self._lib.speex_preprocess_ctl(state, _SET_ECHO_STATE, self._state):
            self._lib.speex_preprocess_state_destroy(state)
            return
        # Keep noise suppression mild. The microphone may hear a quiet user
        # at the same time as the speakers.
        noise_suppress = ctypes.c_int(-5)
        self._lib.speex_preprocess_ctl(
            state, _SET_NOISE_SUPPRESS, ctypes.byref(noise_suppress)
        )
        self._preprocess = state

    def process(self, mic, playback):
        captured = np.ascontiguousarray(mic, dtype=np.int16)
        rendered = np.clip(np.rint(playback), -32768, 32767).astype(np.int16)
        if captured.size != self._frame_size or rendered.size != self._frame_size:
            raise ValueError("SpeexDSP requires one full capture frame")
        output = np.empty_like(captured)
        self._lib.speex_echo_cancellation(
            self._state, captured.ctypes.data, rendered.ctypes.data, output.ctypes.data
        )
        if self._preprocess is not None:
            self._lib.speex_preprocess_run(self._preprocess, output.ctypes.data)
        return output

    def reset(self):
        self._lib.speex_echo_state_reset(self._state)
        if self._preprocess is not None:
            self._lib.speex_preprocess_state_destroy(self._preprocess)
            self._preprocess = None
            self._init_preprocess()

    def close(self):
        if self._preprocess is not None:
            self._lib.speex_preprocess_state_destroy(self._preprocess)
            self._preprocess = None
        state, self._state = self._state, None
        if state is not None:
            self._lib.speex_echo_state_destroy(state)
