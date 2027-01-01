import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 32
CHUNK_SIZE = SAMPLE_RATE * FRAME_MS // 1000
SHORT_COMMAND_SPEECH_MS = 3 * FRAME_MS
SHORT_UTTERANCE_MS = 2000
LONG_UTTERANCE_MS = 5000


class VADDetector:
    """Stateful Silero ONNX speech detector using faster-whisper's bundled model."""

    def __init__(
        self,
        silence_duration_ms=1800,
        min_speech_ms=180,
        threshold=0.6,
        *,
        short_silence_ms=None,
    ):
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self._threshold = threshold
        self._silence_duration_ms = silence_duration_ms
        self._short_silence_ms = short_silence_ms
        self._min_speech_ms = min_speech_ms
        self.reset()

    def process_chunk(self, chunk: np.ndarray) -> str | None:
        if chunk.dtype != np.int16 or chunk.size != CHUNK_SIZE:
            raise ValueError(
                f"VAD expects {CHUNK_SIZE} mono int16 samples (32 ms at 16 kHz)"
            )
        audio = chunk.reshape(1, -1).astype(np.float32) / 32768.0
        # Keep recurrent state and 64-sample context between frames. Resetting
        # the network on each frame loses the evidence needed to distinguish noise.
        probability, self._h, self._c = self._session.run(
            None,
            {
                "input": np.concatenate((self._context, audio), axis=1),
                "h": self._h,
                "c": self._c,
            },
        )
        self._context = audio[:, -64:].copy()
        self.last_probability = float(np.asarray(probability).reshape(-1)[-1])
        threshold = (
            max(0.01, self._threshold - 0.15) if self._speaking else self._threshold
        )
        is_speech = self.last_probability >= threshold
        if is_speech:
            # Count an internal pause in the speech span once speech resumes.
            self._speech_span_ms += self._silence_ms + FRAME_MS
            self._silence_ms = 0
            if not self._speaking and self._speech_span_ms >= self._min_speech_ms:
                self._speaking = True
                return "speech_start"
            if self._pause_candidate:
                self._pause_candidate = False
                return "speech_resume"
        elif not self._speaking:
            self._speech_span_ms = 0
        else:
            self._silence_ms += FRAME_MS
            target_ms = self._end_silence_target()
            if self._silence_ms >= target_ms:
                self.last_end_silence_ms = self._silence_ms
                self.last_end_silence_target_ms = target_ms
                self._speaking = False
                self._pause_candidate = False
                self._speech_span_ms = 0
                self._silence_ms = 0
                return "speech_end"
            if self._adaptive_pause and not self._pause_candidate:
                # On long turns, use the base pause to start recognition while
                # the longer endpoint still protects a continuation.
                preview_ms = self._silence_duration_ms
                if self._speech_span_ms < SHORT_UTTERANCE_MS:
                    preview_ms = preview_ms * 2 // 3
                if self._silence_ms >= preview_ms:
                    self._pause_candidate = True
                    return "speech_pause"
        return None

    def _end_silence_target(self) -> int:
        if not self._adaptive_pause:
            return self._silence_duration_ms
        if (
            self._speech_span_ms < SHORT_UTTERANCE_MS
            and self._short_silence_ms is not None
        ):
            return min(self._silence_duration_ms, self._short_silence_ms)
        if self._speech_span_ms >= LONG_UTTERANCE_MS:
            return min(5000, self._silence_duration_ms + 600)
        return self._silence_duration_ms

    @property
    def short_pause(self) -> bool:
        return self._pause_candidate and self._speech_span_ms < SHORT_UTTERANCE_MS

    def reset(self, *, adaptive_pause: bool = False) -> None:
        self._adaptive_pause = adaptive_pause
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._speaking = False
        self._pause_candidate = False
        self._speech_span_ms = 0
        self._silence_ms = 0
        self.last_probability = 0.0
        self.last_end_silence_ms = 0
        self.last_end_silence_target_ms = 0
