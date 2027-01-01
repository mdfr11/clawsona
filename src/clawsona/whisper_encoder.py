"""Share faster-whisper's first decoder window with language detection."""

from contextvars import ContextVar
from dataclasses import replace

from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer

from clawsona.timing import stage_timer

_language_selector = ContextVar("whisper_language_selector", default=None)


class SharedEncoderWhisper(WhisperModel):
    def transcribe_with_shared_encoder(self, audio, *, select_language, **options):
        token = _language_selector.set(select_language)
        try:
            # An explicit seed language defers detection to generate_segments.
            # The decoder replaces it before starting inference.
            segments, _ = self.transcribe(audio, language="en", **options)
            return segments
        finally:
            _language_selector.reset(token)

    def generate_segments(
        self, features, tokenizer, options, log_progress, encoder_output=None
    ):
        select_language = _language_selector.get()
        if select_language is not None:
            if encoder_output is None:
                # The caller uses the default clip bounds, starting at frame zero.
                size = min(self.feature_extractor.nb_max_frames, features.shape[-1] - 1)
                encoder_output = self.encode(pad_or_trim(features[:, :size]))
            with stage_timer("stt_language", shared_encoder=True):
                predictions = self.model.detect_language(encoder_output)[0]
                alternatives = [(token[2:-2], score) for token, score in predictions]
            language, initial_prompt = select_language(alternatives)
            tokenizer = Tokenizer(
                self.hf_tokenizer,
                self.model.is_multilingual,
                task="transcribe",
                language=language,
            )
            options = replace(options, initial_prompt=initial_prompt)
        return super().generate_segments(
            features, tokenizer, options, log_progress, encoder_output
        )
