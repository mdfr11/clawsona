"""Language and confidence rules shared by local speech engines."""

import math

LANGUAGE_MARGIN = 0.20
MIN_PREFERRED_LANGUAGE_PROBABILITY = 0.15
MIN_CONFIDENT_LANGUAGE_PROBABILITY = 0.65
WEAK_LANGUAGE_PROBABILITY = 0.30


def choose_language(detected, probability, alternatives, preferred, metrics):
    supported = {lang: prob for lang, prob in alternatives if lang in {"ru", "en"}}
    language, probability = (
        max(supported.items(), key=lambda item: item[1])
        if supported
        else (detected, probability)
    )
    metrics["language_source"] = "detected"
    other = "en" if language == "ru" else "ru"
    confident = (
        language
        if language in supported
        and language == detected
        and probability >= MIN_CONFIDENT_LANGUAGE_PROBABILITY
        and probability - supported.get(other, 0) >= LANGUAGE_MARGIN
        else None
    )
    if preferred in supported:
        preferred_probability = supported[preferred]
        metrics["language_preference"] = preferred
        metrics["preferred_language_probability"] = round(preferred_probability, 3)
        close = (
            preferred_probability >= MIN_PREFERRED_LANGUAGE_PROBABILITY
            and probability - preferred_probability < LANGUAGE_MARGIN
        )
        uncertain = (
            probability < WEAK_LANGUAGE_PROBABILITY
            and preferred_probability >= max(0.01, probability * 0.15)
        )
        if preferred != language and (close or uncertain):
            metrics["language_detected"] = language
            language, probability = preferred, preferred_probability
            metrics["language_source"] = "context"
    return language, round(probability, 3), confident


def segment_rejection(
    logprob,
    no_speech_probability,
    compression_ratio,
    *,
    min_logprob,
    max_silence,
    max_compression,
):
    if not all(
        isinstance(value, (int, float)) and math.isfinite(value)
        for value in (logprob, no_speech_probability, compression_ratio)
    ):
        return "invalid_confidence"
    if logprob < min_logprob:
        return "low_confidence"
    if no_speech_probability > max_silence:
        return "likely_silence"
    if compression_ratio > max_compression:
        return "repetitive_decoding"
    return None
