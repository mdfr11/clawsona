from unittest.mock import AsyncMock, MagicMock

import numpy as np
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from clawsona.config import Settings
from clawsona.whisper_cpp import WhisperCppSTT


def _result(language, text, **overrides):
    return {
        "language": language,
        "segments": [{"text": text, "avg_logprob": -0.3, "no_speech_prob": 0.06}],
        **overrides,
    }


async def test_whisper_cpp_retries_weak_language_with_context():
    fields = []

    async def inference(request):
        body = await request.post()
        fields.append(
            (body["language"], body["beam_size"], body["audio_ctx"], body["prompt"])
        )
        assert body["file"].file.read(4) == b"RIFF"
        if body["language"] == "auto":
            return web.json_response(
                _result(
                    "russian",
                    "Хочу практиковать английский.",
                    language_probabilities={"es": 0.6, "ru": 0.13, "en": 0.07},
                )
            )
        return web.json_response(_result("english", "I want to practise English."))

    app = web.Application()
    app.router.add_post("/inference", inference)
    config = Settings(_env_file=None, assistant_name="Мира", assistant_aliases=["Mira"])
    async with TestServer(app) as server, ClientSession() as session:
        stt = WhisperCppSTT(config, session, str(server.make_url("/")).rstrip("/"))
        stt._speech_timestamps = lambda audio, _: [{"start": 0, "end": len(audio)}]
        text = await stt.transcribe_buffer(
            np.zeros(16000, dtype=np.int16).tobytes(),
            preferred_language="en",
        )
    assert text == "I want to practise English."
    assert fields == [("auto", "5", "512", "Мира, Mira"), ("en", "5", "512", "Mira")]
    assert stt.last_language == "en"
    assert stt.last_language_probability == 0.07
    assert stt.last_confident_language is None


async def test_whisper_cpp_uses_fast_beam_for_fixed_language_checks():
    config = Settings(_env_file=None, stt_language="ru")
    stt = WhisperCppSTT(config, MagicMock(), "http://127.0.0.1")
    stt._speech_timestamps = lambda audio, _: [{"start": 0, "end": len(audio)}]
    stt._request = AsyncMock(return_value=_result("russian", "Ассистент."))
    assert (
        await stt.transcribe_buffer(
            np.zeros(16000, dtype=np.int16).tobytes(), confirmation_only=True
        )
        == "Ассистент."
    )
    _, language, beam, context = stt._request.await_args.args
    assert (language, beam, context) == ("ru", 1, 512)


async def test_whisper_cpp_silence_and_low_confidence_do_not_become_dialogue():
    config = Settings(_env_file=None, stt_language="ru")
    stt = WhisperCppSTT(config, MagicMock(), "http://127.0.0.1")
    pcm = np.zeros(16000, dtype=np.int16).tobytes()
    stt._speech_timestamps = lambda *_: []
    stt._request = AsyncMock()
    assert await stt.transcribe_buffer(pcm) == ""
    assert stt.last_rejection_reason == "no_speech"
    stt._request.assert_not_awaited()

    stt._speech_timestamps = lambda audio, _: [{"start": 0, "end": len(audio)}]
    stt._request.return_value = {
        "segments": [
            {"text": "Ассистент.", "avg_logprob": -1.5, "no_speech_prob": 0.08},
        ]
    }
    assert await stt.transcribe_buffer(pcm) == ""
    assert stt.last_transcript == "Ассистент."
    assert stt.last_rejection_reason == "low_confidence"
