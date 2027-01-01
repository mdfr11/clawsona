import asyncio
import importlib
import io
import shutil
import time
import wave

from clawsona.openclaw_client import create_chat_client


async def doctor(config, check_llm=False, check_audio=True, check_speech=False) -> int:
    failed = False

    def report(label, action):
        nonlocal failed
        try:
            result = action()
            print(f"OK    {label}" + (f": {result}" if result else ""))
        except Exception as exc:
            failed = True
            print(f"ERROR {label}: {exc}")

    def check_file(path):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"{path}; выполните clawsona setup")

    report("Настройки модели", lambda: create_chat_client(config).model)
    report("Модули", lambda: ", ".join(sorted(config.enabled_modules)) or "выключены")
    if config.stt_provider in ("local", "tinyasr"):
        report(
            "Silero VAD", lambda: importlib.import_module("faster_whisper.vad") and None
        )
        if config.stt_provider == "tinyasr":
            from clawsona.tinyasr_stt import load_model

            report(
                "TinyASR en-ru-uk",
                lambda: load_model(config.whisper_cpu_threads) and config.stt_language,
            )
        elif config.whisper_backend == "whisper_cpp":
            report(
                "whisper-server",
                lambda: require(
                    shutil.which("whisper-server"), "Установите whisper-cpp"
                ),
            )
            report(
                "Модель whisper.cpp", lambda: check_file(config.whisper_cpp_model_path)
            )
        else:
            for filename in ("model.bin", "config.json", "tokenizer.json"):
                report(
                    f"Whisper {filename}",
                    lambda name=filename: check_file(config.whisper_model_path / name),
                )
    else:
        report("Deepgram SDK", lambda: importlib.import_module("deepgram") and None)
        report(
            "Deepgram key",
            lambda: require(config.deepgram_api_key, "Задайте DEEPGRAM_API_KEY"),
        )
    if config.tts_provider in {"piper", "loudkit"}:
        report("Piper", lambda: importlib.import_module("piper") and None)
        report("Голос Piper", lambda: check_file(config.piper_model_path))
        report(
            "Конфигурация Piper",
            lambda: check_file(config.piper_model_path.with_suffix(".onnx.json")),
        )
        if config.tts_provider == "loudkit":
            from clawsona.loudkit_tts import check_loudkit

            report(
                f"Английский голос LoudKit ({config.loudkit_backend})",
                lambda: (
                    check_loudkit(
                        config.loudkit_model_path,
                        config.loudkit_voice,
                        config.loudkit_backend,
                    )
                    and config.loudkit_voice
                ),
            )
        else:
            report(
                "Английский голос Piper",
                lambda: check_file(config.piper_english_model_path),
            )
            report(
                "Конфигурация английского Piper",
                lambda: check_file(
                    config.piper_english_model_path.with_suffix(".onnx.json")
                ),
            )
    elif config.tts_provider == "elevenlabs":
        from clawsona.local_speech import create_tts

        report(
            "ElevenLabs: ключ, голос и модель",
            lambda: create_tts(config) and config.elevenlabs_model,
        )
        if config.elevenlabs_fallback:
            for path in (config.piper_model_path, config.piper_english_model_path):
                report(f"Резерв Piper {path.stem}", lambda p=path: check_file(p))
                report(
                    f"Конфигурация {path.stem}",
                    lambda p=path: check_file(p.with_suffix(".onnx.json")),
                )
    else:
        report("edge-tts", lambda: importlib.import_module("edge_tts") and None)
        report("FFmpeg", lambda: require(shutil.which("ffmpeg"), "Установите ffmpeg"))
    if "music" in config.enabled_modules:
        from clawsona.yandex_auth import saved_token

        report(
            "Яндекс Музыка SDK",
            lambda: importlib.import_module("yandex_music") and None,
        )
        report(
            "Музыкальный плеер mpv",
            lambda: require(
                shutil.which("mpv"),
                "Установите mpv: brew install mpv или sudo apt install mpv",
            ),
        )
        report(
            "Авторизация Яндекс Музыки",
            lambda: require(
                config.yandex_music_token or saved_token(),
                "Выполните uv run --extra music clawsona yandex-login",
            ),
        )
    if "gmail" in config.enabled_modules:
        from clawsona.gmail_auth import COMPOSE, load_credentials

        def gmail_access():
            scopes = load_credentials(config.gmail_credentials_file)["scopes"]
            return "чтение и черновики" if COMPOSE in scopes else "чтение"

        report("Локальная авторизация Gmail", gmail_access)
    report("Имя ассистента", lambda: config.assistant_name)
    report("Варианты обращения", lambda: ", ".join(config.assistant_aliases) or "нет")
    if check_audio:
        import sounddevice as sd

        report(
            "Микрофон 16 кГц mono",
            lambda: sd.check_input_settings(
                device=config.input_device, channels=1, dtype="int16", samplerate=16000
            ),
        )
        report(
            "Динамик",
            lambda: sd.check_output_settings(device=config.output_device, channels=1),
        )
    if check_speech:
        try:
            result = await check_local_speech(config)
            print(f"OK    Локальная речь: {result}")
        except Exception as exc:
            failed = True
            print(f"ERROR Локальная речь: {exc}")
    if check_llm:
        try:
            client = create_chat_client(config)
            response = "".join(
                [
                    part
                    async for part in client.chat_stream(
                        [{"role": "user", "content": "Ответь одним словом: готово"}]
                    )
                ]
            )
            require(response.strip(), "Модель вернула пустой ответ")
            print("OK    Реальный ответ модели")
        except Exception as exc:
            failed = True
            print(f"ERROR Реальный ответ модели: {exc}")
    print("Настройка требует исправлений." if failed else "Проверки пройдены.")
    return int(failed)


def require(value, message):
    if not value:
        raise ValueError(message)


async def check_local_speech(config) -> str:
    """Exercise real TTS → PCM resampling → STT without speakers or a microphone."""
    from clawsona.audio_io import decode_wav
    from clawsona.local_speech import PiperTTS, open_stt

    def synthesize():
        started = time.perf_counter()
        english = config.stt_language == "en"
        if english and config.tts_provider == "loudkit":
            from clawsona.loudkit_tts import LoudKitTTS

            tts = LoudKitTTS(
                config.loudkit_model_path,
                config.loudkit_voice,
                backend=config.loudkit_backend,
            )
        else:
            tts = PiperTTS(
                config.piper_english_model_path if english else config.piper_model_path
            )
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            tts.synthesize_wav(
                "Hello. Today we are learning English."
                if english
                else "Привет. Сегодня мы изучаем русский язык.",
                wav,
            )
        output.seek(0)
        import numpy as np

        pcm = decode_wav(output, sample_rate=16000)
        from clawsona.vad import CHUNK_SIZE, VADDetector

        vad = VADDetector(
            config.vad_silence_duration_ms,
            config.vad_min_speech_ms,
            config.vad_threshold,
        )
        padded = np.concatenate(
            (pcm, np.zeros((config.vad_silence_duration_ms + 600) * 16, dtype=np.int16))
        )
        events = [
            vad.process_chunk(padded[offset : offset + CHUNK_SIZE])
            for offset in range(0, len(padded) - CHUNK_SIZE + 1, CHUNK_SIZE)
        ]
        require(
            "speech_start" in events and "speech_end" in events,
            "VAD не выделил тестовую речь; проверьте настройки VAD",
        )
        return pcm.tobytes(), time.perf_counter() - started

    pcm, synthesis_s = await asyncio.to_thread(synthesize)
    local_config = (
        config.model_copy(update={"stt_provider": "local"})
        if config.stt_provider == "deepgram"
        else config
    )
    async with open_stt(local_config) as stt:
        started = time.perf_counter()
        transcript = await stt.transcribe_buffer(pcm)
        recognition_s = time.perf_counter() - started
    require(
        ("hello" if config.stt_language == "en" else "привет") in transcript.lower(),
        f"Не распознана тестовая фраза: {transcript!r}",
    )
    return f"{transcript!r}; TTS {synthesis_s:.1f} с, STT {recognition_s:.1f} с"
