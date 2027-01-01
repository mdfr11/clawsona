import argparse
import asyncio
import logging
import signal
import sys
from contextlib import AsyncExitStack, nullcontext
from logging.handlers import RotatingFileHandler
from pathlib import Path

from clawsona.config import Settings
from clawsona.openclaw_client import create_chat_client
from clawsona.timing import format_duration, stage_timer, trace_turn

logger = logging.getLogger(__name__)


def setup_logging(level="INFO", log_file=None) -> None:
    handlers = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
            )
        )
    logging.basicConfig(
        level=level,
        format="%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    # Keep signed download URLs and low-level HTTP chatter out of normal logs.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)


async def async_main(
    config: Settings | None = None, *, music=None, display=None, files=None
) -> None:
    from clawsona.local_speech import open_stt

    config = config or Settings()
    chat = create_chat_client(config)
    async with AsyncExitStack() as stack:
        with stage_timer("startup_stt", provider=config.stt_provider):
            stt = await stack.enter_async_context(open_stt(config))
        await _run_voice(config, stt, chat, music, display, files)


async def _run_voice(config, stt, chat, music, display, files) -> None:
    from clawsona.audio_io import AudioCapture
    from clawsona.display import serve_display
    from clawsona.echo_filter import PlaybackEchoFilter, observe_playback
    from clawsona.local_speech import create_tts
    from clawsona.orchestrator import Orchestrator
    from clawsona.vad import CHUNK_SIZE, VADDetector
    from clawsona.wakeword import WakeWordDetector

    with stage_timer("startup_tts", provider=config.tts_provider):
        tts = create_tts(config)
    wakeword = (
        WakeWordDetector(config.assistant_name, config.assistant_aliases)
        if config.activation == "name"
        else None
    )
    echo_filter = (
        PlaybackEchoFilter(config.sample_rate, frame_size=CHUNK_SIZE)
        if config.barge_in_enabled
        and config.barge_in_mode == "name"
        and config.barge_in_echo_filter
        else None
    )
    audio = AudioCapture(
        config.sample_rate,
        CHUNK_SIZE,
        device=config.input_device,
        echo_filter=echo_filter,
    )
    with stage_timer("startup_vad"):
        vad = VADDetector(
            config.vad_silence_duration_ms,
            config.vad_min_speech_ms,
            config.vad_threshold,
            short_silence_ms=None
            if config.vad_early_reply
            else config.vad_short_silence_ms,
        )
    orch = Orchestrator(
        config,
        audio,
        wakeword,
        vad,
        stt,
        chat,
        tts,
        music=music,
        display=display,
        files=files,
    )
    logger.info(
        "STT=%s, TTS=%s, LLM=%s",
        config.stt_provider,
        config.tts_provider,
        config.chat_model,
    )
    logger.info("Модули: %s", ", ".join(sorted(config.enabled_modules)) or "выключены")
    if config.stt_provider == "tinyasr":
        logger.info(
            "TinyASR en-ru-uk: язык %s, потоков %d, буфер начала речи %s, "
            "базовая пауза завершения реплики %s",
            config.stt_language,
            config.whisper_cpu_threads,
            format_duration(config.vad_pre_roll_ms / 1000),
            format_duration(config.vad_silence_duration_ms / 1000),
        )
    elif config.stt_provider == "local":
        if config.whisper_backend == "whisper_cpp":
            model = config.whisper_cpp_model
            backend = "whisper.cpp"
        else:
            model = config.whisper_model
            backend = "faster-whisper CPU int8"
        logger.info(
            "Whisper %s (%s): язык %s, потоков %d, beam %d, "
            "буфер начала речи %s, базовая пауза завершения реплики %s",
            model,
            backend,
            config.stt_language,
            config.whisper_cpu_threads,
            config.whisper_beam_size,
            format_duration(config.vad_pre_roll_ms / 1000),
            format_duration(config.vad_silence_duration_ms / 1000),
        )
    if config.tts_provider == "elevenlabs":
        logger.info(
            "ElevenLabs %s, голос %s, резерв Piper: %s",
            config.elevenlabs_model,
            config.elevenlabs_voice_id,
            "включён" if config.elevenlabs_fallback else "отключён",
        )
    activation = (
        f"Скажи «{config.assistant_name}»" if wakeword else "Говори после ответа"
    )
    if config.barge_in_enabled:
        logger.info(
            "Прерывание ответа: %s",
            f"по имени «{config.assistant_name}» или короткой командой остановки"
            if config.barge_in_mode == "name"
            else "любой фразой (для наушников)",
        )
    if echo_filter is not None:
        logger.info("Включён фильтр эха собственной озвучки (%s)", echo_filter.backend)
    if music is not None:
        logger.info(
            "Во время музыки: %s",
            {
                "commands": "без имени только короткие команды; разговор по имени",
                "name": "все обращения по имени",
                "all": "свободный диалог без имени",
            }[config.music_follow_up],
        )
    screen = (
        serve_display(
            config,
            display,
            orch.set_microphone_muted,
            music,
            interrupt_reply=orch.interrupt_reply,
        )
        if display is not None
        else nullcontext()
    )
    try:
        with observe_playback(echo_filter):
            async with screen:
                print(
                    f"{config.assistant_name}: можно говорить. {activation}. Для выхода — Ctrl+C.",
                    flush=True,
                )
                await orch.run()
    finally:
        if echo_filter is not None:
            echo_filter.close()


class ConsoleTTS:
    async def speak(self, text):
        print(text, flush=True)


async def text_main(config: Settings, *, files=None) -> None:
    from clawsona.orchestrator import Orchestrator

    orch = Orchestrator(
        config,
        None,
        None,
        None,
        None,
        create_chat_client(config),
        ConsoleTTS(),
        files=files,
    )
    print(
        f"{config.assistant_name}: текстовый режим. /reset — новый разговор, /quit — выход."
    )
    # input() is only called while no background model/audio work is active.
    while True:
        try:
            text = input("Ты: ").strip()
        except EOFError:
            return
        if text == "/quit":
            return
        if text == "/reset":
            orch.reset_conversation()
            continue
        if not text:
            continue
        print(f"{config.assistant_name}: ", end="", flush=True)
        try:
            with trace_turn() as turn:
                await orch._think_and_speak(text)
                turn.result = "reply"
        except Exception as exc:
            logger.error("Не удалось получить ответ: %s", exc)


async def dispatch(args) -> int:
    from clawsona.models import prepare_models

    overrides = (
        {"piper_voice": args.voice, "tts_provider": "piper"} if args.voice else {}
    )
    if args.display:
        overrides["display_enabled"] = True
    config = Settings(**overrides)
    if (
        args.display
        and config.clawsona_modules is not None
        and "display" not in config.enabled_modules
    ):
        config.clawsona_modules = (*config.clawsona_modules, "display")
    setup_logging(config.log_level, config.log_file)
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
    except (NotImplementedError, RuntimeError):
        pass
    if args.command == "openclaw-setup":
        from clawsona.openclaw_setup import prepare_openclaw

        await prepare_openclaw(config)
    elif args.command == "openclaw-gateway":
        from clawsona.openclaw_setup import run_gateway

        await run_gateway(config)
    elif args.command == "yandex-login":
        from clawsona.yandex_auth import login

        await login()
    elif args.command == "gmail-login":
        from clawsona.gmail_auth import login

        await asyncio.to_thread(
            login,
            config.gmail_credentials_file,
            args.client_secrets,
            drafts=args.drafts,
            no_browser=args.no_browser,
            port=args.oauth_port,
        )
        access = "чтение и черновики" if args.drafts else "чтение"
        print(f"Gmail подключён ({access}).", flush=True)
    elif args.command == "tools":
        from clawsona.tool_server import serve_tools

        if not config.openclaw_tool_modules:
            print("Модули для OpenClaw выключены.", flush=True)
            return 0
        async with serve_tools(config):
            print("Локальные инструменты OpenClaw запущены.", flush=True)
            await asyncio.Event().wait()
    elif args.command == "setup":
        await prepare_models(config, args.only)
    elif args.command == "elevenlabs-voices":
        from clawsona.elevenlabs_tts import list_voices

        for voice in await list_voices(config.elevenlabs_api_key):
            labels = voice.get("labels", {})
            print(
                f"{voice['voice_id']}  {voice['name']}  "
                f"({labels.get('gender', '?')}, {labels.get('language', '?')})"
            )
    elif args.command == "voice-test":
        from clawsona.local_speech import PiperTTS, create_tts

        with stage_timer(
            "startup_tts", provider="piper" if args.voice else config.tts_provider
        ):
            tts = (
                PiperTTS(
                    config.piper_model_path,
                    device=config.output_device,
                    speed=config.piper_english_speed
                    if args.voice.startswith("en_")
                    else 1.0,
                )
                if args.voice
                else create_tts(config)
            )
        phrase = (
            args.say
            if args.say is not None
            else (
                f"Привет! Я {config.assistant_name}. Давай поговорим или вместе разберёмся в чём-нибудь новом."
            )
        )
        if args.output:
            if not hasattr(tts, "save_wav"):
                raise ValueError("Экспорт WAV поддерживают Piper, LoudKit и ElevenLabs")
            path = args.output.expanduser().resolve()
            await tts.save_wav(phrase, path)
            print(f"Озвучка {'piper' if args.voice else config.tts_provider}: {path}")
        else:
            await tts.speak(phrase)
    elif args.command == "doctor":
        from clawsona.diagnostics import doctor

        return await doctor(
            config,
            check_llm=args.check_llm,
            check_audio=not args.no_audio,
            check_speech=args.check_speech,
        )
    elif args.command == "devices":
        import sounddevice as sd

        print(sd.query_devices())
    else:
        from clawsona.openclaw_setup import ensure_gateway
        from clawsona.tool_server import create_file_actions, serve_tools

        text_mode = args.command == "text" or args.text
        display = None
        if not text_mode and "display" in config.enabled_modules:
            from clawsona.display import DisplayState

            display = DisplayState(config)

        def show_file(file):
            if display is not None:
                display.show_file(file)
            elif file.text and file.text != file.voice:
                print(file.terminal_text(), flush=True)

        files = create_file_actions(config)
        async with (
            serve_tools(config, files=files, show_file=show_file) as music,
            ensure_gateway(config),
        ):
            if text_mode:
                await text_main(config, files=files)
            else:
                await async_main(config, music=music, display=display, files=files)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ClawSona — голосовой компаньон для OpenClaw"
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=[
            "run",
            "setup",
            "doctor",
            "devices",
            "text",
            "openclaw-setup",
            "openclaw-gateway",
            "tools",
            "yandex-login",
            "gmail-login",
            "voice-test",
            "elevenlabs-voices",
        ],
    )
    parser.add_argument(
        "--text", action="store_true", help="Текстовый диалог без микрофона"
    )
    parser.add_argument(
        "--display", action="store_true", help="Включить локальный экран (run)"
    )
    parser.add_argument(
        "--only",
        choices=["all", "stt", "tts"],
        default="all",
        help="Какие модели подготовить (setup)",
    )
    parser.add_argument(
        "--check-llm",
        action="store_true",
        help="Проверить реальный ответ модели (doctor)",
    )
    parser.add_argument(
        "--check-speech",
        action="store_true",
        help="Проверить локальную озвучку и распознавание без микрофона (doctor)",
    )
    parser.add_argument(
        "--no-audio", action="store_true", help="Пропустить проверку устройств (doctor)"
    )
    parser.add_argument(
        "--client-secrets", type=Path, help="JSON клиента Google OAuth (gmail-login)"
    )
    parser.add_argument(
        "--drafts", action="store_true", help="Разрешить черновики (gmail-login)"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Вывести ссылку входа (gmail-login)"
    )
    parser.add_argument(
        "--oauth-port",
        type=int,
        default=8765,
        help="Локальный порт OAuth (gmail-login)",
    )
    parser.add_argument(
        "--voice", help="Разовый выбор модели Piper (setup, voice-test, run)"
    )
    parser.add_argument(
        "--output", type=Path, help="Сохранить WAV вместо воспроизведения (voice-test)"
    )
    parser.add_argument(
        "--say",
        default=None,
        help="Текст для проверки голоса (voice-test)",
    )
    args = parser.parse_args()
    if args.display and (args.command != "run" or args.text):
        parser.error("--display поддерживается только в голосовом режиме (run)")
    if args.command == "gmail-login":
        if not args.client_secrets:
            parser.error("gmail-login требует --client-secrets ПУТЬ")
        if not 1024 <= args.oauth_port <= 65535:
            parser.error("--oauth-port должен быть от 1024 до 65535")
    try:
        code = asyncio.run(dispatch(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nГолосовой помощник завершает работу.", flush=True)
        code = 0
    except Exception as exc:
        print(
            f"Ошибка запуска: {exc}\nПроверка настройки: clawsona doctor",
            file=sys.stderr,
        )
        code = 1
    raise SystemExit(code)
