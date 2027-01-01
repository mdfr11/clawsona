import hashlib
import unicodedata
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from clawsona.modules import OPENCLAW_TOOLS, ModuleName


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    if any(unicodedata.category(char).startswith("C") for char in value):
        raise ValueError("Имя не должно содержать управляющие символы")
    value = " ".join(value.split())
    if not 2 <= len(value) <= 40 or not any(char.isalpha() for char in value):
        raise ValueError("Имя должно содержать буквы и занимать от 2 до 40 символов")
    return value


def default_models_dir() -> Path:
    return Path.home() / ".local/share/clawsona/models"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", populate_by_name=True
    )

    deepseek_api_key: str = Field("", repr=False)
    deepseek_fast_chat: bool = True
    deepseek_direct_chat: bool = False
    deepseek_chat_session_status: bool = True
    openclaw_url: str = "http://127.0.0.1:18791/v1"
    openclaw_gateway_token: str = Field("", repr=False)
    openclaw_agent: str = Field("clawsona", pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    openclaw_profile: str = Field("clawsona", pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    openclaw_streaming: bool = True
    clawsona_tools_token: str = Field("", repr=False)
    clawsona_tools_port: int = Field(18792, ge=1024, le=65535)
    clawsona_modules: Annotated[tuple[ModuleName, ...] | None, NoDecode] = None
    gmail_credentials_file: Path = Field(
        default_factory=lambda: Path.home() / ".local/share/clawsona/gmail-auth.json"
    )
    yandex_music_token: str = Field("", repr=False)
    music_enabled: bool = False
    music_volume: int = Field(50, ge=0, le=100)
    music_pause_during_speech: bool = True
    music_speech_mode: Literal["duck", "pause"] = "duck"
    music_duck_ratio: float = Field(0.2, ge=0, le=1)
    music_fade_duration_ms: int = Field(200, ge=0, le=2000)
    music_auto_next: bool = True
    music_follow_up: Literal["commands", "name", "all"] = "commands"
    llm_timeout_s: float = Field(120, gt=0)
    llm_max_tokens: int = Field(384, ge=32, le=4096)
    max_history_turns: int = Field(12, ge=1, le=100)

    stt_provider: Literal["local", "tinyasr", "deepgram"] = "local"
    tts_provider: Literal["piper", "loudkit", "elevenlabs", "edge"] = "piper"
    loudkit_voice: str = Field("joe", pattern=r"^[a-z][a-z0-9_-]*$")
    loudkit_backend: Literal["onnx", "coreml"] = "onnx"
    elevenlabs_api_key: str = Field("", repr=False)
    elevenlabs_voice_id: str = Field("", pattern=r"^[A-Za-z0-9_-]*$")
    elevenlabs_model: str = Field(
        "eleven_v4_turbo", pattern=r"^eleven_v[34](?:_[a-z0-9_]+)?$"
    )
    elevenlabs_timeout_s: float = Field(45, gt=0, le=300)
    elevenlabs_start_timeout_s: float = Field(4, gt=0, le=30)
    elevenlabs_fallback: bool = True
    deepgram_api_key: str = Field("", repr=False)
    tts_voice: str = "ru-RU-DmitryNeural"
    models_dir: Path = Field(default_factory=default_models_dir)
    whisper_backend: Literal["faster_whisper", "whisper_cpp"] = "faster_whisper"
    whisper_model: str = "small"
    whisper_cpp_model: str = Field(
        "large-v3-turbo-q5_0", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$"
    )
    whisper_cpu_threads: int = Field(4, ge=1)
    whisper_beam_size: int = Field(5, ge=1, le=5)
    stt_hotwords: str = ""
    stt_language: Literal["auto", "ru", "en"] = "auto"
    stt_min_logprob: float = Field(-1.0, ge=-5, le=0)
    stt_max_no_speech_prob: float = Field(0.5, gt=0, lt=1)
    stt_max_compression_ratio: float = Field(2.4, gt=1, le=10)
    piper_voice: str = Field(
        "ru_RU-denis-medium",
        pattern=r"^[a-z]{2,3}_[A-Z]{2}-[A-Za-z0-9_]+-(?:x_low|low|medium|high)$",
    )
    piper_english_voice: str = Field(
        "en_US-ljspeech-medium",
        pattern=r"^en_[A-Z]{2}-[A-Za-z0-9_]+-(?:x_low|low|medium|high)$",
    )
    piper_english_speed: float = Field(1.0, ge=0.5, le=2.0)

    activation: Literal["name", "continuous"] = "name"
    assistant_name: str = "Ассистент"
    assistant_aliases: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # Every speech component consumes the same PCM format.
    sample_rate: Literal[16000] = 16000
    input_device: int | str | None = None
    output_device: int | str | None = None
    vad_threshold: float = Field(0.6, gt=0, lt=1)
    vad_silence_duration_ms: int = Field(1800, ge=60, le=5000)
    vad_adaptive_pause: bool = False
    vad_short_silence_ms: int | None = Field(None, ge=60, le=5000)
    vad_early_reply: bool = False
    vad_min_speech_ms: int = Field(180, ge=30, le=1000)
    vad_pre_roll_ms: int = Field(1000, ge=200, le=3000)
    conversation_timeout_s: float = Field(120, gt=0)
    follow_up_without_name: bool = True
    barge_in_enabled: bool = True
    barge_in_mode: Literal["name", "speech"] = "name"
    barge_in_echo_filter: bool = True
    barge_in_min_speech_ms: int = Field(300, ge=100, le=1000)
    barge_in_check_interval_ms: int = Field(1200, ge=500, le=3000)
    max_utterance_s: float = Field(45, ge=1, le=300)
    audio_read_timeout_s: float = Field(3, gt=0)
    error_retry_delay_s: float = Field(2, gt=0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_file: Path | None = Path("logs/clawsona.log")
    log_transcripts: bool = False
    display_enabled: bool = False
    clawsona_display_port: int = Field(18893, ge=1024, le=65535)
    display_language: Literal["ru", "en"] = "ru"
    display_show_captions: bool = True
    file_export_dir: Path = Field(
        default_factory=lambda: Path.home() / "Documents" / "ClawSona"
    )

    @model_validator(mode="after")
    def check_stt_language(self):
        if self.stt_provider == "tinyasr" and self.stt_language == "auto":
            raise ValueError("Для TinyASR задайте STT_LANGUAGE=ru или STT_LANGUAGE=en")
        return self

    @field_validator("clawsona_modules", mode="before")
    @classmethod
    def parse_modules(cls, value):
        if isinstance(value, str):
            names = (name.strip().lower() for name in value.split(","))
            value = tuple(dict.fromkeys(name for name in names if name))
        if isinstance(value, (list, tuple)):
            # Ignore the retired module in existing configurations.
            return tuple(name for name in value if name != "weather")
        return value

    @property
    def enabled_modules(self) -> frozenset[ModuleName]:
        if self.clawsona_modules is not None:
            return frozenset(self.clawsona_modules)
        enabled: set[ModuleName] = {"search"}
        if self.music_enabled:
            enabled.add("music")
        if self.display_enabled:
            enabled.add("display")
        return frozenset(enabled)

    @property
    def openclaw_tool_modules(self) -> tuple[ModuleName, ...]:
        enabled = self.enabled_modules
        return tuple(module for module in OPENCLAW_TOOLS if module in enabled)

    @field_validator("assistant_name")
    @classmethod
    def validate_name(cls, value):
        return normalize_name(value)

    @field_validator("assistant_aliases", mode="before")
    @classmethod
    def parse_aliases(cls, value):
        if isinstance(value, str):
            value = value.split(",") if value.strip() else []
        if not isinstance(value, (list, tuple)):
            raise ValueError("Варианты имени задаются списком или через запятую")
        return list(dict.fromkeys(normalize_name(item) for item in value))

    @field_validator("log_file", mode="before")
    @classmethod
    def parse_log_file(cls, value):
        return Path(value).expanduser().resolve() if value else None

    @field_validator(
        "models_dir", "file_export_dir", "gmail_credentials_file", mode="after"
    )
    @classmethod
    def expand_path(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @field_validator("input_device", "output_device", mode="before")
    @classmethod
    def parse_device(cls, value):
        if value == "":
            return None
        if isinstance(value, str) and value.isdecimal():
            return int(value)
        return value

    @property
    def chat_model(self) -> str:
        return f"openclaw/{self.openclaw_agent}"

    @property
    def openclaw_notes_agent(self) -> str:
        if len(self.openclaw_agent) <= 58:
            return f"{self.openclaw_agent}-notes"
        suffix = hashlib.sha256(self.openclaw_agent.encode()).hexdigest()[:16]
        return f"clawsona-notes-{suffix}"

    @property
    def piper_model_path(self) -> Path:
        return self.models_dir / "piper" / f"{self.piper_voice}.onnx"

    @property
    def piper_english_model_path(self) -> Path:
        return self.models_dir / "piper" / f"{self.piper_english_voice}.onnx"

    @property
    def loudkit_model_path(self) -> Path:
        return self.models_dir / "loudkit" / "loudr-1-turbo"

    @property
    def whisper_model_path(self) -> Path:
        return self.models_dir / "whisper" / self.whisper_model

    @property
    def whisper_cpp_model_path(self) -> Path:
        return self.models_dir / "whisper-cpp" / f"ggml-{self.whisper_cpp_model}.bin"
