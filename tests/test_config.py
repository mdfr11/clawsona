import pytest
from pydantic import ValidationError

from clawsona.config import Settings
from clawsona.openclaw_client import OpenClawClient, create_chat_client


def test_settings_repr_excludes_credentials():
    credentials = {
        name: f"private-value-{index}"
        for index, name in enumerate(
            (
                "deepseek_api_key",
                "openclaw_gateway_token",
                "clawsona_tools_token",
                "yandex_music_token",
                "elevenlabs_api_key",
                "deepgram_api_key",
            )
        )
    }
    config = Settings(_env_file=None, **credentials)
    assert all(value not in repr(config) for value in credentials.values())


def test_local_speech_requires_no_cloud_speech_keys(monkeypatch):
    for name in (
        "DEEPSEEK_API_KEY",
        "DEEPGRAM_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    config = Settings(_env_file=None, openclaw_gateway_token="gateway-test")
    assert config.stt_provider == "local"
    assert config.tts_provider == "piper"
    assert config.follow_up_without_name is True
    assert config.conversation_timeout_s == 120
    assert create_chat_client(config).model == "openclaw/clawsona"


def test_default_agent_is_openclaw():
    config = Settings(_env_file=None, openclaw_gateway_token="gateway-test")
    client = create_chat_client(config)
    assert isinstance(client, OpenClawClient)
    assert client.base_url == config.openclaw_url
    assert client.model == f"openclaw/{config.openclaw_agent}"


def test_chat_client_requires_only_the_gateway_key():
    config = Settings(_env_file=None, deepseek_api_key="", openclaw_gateway_token="")
    with pytest.raises(ValueError, match="openclaw-setup"):
        create_chat_client(config)
    config.openclaw_gateway_token = "test"
    create_chat_client(config)


def test_legacy_direct_model_settings_do_not_change_the_gateway(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "LLM_PROVIDER=legacy\nLLM_MODEL=legacy-model\nLLM_BASE_URL=http://ignored.test\n"
    )
    config = Settings(_env_file=env, openclaw_gateway_token="fixture")
    client = create_chat_client(config)
    assert client.model == "openclaw/clawsona"
    assert client.base_url == "http://127.0.0.1:18791/v1"


def test_module_list_overrides_legacy_switches(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "MUSIC_ENABLED=true\nDISPLAY_ENABLED=true\n"
        "CLAWSONA_MODULES= Files, SEARCH, files, weather\n"
    )
    config = Settings(_env_file=env)
    assert config.clawsona_modules == ("files", "search")
    assert config.enabled_modules == {"files", "search"}
    assert config.openclaw_tool_modules == ("files", "search")


def test_empty_module_list_disables_all_optional_features(tmp_path):
    env = tmp_path / ".env"
    env.write_text("MUSIC_ENABLED=true\nDISPLAY_ENABLED=true\nCLAWSONA_MODULES=\n")
    assert Settings(_env_file=env).enabled_modules == frozenset()


def test_legacy_module_switches_still_work():
    config = Settings(_env_file=None, music_enabled=True, display_enabled=True)
    assert config.enabled_modules == {"music", "search", "display"}


def test_default_modules_do_not_give_openclaw_file_access():
    assert Settings(_env_file=None).openclaw_tool_modules == ("search",)


@pytest.mark.parametrize(
    "overrides",
    [
        {"sample_rate": 8000},
        {"assistant_name": ""},
        {"max_utterance_s": 0},
        {"vad_threshold": 5},
        {"max_history_turns": 0},
        {"piper_voice": "../../other"},
        {"clawsona_modules": "files,typo"},
    ],
)
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **overrides)


def test_paths_devices_and_url(tmp_path):
    config = Settings(
        _env_file=None,
        models_dir=tmp_path,
        input_device="2",
        output_device="",
        openclaw_url="http://localhost:9000/v1/",
        openclaw_gateway_token="fixture",
    )
    assert config.input_device == 2
    assert config.output_device is None
    assert create_chat_client(config).base_url == "http://localhost:9000/v1"
    assert config.piper_model_path == tmp_path / "piper/ru_RU-denis-medium.onnx"
    assert Settings(_env_file=None, log_file="").log_file is None


def test_custom_name_and_csv_aliases_can_be_set_in_environment(monkeypatch):
    monkeypatch.setenv("ASSISTANT_NAME", "  Жан   Люк  ")
    monkeypatch.setenv("ASSISTANT_ALIASES", "Jean Luc, Captain")
    config = Settings(_env_file=None)
    assert config.assistant_name == "Жан Люк"
    assert config.assistant_aliases == ["Jean Luc", "Captain"]


def test_explicit_assistant_name_overrides_environment_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text("ASSISTANT_NAME=Мира\n")
    assert Settings(_env_file=path).assistant_name == "Мира"
    assert Settings(_env_file=path, assistant_name="Атлас").assistant_name == "Атлас"


@pytest.mark.parametrize(
    "values",
    [
        {"assistant_name": "  "},
        {"assistant_name": "А\nБ"},
        {"assistant_name": "123"},
        {"assistant_aliases": [""]},
        {"assistant_aliases": "Mira,\nMira"},
    ],
)
def test_invalid_identity_is_rejected(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)
