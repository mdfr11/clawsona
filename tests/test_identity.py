import asyncio
import json
from datetime import datetime
from unittest.mock import AsyncMock

import pytest
from dotenv import dotenv_values

from clawsona.config import Settings
from clawsona.openclaw_setup import (
    _sync_tool_modules,
    archive_default_workspace_templates,
    child_env,
    prepare_openclaw,
)
from clawsona.prompts import (
    AGENT_SYSTEM_PROMPT,
    VOICE_INPUT_INSTRUCTIONS,
    build_system_prompt,
)


@pytest.mark.parametrize("name", ["Мира", "Atlas", "Жан Люк"])
@pytest.mark.parametrize("agent", [False, True])
def test_model_identity_is_configured_in_all_modes(name, agent):
    prompt = build_system_prompt(name, agent=agent)
    assert json.dumps(name, ensure_ascii=False) in prompt
    assert "только по твоему имени" in prompt
    assert ("clawsona_search" in prompt) is agent
    # The stored workspace instructions are name-neutral. A changed config
    # takes effect in the next request without an old SOUL overriding it.
    assert "Твоё имя:" not in AGENT_SYSTEM_PROMPT


def test_agent_prompt_mentions_only_selected_tools():
    before = datetime.now().astimezone().isoformat(timespec="minutes")
    prompt = build_system_prompt("Мира", agent=True, tool_modules=("search",))
    after = datetime.now().astimezone().isoformat(timespec="minutes")
    assert "clawsona_search" in prompt
    assert "clawsona_music" not in prompt
    assert "clawsona_weather" not in prompt
    assert before in prompt or after in prompt
    assert "Текущая дата" not in build_system_prompt(
        "Мира", agent=True, tool_modules=()
    )


def test_gateway_can_disable_fast_chat_without_changing_the_prompt(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_FAST_CHAT", "true")
    config = Settings(_env_file=None)
    assert (
        child_env(config)["CLAWSONA_VOICE_PROMPT"] == VOICE_INPUT_INSTRUCTIONS.strip()
    )
    monkeypatch.setenv("DEEPSEEK_FAST_CHAT", "false")
    assert child_env(Settings(_env_file=None))["CLAWSONA_VOICE_PROMPT"] == ""


def test_gateway_can_hide_session_status_only_for_fast_chat(monkeypatch):
    assert child_env(Settings(_env_file=None))["CLAWSONA_CHAT_SESSION_STATUS"] == "1"
    monkeypatch.setenv("DEEPSEEK_CHAT_SESSION_STATUS", "false")
    env = child_env(Settings(_env_file=None))
    assert env["CLAWSONA_CHAT_SESSION_STATUS"] == "0"
    assert env["CLAWSONA_VOICE_PROMPT"] == VOICE_INPUT_INSTRUCTIONS.strip()


def test_module_sync_keeps_other_tools_and_explicit_denials(tmp_path, monkeypatch):
    monkeypatch.setattr("clawsona.openclaw_setup.profile_dir", lambda config: tmp_path)
    target = tmp_path / "openclaw.json"
    previous = {
        "agents": {"list": [{"id": "clawsona"}]},
        "plugins": {"entries": {"clawsona-tools": {"enabled": True}}},
        "tools": {
            "allow": [
                "session_status",
                "clawsona_music",
                "clawsona_weather",
                "custom_tool",
            ],
            "deny": ["exec", "clawsona_weather"],
        },
    }
    target.write_text(json.dumps(previous))
    config = Settings(_env_file=None, clawsona_modules=("search",))
    assert child_env(config)["CLAWSONA_OPENCLAW_MODULES"] == "search"
    _sync_tool_modules(config)
    updated = json.loads(target.read_text())
    assert updated["tools"] == {
        "allow": ["session_status", "custom_tool", "clawsona_search"],
        "deny": ["exec", "clawsona_weather"],
    }
    assert updated["agents"] == previous["agents"]
    assert updated["plugins"] == previous["plugins"]


def test_module_sync_repairs_only_managed_deepseek_token_field(tmp_path, monkeypatch):
    monkeypatch.setattr("clawsona.openclaw_setup.profile_dir", lambda config: tmp_path)
    provider = {
        "baseUrl": "https://api.deepseek.com",
        "api": "openai-completions",
        "models": [
            {"id": "deepseek-flash", "compat": {"supportsTools": True}},
            {"id": "deepseek-v4-pro"},
        ],
    }
    target = tmp_path / "openclaw.json"
    target.write_text(
        json.dumps(
            {
                "agents": {"list": [{"id": "clawsona"}]},
                "plugins": {"entries": {"clawsona-tools": {"enabled": True}}},
                "tools": {"allow": ["session_status", "clawsona_search"]},
                "models": {"providers": {"deepseek": provider}},
            }
        )
    )
    config = Settings(_env_file=None, clawsona_modules=("search",))

    _sync_tool_modules(config)

    updated = json.loads(target.read_text())
    models = updated["models"]["providers"]["deepseek"]["models"]
    assert models[0]["compat"] == {
        "supportsTools": True,
        "maxTokensField": "max_tokens",
    }
    assert models[1] == provider["models"][1]

    models[0]["compat"]["maxTokensField"] = "max_completion_tokens"
    target.write_text(json.dumps(updated))
    _sync_tool_modules(config)
    assert json.loads(target.read_text()) == updated


def test_module_sync_adds_a_separate_agent_without_tools(tmp_path, monkeypatch):
    monkeypatch.setattr("clawsona.openclaw_setup.profile_dir", lambda config: tmp_path)
    target = tmp_path / "openclaw.json"
    main_agent = {"id": "clawsona", "skills": []}
    target.write_text(
        json.dumps(
            {
                "agents": {"list": [main_agent]},
                "plugins": {"entries": {"clawsona-tools": {"enabled": True}}},
                "tools": {"allow": ["session_status"]},
            }
        )
    )
    config = Settings(_env_file=None, clawsona_modules=("files",))
    _sync_tool_modules(config)
    _sync_tool_modules(config)
    main, notes = json.loads(target.read_text())["agents"]["list"]
    assert main == main_agent
    assert notes["id"] == config.openclaw_notes_agent
    assert notes["tools"] == {"deny": ["*"]}
    assert notes["skills"] == []


def test_module_sync_updates_old_workspace_instructions_without_config_changes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("clawsona.openclaw_setup.profile_dir", lambda config: tmp_path)
    target = tmp_path / "openclaw.json"
    profile = json.dumps(
        {
            "agents": {"list": [{"id": "clawsona"}]},
            "plugins": {"entries": {"clawsona-tools": {"enabled": True}}},
            "tools": {"allow": ["session_status", "clawsona_search"]},
        }
    )
    target.write_text(profile)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    soul, agents = workspace / "SOUL.md", workspace / "AGENTS.md"
    soul.write_text(
        "Обращайся ко мне на ты.\n"
        "Ты работаешь через OpenClaw. Для актуальной погоды используй clawsona_weather,\n"
        "для поиска в интернете clawsona_search. Музыкой управляй по запросу.\n"
    )
    agents.write_text(
        "Следуй SOUL.md. Для погоды, поиска и музыки используй только доступные инструменты. "
        "Не заявляй об успехе при ошибке инструмента.\n"
        "Предпочитаю короткие ответы.\n"
    )
    config = Settings(_env_file=None, clawsona_modules=("search",))
    _sync_tool_modules(config)
    _sync_tool_modules(config)
    assert target.read_text() == profile
    assert soul.read_text() == (
        "Обращайся ко мне на ты.\n"
        "Ты работаешь через OpenClaw. Для актуальных сведений используй доступный веб-поиск.\n"
        "Музыкой управляй по запросу.\n"
    )
    assert agents.read_text() == (
        "Следуй SOUL.md. Используй доступные инструменты по назначению. "
        "Сообщай об успехе только после подтверждения инструмента.\n"
        "Предпочитаю короткие ответы.\n"
    )


@pytest.mark.asyncio
async def test_openclaw_setup_preserves_configured_name_and_activation(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "profile"
    monkeypatch.setattr("clawsona.openclaw_setup.profile_dir", lambda config: root)
    monkeypatch.setattr(
        "clawsona.openclaw_setup.command", lambda config: ["fixture-gateway"]
    )
    process = AsyncMock()
    process.wait.return_value = 0
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    env = tmp_path / ".env"
    env.write_text("ACTIVATION=continuous\nASSISTANT_NAME=Мира\nOTHER_SETTING=keep\n")
    config = Settings(
        _env_file=env,
        assistant_aliases=["Mira"],
        deepseek_api_key="fixture-key",
        llm_max_tokens=512,
    )
    await prepare_openclaw(config)
    saved = dotenv_values(env)
    assert saved["ASSISTANT_NAME"] == "Мира"
    assert saved["ASSISTANT_ALIASES"] == "Mira"
    assert saved["ACTIVATION"] == "continuous"
    assert saved["OTHER_SETTING"] == "keep"
    assert (
        json.loads((root / "openclaw.json").read_text())["agents"]["list"][0]["name"]
        == "Мира"
    )
    assert (root / "workspace/SOUL.md").read_text() == AGENT_SYSTEM_PROMPT
    prepared = json.loads((root / "openclaw.json").read_text())
    assert prepared["agents"]["list"][0]["skills"] == []
    assert prepared["agents"]["defaults"]["skipBootstrap"] is True
    model = prepared["models"]["providers"]["deepseek"]["models"][0]
    assert model["compat"]["maxTokensField"] == "max_tokens"
    assert (
        prepared["agents"]["defaults"]["models"]["deepseek/deepseek-flash"]["params"][
            "maxTokens"
        ]
        == 512
    )


def test_context_cleanup_only_archives_exact_unmodified_placeholders(tmp_path):
    workspace, templates = tmp_path / "workspace", tmp_path / "templates"
    workspace.mkdir()
    templates.mkdir()
    for name in ("USER.md", "TOOLS.md", "BOOTSTRAP.md", "SOUL.md"):
        (templates / name).write_text(
            "---\nsummary: fixture\n---\n\nDefault placeholder\n"
        )
        (workspace / name).write_text("Default placeholder\n")
    (workspace / "USER.md").write_text("My personalized instructions\n")
    assert archive_default_workspace_templates(workspace, templates) == [
        "TOOLS.md",
        "BOOTSTRAP.md",
    ]
    assert (workspace / "USER.md").read_text() == "My personalized instructions\n"
    assert (workspace / "SOUL.md").read_text() == "Default placeholder\n"
    assert not (workspace / "BOOTSTRAP.md").exists()
    assert (
        workspace / ".clawsona-template-backup/BOOTSTRAP.md"
    ).read_text() == "Default placeholder\n"
    assert archive_default_workspace_templates(workspace, templates) == []


def test_context_cleanup_never_overwrites_an_existing_backup(tmp_path):
    workspace, templates = tmp_path / "workspace", tmp_path / "templates"
    (workspace / ".clawsona-template-backup").mkdir(parents=True)
    templates.mkdir()
    (workspace / "TOOLS.md").write_text("Default")
    (templates / "TOOLS.md").write_text("Default")
    (workspace / ".clawsona-template-backup/TOOLS.md").write_text("Previous backup")
    assert archive_default_workspace_templates(workspace, templates) == []
    assert (workspace / "TOOLS.md").read_text() == "Default"
    assert (
        workspace / ".clawsona-template-backup/TOOLS.md"
    ).read_text() == "Previous backup"
