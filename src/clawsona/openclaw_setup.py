"""Provision the configured profile; never edit the main OpenClaw profile."""

import asyncio
import json
import os
import secrets
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse

from clawsona.modules import OPENCLAW_TOOLS
from clawsona.prompts import AGENT_SYSTEM_PROMPT, VOICE_INPUT_INSTRUCTIONS
from clawsona.timing import stage_timer

_WORKSPACE_AGENT_INSTRUCTIONS = (
    "Следуй SOUL.md. Используй доступные инструменты по назначению. "
    "Сообщай об успехе только после подтверждения инструмента.\n"
)
_RETIRED_WEATHER_INSTRUCTIONS = {
    "SOUL.md": (
        "Ты работаешь через OpenClaw. Для актуальной погоды используй clawsona_weather,\n"
        "для поиска в интернете clawsona_search. ",
        "Ты работаешь через OpenClaw. Для актуальных сведений используй доступный веб-поиск.\n",
    ),
    "AGENTS.md": (
        "Следуй SOUL.md. Для погоды, поиска и музыки используй только доступные инструменты. "
        "Не заявляй об успехе при ошибке инструмента.\n",
        _WORKSPACE_AGENT_INSTRUCTIONS,
    ),
}


def update_env(values, path=Path(".env")):
    # Preserve all existing settings and credentials; only replace named entries.
    lines = path.read_text().splitlines() if path.exists() else []
    found = set()
    for index, line in enumerate(lines):
        key = line.partition("=")[0]
        if key in values:
            lines[index] = f"{key}={values[key]}"
            found.add(key)
    lines.extend(f"{key}={value}" for key, value in values.items() if key not in found)
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o600)


def profile_dir(config):
    return Path.home() / f".openclaw-{config.openclaw_profile}"


def command(config):
    # Reuse the installed CLI; the profile and workspace are strictly separate.
    binary = shutil.which("openclaw")
    if not binary:
        raise FileNotFoundError("Установите OpenClaw: https://docs.openclaw.ai/install")
    return [binary, "--profile", config.openclaw_profile]


def child_env(config):
    return {
        **os.environ,
        "DEEPSEEK_API_KEY": config.deepseek_api_key,
        "OPENCLAW_GATEWAY_TOKEN": config.openclaw_gateway_token,
        "CLAWSONA_TOOLS_TOKEN": config.clawsona_tools_token,
        "CLAWSONA_OPENCLAW_MODULES": ",".join(config.openclaw_tool_modules),
        "CLAWSONA_EARLY_REPLY": "1" if config.vad_early_reply else "0",
        "CLAWSONA_CHAT_SESSION_STATUS": "1"
        if config.deepseek_chat_session_status
        else "0",
        "CLAWSONA_VOICE_PROMPT": (
            VOICE_INPUT_INSTRUCTIONS.strip() if config.deepseek_fast_chat else ""
        ),
    }


def _enabled_tools(config):
    return [OPENCLAW_TOOLS[module] for module in config.openclaw_tool_modules]


def _add_notes_agent(config, agents, root):
    if "files" not in config.enabled_modules:
        return False
    for agent in agents:
        if agent["id"] == config.openclaw_notes_agent:
            if "*" not in agent.get("tools", {}).get("deny", []):
                raise ValueError(
                    "Для агента конспектов OpenClaw задайте tools.deny=['*']"
                )
            return False
    workspace = root / "notes-workspace"
    workspace.mkdir(exist_ok=True)
    agents.append(
        {
            "id": config.openclaw_notes_agent,
            "name": "ClawSona Notes",
            "workspace": str(workspace),
            "skills": [],
            "tools": {"deny": ["*"]},
        }
    )
    return True


def _replace_if_unchanged(path, source, updated):
    handle = NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(updated)
        if not path.is_symlink() and path.read_text(encoding="utf-8") == source:
            temporary.replace(path)
    except FileNotFoundError:
        return
    finally:
        temporary.unlink(missing_ok=True)


def _sync_workspace_instructions(workspace):
    if workspace.is_symlink():
        return
    for filename, (old, new) in _RETIRED_WEATHER_INSTRUCTIONS.items():
        path = workspace / filename
        if not path.is_file() or path.is_symlink():
            continue
        source = path.read_text(encoding="utf-8")
        if old in source:
            _replace_if_unchanged(path, source, source.replace(old, new, 1))


def _sync_deepseek_token_limit(data):
    provider = data.get("models", {}).get("providers", {}).get("deepseek", {})
    if (
        provider.get("baseUrl") != "https://api.deepseek.com"
        or provider.get("api") != "openai-completions"
    ):
        return False
    for model in provider.get("models", []):
        if (
            model.get("id") == "deepseek-flash"
            and model.get("api", provider["api"]) == "openai-completions"
        ):
            compat = model.setdefault("compat", {})
            if "maxTokensField" not in compat:
                compat["maxTokensField"] = "max_tokens"
                return True
    return False


def _sync_tool_modules(config):
    """Refresh tools, model compatibility, and instructions in the managed profile."""
    target = profile_dir(config) / "openclaw.json"
    try:
        source = target.read_text()
        data = json.loads(source)
    except (FileNotFoundError, json.JSONDecodeError):
        return
    if not isinstance(data, dict):
        return
    agents = data.get("agents", {}).get("list", [])
    entries = data.get("plugins", {}).get("entries", {})
    tools = data.get("tools", {})
    previous = tools.get("allow")
    if (
        not agents
        or agents[0].get("id") != config.openclaw_agent
        or "clawsona-tools" not in entries
        or not isinstance(previous, list)
    ):
        return
    _sync_workspace_instructions(target.parent / "workspace")
    managed = {*OPENCLAW_TOOLS.values(), "clawsona_weather"}
    allowed = [
        tool
        for tool in previous
        if not isinstance(tool, str) or tool.lower() not in managed
    ]
    allowed.extend(_enabled_tools(config))
    agent_added = _add_notes_agent(config, agents, target.parent)
    model_updated = _sync_deepseek_token_limit(data)
    if previous == allowed and not agent_added and not model_updated:
        return
    tools["allow"] = allowed
    _replace_if_unchanged(
        target, source, json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )


def archive_default_workspace_templates(workspace, templates=None):
    """Archive only exact bundled placeholders; keep personalized files intact."""
    if templates is None:
        binary = shutil.which("openclaw")
        if not binary:
            return []
        templates = Path(binary).resolve().parent / "docs/reference/templates"
    moved = []
    backup = workspace / ".clawsona-template-backup"
    for name in ("TOOLS.md", "IDENTITY.md", "USER.md", "HEARTBEAT.md", "BOOTSTRAP.md"):
        source, template = workspace / name, templates / name
        destination = backup / name
        if not source.is_file() or not template.is_file() or destination.exists():
            continue
        default = template.read_text()
        if default.startswith("---\n"):
            _, separator, body = default[4:].partition("\n---\n")
            if not separator:
                continue
            default = body
        if source.read_text().strip() != default.strip():
            continue
        backup.mkdir(exist_ok=True, mode=0o700)
        source.rename(destination)
        moved.append(name)
    return moved


async def prepare_openclaw(config):
    command(config)
    if not config.deepseek_api_key:
        raise ValueError("Сначала заполните DEEPSEEK_API_KEY в .env")
    if not config.openclaw_gateway_token:
        config.openclaw_gateway_token = secrets.token_urlsafe(32)
    if not config.clawsona_tools_token:
        config.clawsona_tools_token = secrets.token_urlsafe(32)
    root = profile_dir(config)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = root / "openclaw.json"
    if target.exists():
        old = json.loads(target.read_text())
        if (
            old.get("agents", {}).get("list", [{}])[0].get("id")
            != config.openclaw_agent
        ):
            raise ValueError(
                f"Профиль {config.openclaw_profile} уже используется другим агентом"
            )
        shutil.copy2(target, target.with_suffix(".json.bak"))
    workspace = root / "workspace"
    workspace.mkdir(exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    plugin = repo / "openclaw" / "clawsona-tools"
    bundled = Path(__file__).parent / "openclaw_plugin"
    if bundled.is_dir():
        plugin = bundled
    if not (plugin / "index.js").is_file():
        raise FileNotFoundError(
            "Запускайте openclaw-setup из checkout проекта с папкой openclaw/clawsona-tools"
        )
    data = {
        "gateway": {
            "mode": "local",
            "bind": "loopback",
            "port": urlparse(config.openclaw_url).port or 18791,
            "auth": {"mode": "token", "token": "${OPENCLAW_GATEWAY_TOKEN}"},
            "http": {"endpoints": {"chatCompletions": {"enabled": True}}},
        },
        "agents": {
            "defaults": {
                "workspace": str(workspace),
                "model": {"primary": "deepseek/deepseek-flash"},
                "models": {
                    "deepseek/deepseek-flash": {
                        "params": {"maxTokens": config.llm_max_tokens}
                    }
                },
                "thinkingDefault": "off",
                "skipBootstrap": True,
                "heartbeat": {"every": "0m"},
                "memorySearch": {"enabled": False},
            },
            "list": [
                {
                    "id": config.openclaw_agent,
                    "name": config.assistant_name,
                    "default": True,
                    "workspace": str(workspace),
                    "skills": [],
                }
            ],
        },
        "models": {
            "mode": "merge",
            "providers": {
                "deepseek": {
                    "baseUrl": "https://api.deepseek.com",
                    "apiKey": "${DEEPSEEK_API_KEY}",
                    "api": "openai-completions",
                    "models": [
                        {
                            "id": "deepseek-flash",
                            "name": "DeepSeek Flash",
                            "reasoning": True,
                            "input": ["text"],
                            "contextWindow": 1000000,
                            "maxTokens": 393216,
                        }
                    ],
                }
            },
        },
        "plugins": {
            "allow": ["clawsona-tools"],
            "slots": {"memory": "none"},
            "load": {"paths": [str(plugin)]},
            "entries": {
                "clawsona-tools": {
                    "enabled": True,
                    "config": {
                        "baseUrl": f"http://127.0.0.1:{config.clawsona_tools_port}",
                        "token": "${CLAWSONA_TOOLS_TOKEN}",
                    },
                }
            },
        },
        "tools": {
            "allow": [
                "session_status",
                *_enabled_tools(config),
            ],
            "deny": [
                "exec",
                "process",
                "read",
                "write",
                "edit",
                "browser",
                "message",
                "sessions_spawn",
                "cron",
                "gateway",
                "nodes",
            ],
        },
        "cron": {"enabled": False},
    }
    _add_notes_agent(config, data["agents"]["list"], root)
    _sync_deepseek_token_limit(data)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    target.chmod(0o600)
    (workspace / "SOUL.md").write_text(AGENT_SYSTEM_PROMPT)
    (workspace / "AGENTS.md").write_text(_WORKSPACE_AGENT_INSTRUCTIONS)
    archived = archive_default_workspace_templates(workspace)
    if archived:
        print(
            "Стандартные шаблоны исключены из контекста; резервные копии: "
            f"{workspace / '.clawsona-template-backup'}",
            flush=True,
        )
    update_env(
        {
            "OPENCLAW_GATEWAY_TOKEN": config.openclaw_gateway_token,
            "CLAWSONA_TOOLS_TOKEN": config.clawsona_tools_token,
            "ASSISTANT_NAME": config.assistant_name,
            "ASSISTANT_ALIASES": ",".join(config.assistant_aliases),
        }
    )
    process = await asyncio.create_subprocess_exec(
        *command(config), "config", "validate", env=child_env(config)
    )
    if await process.wait():
        raise RuntimeError("OpenClaw отклонил конфигурацию; смотрите сообщение выше")
    print(
        f"Профиль {config.openclaw_profile} подготовлен. Запуск: clawsona openclaw-gateway",
        flush=True,
    )


async def run_gateway(config):
    args = command(config)
    _sync_tool_modules(config)
    process = await asyncio.create_subprocess_exec(
        *args, "gateway", "run", env=child_env(config)
    )
    try:
        code = await process.wait()
        if code:
            raise RuntimeError(f"OpenClaw завершился с кодом {code}")
    finally:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 10)
            except TimeoutError:
                process.kill()
                await process.wait()


@asynccontextmanager
async def ensure_gateway(config):
    """Start our profile on demand and stop only a process started by this app."""
    address = urlparse(config.openclaw_url)
    if address.hostname not in {"127.0.0.1", "localhost", "::1"}:
        yield
        return

    async def listening():
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(address.hostname, address.port or 18791), 0.5
            )
            writer.close()
            await writer.wait_closed()
            return True
        except (OSError, TimeoutError):
            return False

    with stage_timer("startup_gateway_probe") as metrics:
        already_running = await listening()
        metrics["already_running"] = already_running
    if already_running:
        _sync_tool_modules(config)
        yield
        return
    task = asyncio.create_task(run_gateway(config))
    try:
        with stage_timer("startup_gateway"):
            for _ in range(300):
                if task.done():
                    await task
                    raise RuntimeError("OpenClaw остановился до запуска HTTP API")
                if await listening():
                    break
                await asyncio.sleep(0.1)
            else:
                raise RuntimeError("OpenClaw не запустился за тридцать секунд")
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
