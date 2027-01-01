import asyncio
import logging
import secrets
import uuid
from contextlib import aclosing, asynccontextmanager

from aiohttp import ClientSession, web
from pydantic import ValidationError

from clawsona.agent_tools import SEARCH_TIMEOUT, web_search
from clawsona.file_actions import FileActions, FileCommand
from clawsona.gmail import GMAIL_TIMEOUT, GmailClient, GmailCommand
from clawsona.gmail_auth import GmailError
from clawsona.music import YandexMusicPlayer
from clawsona.openclaw_client import create_chat_client, draft_approved
from clawsona.timing import correlation_id, stage_timer, timing_context

logger = logging.getLogger(__name__)
# Leave time to return the error before the OpenClaw plugin's 120-second limit.
FILE_TOOL_TIMEOUT_S = 115
SEARCH_SESSION = web.AppKey("search_session", ClientSession)
GMAIL_CLIENT = web.AppKey("gmail_client", GmailClient)


async def _search_session(app):
    async with ClientSession(timeout=SEARCH_TIMEOUT) as session:
        app[SEARCH_SESSION] = session
        yield


def create_file_actions(config):
    if "files" not in config.enabled_modules:
        return None

    async def summarize(messages):
        with stage_timer("file_summary_model", model=config.openclaw_notes_agent):
            async with aclosing(
                create_chat_client(config).chat_stream(messages, notes=True)
            ) as stream:
                async for chunk in stream:
                    yield chunk

    return FileActions(config.file_export_dir, summarize)


def create_tool_app(config, music=None, *, files=None, show_file=None):
    enabled = frozenset(config.openclaw_tool_modules)
    if files is None:
        files = create_file_actions(config)
    player = (
        (music if music is not None else YandexMusicPlayer(config))
        if "music" in enabled
        else None
    )

    @web.middleware
    async def authorize(request, handler):
        expected = f"Bearer {config.clawsona_tools_token}".encode()
        if not config.clawsona_tools_token or not secrets.compare_digest(
            request.headers.get("Authorization", "").encode(), expected
        ):
            raise web.HTTPUnauthorized()
        try:
            return await handler(request)
        except web.HTTPException:
            raise
        except Exception as exc:
            # SDK exceptions can include account URLs. Keep credentials out of responses.
            message = str(exc)
            for secret in (
                config.yandex_music_token,
                getattr(player, "_token", ""),
                config.deepseek_api_key,
                config.clawsona_tools_token,
            ):
                if secret:
                    message = message.replace(secret, "[redacted]")
            return web.json_response({"error": message[:300]}, status=400)

    app = web.Application(middlewares=[authorize], client_max_size=160 * 1024)
    if "search" in enabled:
        app.cleanup_ctx.append(_search_session)
    if "gmail" in enabled:

        async def gmail_client(app):
            async with ClientSession(timeout=GMAIL_TIMEOUT) as session:
                app[GMAIL_CLIENT] = GmailClient(session, config.gmail_credentials_file)
                yield

        app.cleanup_ctx.append(gmail_client)

    async def confirm_draft(request):
        draft = request.headers.get("X-ClawSona-Draft", "")
        if not await draft_approved(draft):
            raise web.HTTPConflict(text="Реплика не подтверждена")
        return web.Response(status=204)

    async def execute(request):
        operation = request.match_info["operation"]
        if operation not in enabled:
            raise web.HTTPNotFound()
        draft = request.headers.get("X-ClawSona-Draft")
        if draft is not None and not await draft_approved(draft):
            raise web.HTTPConflict(text="Реплика не подтверждена")
        tool_call = correlation_id(request.headers.get("X-ClawSona-Tool-Call"))
        gateway_run = correlation_id(request.headers.get("X-ClawSona-Gateway-Run"))
        trace = {"tool_call": tool_call or uuid.uuid4().hex[:8]}
        if gateway_run is not None:
            trace["gateway_run"] = gateway_run
        with (
            timing_context(**trace),
            stage_timer("tool", operation=operation) as metrics,
        ):
            response = await execute_tool(request, operation, metrics)
            metrics["http_status"] = response.status
            if response.status >= 400:
                metrics["status"] = "error"
            return response

    async def execute_tool(request, operation, metrics):
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Ожидается объект параметров")
        if operation == "files":
            command = FileCommand.model_validate(data)
            try:
                with stage_timer("file_action", action=command.action) as file_metrics:
                    async with asyncio.timeout(FILE_TOOL_TIMEOUT_S):
                        file = await files.run(command)
                    file_metrics["status"] = file.status
            except TimeoutError:
                message = (
                    "File action timed out. Check the result before retrying."
                    if command.english
                    else "Действие с файлом заняло слишком много времени. Проверьте результат перед повтором."
                )
                return web.json_response(
                    {"status": "error", "error": message}, status=504
                )
            metrics["status"] = file.status
            if file.status == "error":
                return web.json_response(
                    {"status": file.status, "error": file.voice}, status=400
                )
            result = {
                "status": file.status,
                "message": file.voice,
                "path": str(file.path) if file.path is not None else None,
                "text": file.text,
            }
            if show_file is not None and file.title:
                try:
                    show_file(file)
                except Exception as exc:
                    logger.warning("Не удалось показать файл (%s)", type(exc).__name__)
                    metrics["status"] = result["status"] = "partial"
                    result["preview_available"] = False
        elif operation == "search":
            options = {
                key: data[key] for key in ("day_offset", "time_zone") if key in data
            }
            result = await web_search(
                data.get("query", ""),
                config.deepseek_api_key,
                session=request.app[SEARCH_SESSION],
                **options,
            )
        elif operation == "gmail":
            try:
                command = GmailCommand.model_validate(data)
                with stage_timer("gmail_action", action=command.action):
                    result = await request.app[GMAIL_CLIENT].run(command)
            except ValidationError:
                return web.json_response(
                    {"error": "Проверьте параметры команды Gmail."}, status=400
                )
            except GmailError as exc:
                return web.json_response({"error": str(exc)}, status=400)
        elif operation == "music":
            options = {key: data[key] for key in ("volume", "step") if key in data}
            try:
                async with asyncio.timeout(40):
                    result = await player.command(
                        data.get("action", "status"), data.get("query", ""), **options
                    )
            except TimeoutError as exc:
                raise ValueError(
                    "Музыкальная команда не завершилась вовремя. Попробуйте ещё раз."
                ) from exc
        else:
            raise web.HTTPNotFound()
        return web.json_response(result)

    if config.vad_early_reply:
        app.router.add_post("/draft", confirm_draft)
    app.router.add_post("/{operation}", execute)

    async def cleanup(_app):
        if player is not None:
            await player.close()

    app.on_cleanup.append(cleanup)
    return app


@asynccontextmanager
async def serve_tools(config, *, files=None, show_file=None):
    if not config.openclaw_tool_modules and not config.vad_early_reply:
        yield None
        return
    if not config.clawsona_tools_token:
        raise ValueError(
            "Выполните clawsona openclaw-setup для настройки локальных инструментов"
        )
    player = (
        YandexMusicPlayer(config) if "music" in config.openclaw_tool_modules else None
    )
    runner = web.AppRunner(
        create_tool_app(config, player, files=files, show_file=show_file),
        access_log=None,
        handler_cancellation=True,
    )
    try:
        with stage_timer("startup_tools"):
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", config.clawsona_tools_port).start()
        yield player
    finally:
        await runner.cleanup()
