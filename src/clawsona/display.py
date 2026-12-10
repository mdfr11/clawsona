"""Loopback display for the live voice assistant."""

import asyncio
import errno
import json
import logging
import subprocess
from contextlib import asynccontextmanager
from importlib.resources import files

from aiohttp import web

from clawsona.file_actions import FileActionError, FileResult, open_file
from clawsona.music import MUSIC_ART_HOSTS

logger = logging.getLogger(__name__)
_ASSETS = {
    "index.html": "text/html",
    "display.css": "text/css",
    "display.js": "text/javascript",
    "mark.svg": "image/svg+xml",
    "icons.svg": "image/svg+xml",
}
_MUSIC_ACTIONS = {"pause", "resume", "next"}
_IMAGE_SOURCES = " ".join(f"https://{host}" for host in MUSIC_ART_HOSTS)


class DisplayState:
    def __init__(self, config):
        self._config = config
        self.modules = config.enabled_modules
        self.phase = "idle"
        self.caption = ""
        self.muted = False
        self.file_result: FileResult | None = None
        self.file_revision = 0

    def show_file(self, result: FileResult) -> None:
        if "files" in self.modules:
            self.file_revision += 1
            self.file_result = result

    def clear_file(self) -> None:
        self.file_result = None

    def update(self, phase: str, caption: str = "") -> None:
        self.phase = phase
        self.caption = (
            (caption if len(caption) <= 320 else caption[:319].rstrip() + "…")
            if self._config.display_show_captions
            else ""
        )

    def snapshot(self, music=None) -> dict:
        if "music" not in self.modules:
            music = None
        audible = music is not None and music.is_audible
        phase = self.phase
        if self.muted and phase in {"idle", "ready", "listening", "transcribing"}:
            phase = "muted"
        elif audible and phase == "ready" and self._config.music_follow_up != "all":
            phase = "idle"
        file = self.file_result
        return {
            "phase": phase,
            "caption": self.caption if phase == self.phase else "",
            "muted": self.muted,
            "name": self._config.assistant_name,
            "language": self._config.display_language,
            "activation": self._config.activation,
            "music": music.display_track if music is not None else None,
            "music_shortcuts": audible and self._config.music_follow_up == "commands",
            "file": {
                "revision": self.file_revision,
                "title": file.title,
                "text": file.text,
                "can_open": file.path is not None,
            }
            if file is not None
            else None,
        }


def create_display_app(
    display, set_microphone_muted, music=None, *, interrupt_reply=None
):
    if "music" not in display.modules:
        music = None
    assets = files("clawsona").joinpath("display_assets")
    closing = asyncio.Event()

    @web.middleware
    async def local_only(request, handler):
        # A browser must use the loopback address, even if a different DNS name
        # resolves to the same IP.
        port = request.transport.get_extra_info("sockname")[1]
        if request.host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            raise web.HTTPForbidden()
        return await handler(request)

    async def secure_headers(_request, response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; "
            f"img-src 'self' {_IMAGE_SOURCES}; base-uri 'none'; form-action 'none'"
        )

    async def serve_asset(request):
        name = request.match_info.get("name", "index.html")
        if name not in _ASSETS:
            raise web.HTTPNotFound()
        return web.Response(
            body=assets.joinpath(name).read_bytes(), content_type=_ASSETS[name]
        )

    async def events(request):
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream; charset=utf-8"}
        )
        await response.prepare(request)
        loop = asyncio.get_running_loop()
        previous = None
        last_sent = loop.time()
        try:
            await response.write(b"retry: 1000\n\n")
            while not closing.is_set():
                snapshot = display.snapshot(music)
                now = loop.time()
                if snapshot != previous:
                    payload = json.dumps(
                        snapshot, ensure_ascii=False, separators=(",", ":")
                    )
                    await response.write(f"data: {payload}\n\n".encode())
                    last_sent, previous = now, snapshot
                elif now - last_sent >= 15:
                    await response.write(b": heartbeat\n\n")
                    last_sent = now
                # Sample the cached playback state without asking mpv or Yandex.
                await asyncio.sleep(0.15)
        except ConnectionError:
            pass
        return response

    async def control(request):
        if request.headers.get("Origin") != f"http://{request.host}":
            raise web.HTTPForbidden()
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        try:
            data = await request.json()
        except (ValueError, UnicodeError) as exc:
            raise web.HTTPBadRequest() from exc
        if not isinstance(data, dict):
            raise web.HTTPBadRequest()
        action = data.get("action")
        if not isinstance(action, str):
            raise web.HTTPBadRequest()
        if action == "microphone" and type(data.get("muted")) is bool:
            await set_microphone_muted(data["muted"])
        elif action == "interrupt" and interrupt_reply is not None:
            interrupt_reply()
        elif action in {"file_open", "file_close"} and "files" in display.modules:
            file = display.file_result
            revision = data.get("revision")
            if (
                file is None
                or type(revision) is not int
                or revision != display.file_revision
            ):
                raise web.HTTPConflict()
            if action == "file_close":
                display.clear_file()
            elif file.path is None:
                raise web.HTTPBadRequest()
            else:
                try:
                    await asyncio.to_thread(open_file, file.path)
                except (FileActionError, OSError, subprocess.SubprocessError):
                    return web.json_response({"error": "action_failed"}, status=409)
        elif (
            action in _MUSIC_ACTIONS
            and music is not None
            and music.display_track is not None
        ):
            try:
                async with asyncio.timeout(40):
                    await music.command(action)
            except Exception:
                # Provider/IPC errors can contain private URLs. Do not send them to the screen.
                logger.warning("Команда плеера с экрана не выполнена: %s", action)
                return web.json_response({"error": "action_failed"}, status=409)
        else:
            raise web.HTTPBadRequest()
        return web.Response(status=204)

    async def stop_events(_app):
        closing.set()

    app = web.Application(middlewares=[local_only], client_max_size=1024)
    app.on_response_prepare.append(secure_headers)
    app.on_shutdown.append(stop_events)
    app.router.add_get("/", serve_asset)
    app.router.add_get("/assets/{name}", serve_asset)
    app.router.add_get("/events", events, allow_head=False)
    app.router.add_post("/control", control)
    return app


@asynccontextmanager
async def serve_display(
    config, display, set_microphone_muted, music=None, *, interrupt_reply=None
):
    runner = web.AppRunner(
        create_display_app(
            display, set_microphone_muted, music, interrupt_reply=interrupt_reply
        ),
        access_log=None,
        shutdown_timeout=2,
    )
    try:
        await runner.setup()
        preferred_port = config.clawsona_display_port
        site = web.TCPSite(runner, "127.0.0.1", preferred_port)
        try:
            await site.start()
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            if site in runner.sites:
                await site.stop()
            await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]
        if port != preferred_port:
            logger.warning(
                "Порт экрана %d занят. Использую порт %d.", preferred_port, port
            )
        url = f"http://127.0.0.1:{port}/"
        print(f"Экран ClawSona: {url}", flush=True)
        yield url
    finally:
        await runner.cleanup()
