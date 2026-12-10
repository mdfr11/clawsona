import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, Mock

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from clawsona.config import Settings
from clawsona.display import DisplayState, create_display_app, serve_display
from clawsona.file_actions import FileResult


async def read_state(response):
    async with asyncio.timeout(3):
        while line := await response.content.readline():
            if line.startswith(b"data: "):
                return json.loads(line.removeprefix(b"data: "))
    raise AssertionError("The display stream closed without a state")


async def test_display_uses_free_port_if_configured_port_is_occupied(capsys):
    async with TestServer(web.Application()) as occupied:
        config = Settings(_env_file=None, clawsona_display_port=occupied.port)
        async with (
            serve_display(config, DisplayState(config), AsyncMock()) as url,
            ClientSession() as session,
        ):
            assert url in capsys.readouterr().out
            async with session.get(url) as response:
                assert response.status == 200
                assert response.url.port != occupied.port
                assert "/assets/display.js" in await response.text()


async def test_display_stream_shows_voice_and_music_changes_without_private_data():
    state = DisplayState(
        Settings(
            _env_file=None,
            assistant_name="Мира",
            display_show_captions=False,
            music_enabled=True,
        )
    )
    player = MagicMock(display_track=None, is_audible=False, command=AsyncMock())
    mute = AsyncMock()
    async with TestServer(create_display_app(state, mute, player)) as server:
        async with (
            ClientSession() as session,
            session.get(server.make_url("/events")) as events,
        ):
            initial = await read_state(events)
            assert initial["phase"] == "idle"
            assert initial["name"] == "Мира"
            state.update("thinking", "Скрытая реплика")
            thinking = await read_state(events)
            assert thinking["phase"] == "thinking"
            assert thinking["caption"] == ""

            state.update("ready")
            player.is_audible = True
            player.display_track = {
                "title": "Title",
                "artist": "Artist",
                "paused": False,
            }
            playing = await read_state(events)
            assert playing["phase"] == "idle"
            assert playing["music_shortcuts"]
            assert playing["music"]["title"] == "Title"
    player.command.assert_not_awaited()


async def test_display_controls_accept_only_local_origin_and_supported_actions():
    player = MagicMock(display_track={"title": "Title"}, command=AsyncMock())
    mute = AsyncMock()
    stop_reply = Mock()
    app = create_display_app(
        DisplayState(Settings(_env_file=None, music_enabled=True)),
        mute,
        player,
        interrupt_reply=stop_reply,
    )
    async with TestServer(app) as server, ClientSession() as session:
        control = server.make_url("/control")
        origin = str(control.origin())
        async with session.get(server.make_url("/")) as response:
            assert response.status == 200
            assert "/assets/display.js" in await response.text()
            assert (
                "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
            )
        async with session.get(server.make_url("/assets/icons.svg")) as response:
            assert response.status == 200
            assert 'id="mic-off"' in await response.text()
        async with session.get(
            server.make_url("/"), headers={"Host": "other.local"}
        ) as response:
            assert response.status == 403
        async with session.post(control, json={"action": "pause"}) as response:
            assert response.status == 403
        async with session.post(control, json={"action": "interrupt"}) as response:
            assert response.status == 403
        stop_reply.assert_not_called()
        async with session.post(
            control, json={"action": "next"}, headers={"Origin": "http://other.local"}
        ) as response:
            assert response.status == 403
        player.command.assert_not_awaited()
        async with session.post(
            control, json={"action": []}, headers={"Origin": origin}
        ) as response:
            assert response.status == 400
        async with session.post(
            control,
            json={"action": "play", "query": "anything"},
            headers={"Origin": origin},
        ) as response:
            assert response.status == 400
        async with session.post(
            control, json={"action": "pause"}, headers={"Origin": origin}
        ) as response:
            assert response.status == 204
        async with session.post(
            control,
            json={"action": "microphone", "muted": True},
            headers={"Origin": origin},
        ) as response:
            assert response.status == 204
        async with session.post(
            control, json={"action": "interrupt"}, headers={"Origin": origin}
        ) as response:
            assert response.status == 204
    player.command.assert_awaited_once_with("pause")
    mute.assert_awaited_once_with(True)
    stop_reply.assert_called_once_with()


async def test_file_preview_opens_only_the_current_result(tmp_path, mocker):
    state = DisplayState(
        Settings(_env_file=None, clawsona_modules=("files", "display"))
    )
    path = tmp_path / "notes.md"
    open_file = mocker.patch("clawsona.display.open_file")
    state.show_file(FileResult("Сохранено.", "Итоги", "# Текст", path))
    app = create_display_app(state, AsyncMock())

    async with TestServer(app) as server, ClientSession() as session:
        control = server.make_url("/control")
        origin = {"Origin": str(control.origin())}
        async with session.get(server.make_url("/events")) as events:
            file = (await read_state(events))["file"]
        assert file == {
            "revision": 1,
            "title": "Итоги",
            "text": "# Текст",
            "can_open": True,
        }
        async with session.post(
            control, json={"action": "file_open", "revision": 0}, headers=origin
        ) as response:
            assert response.status == 409
        open_file.assert_not_called()
        async with session.post(
            control, json={"action": "file_open", "revision": 1}, headers=origin
        ) as response:
            assert response.status == 204
        open_file.assert_called_once_with(path)
        async with session.post(
            control, json={"action": "file_close", "revision": 1}, headers=origin
        ) as response:
            assert response.status == 204
        assert state.snapshot()["file"] is None


async def test_display_rejects_controls_for_disabled_modules(tmp_path):
    state = DisplayState(Settings(_env_file=None, clawsona_modules=("display",)))
    state.show_file(FileResult("Сохранено.", "Итоги", "# Текст", tmp_path / "notes.md"))
    player = MagicMock(display_track={"title": "Title"}, command=AsyncMock())
    app = create_display_app(state, AsyncMock(), player)
    assert state.snapshot(player)["file"] is None
    assert state.snapshot(player)["music"] is None
    async with TestServer(app) as server, ClientSession() as session:
        control = server.make_url("/control")
        for action in ("pause", "file_open"):
            async with session.post(
                control,
                headers={"Origin": str(control.origin())},
                json={"action": action, "revision": 0},
            ) as response:
                assert response.status == 400
    player.command.assert_not_awaited()
