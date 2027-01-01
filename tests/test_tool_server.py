import asyncio
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from clawsona.config import Settings
from clawsona.display import DisplayState
from clawsona.file_actions import FileActions
from clawsona.openclaw_client import OpenClawClient
from clawsona.tool_server import create_tool_app, serve_tools


@pytest.mark.parametrize("confirm", [False, True])
async def test_draft_blocks_file_action_until_confirmed(mocker, tmp_path, confirm):
    config = Settings(
        _env_file=None,
        clawsona_modules=("files",),
        clawsona_tools_token="test",
        vad_early_reply=True,
    )
    client = OpenClawClient("http://127.0.0.1:1/v1", "test")
    draft = client.new_draft()
    target = tmp_path / "test.txt"
    files = FileActions(tmp_path)
    reached = asyncio.Event()
    from clawsona import tool_server

    original = tool_server.draft_approved

    async def wait_for_approval(session_id):
        reached.set()
        return await original(session_id)

    mocker.patch.object(tool_server, "draft_approved", wait_for_approval)
    async with (
        TestServer(create_tool_app(config, files=files)) as server,
        aiohttp.ClientSession() as session,
    ):
        headers = {"Authorization": "Bearer test", "X-ClawSona-Draft": draft.id}
        request = asyncio.create_task(
            session.post(
                server.make_url("/files"),
                headers=headers,
                json={
                    "action": "create",
                    "destination": str(tmp_path),
                    "target": "test.txt",
                    "content": "test",
                },
            )
        )
        try:
            await asyncio.wait_for(reached.wait(), 1)
            assert not target.exists()
            if confirm:
                draft.confirm()
            else:
                draft.discard()
            async with await request as response:
                if not confirm:
                    assert response.status == 409
                    assert not target.exists()
                else:
                    assert response.status == 200
                    assert target.read_text() == "test"
        finally:
            draft.discard()
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)


async def test_selected_tools_block_disabled_routes(mocker):
    config = Settings(
        _env_file=None,
        clawsona_modules=("search",),
        music_enabled=True,
        clawsona_tools_token="test",
    )
    search = mocker.patch(
        "clawsona.tool_server.web_search", new=AsyncMock(return_value={"results": []})
    )
    player = mocker.patch("clawsona.tool_server.YandexMusicPlayer")
    async with (
        TestServer(create_tool_app(config)) as server,
        aiohttp.ClientSession() as session,
    ):
        for route in ("/music", "/weather", "/files", "/gmail"):
            async with session.post(
                server.make_url(route),
                headers={"Authorization": "Bearer test"},
                json={},
            ) as response:
                assert response.status == 404
        async with session.post(
            server.make_url("/search"),
            headers={"Authorization": "Bearer test"},
            json={
                "query": "погода в Крымске",
                "day_offset": 0,
                "time_zone": "Europe/Moscow",
            },
        ) as response:
            assert await response.json() == {"results": []}
        async with session.post(
            server.make_url("/search"),
            headers={"Authorization": "Bearer test"},
            json={"query": "погода в Тбилиси"},
        ) as response:
            assert response.status == 200
        first, second = search.await_args_list
        search_session = first.kwargs["session"]
        assert first.args == ("погода в Крымске", config.deepseek_api_key)
        assert first.kwargs["day_offset"] == 0
        assert first.kwargs["time_zone"] == "Europe/Moscow"
        assert second.kwargs["session"] is search_session
        assert not search_session.closed
    assert search_session.closed
    player.assert_not_called()


async def test_no_tool_server_is_started_when_all_its_modules_are_off(mocker):
    runner = mocker.patch("clawsona.tool_server.web.AppRunner")
    config = Settings(_env_file=None, clawsona_modules=("display",))
    async with serve_tools(config) as player:
        assert player is None
    runner.assert_not_called()


@pytest.mark.parametrize("disconnect", [False, True])
async def test_timed_out_file_summary_stops_before_save(
    tmp_path, unused_tcp_port, monkeypatch, disconnect
):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def summarize(messages):
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()
        yield "# Notes"

    files = FileActions(tmp_path, summarize)
    files.record_message({"role": "user", "content": "Notes from a meeting."})
    config = Settings(
        _env_file=None,
        clawsona_modules=("files",),
        clawsona_tools_token="test",
        clawsona_tools_port=unused_tcp_port,
    )
    path = tmp_path / "notes.md"
    if not disconnect:
        monkeypatch.setattr("clawsona.tool_server.FILE_TOOL_TIMEOUT_S", 0.1)
    async with serve_tools(config, files=files), aiohttp.ClientSession() as session:
        request = asyncio.create_task(
            session.post(
                f"http://127.0.0.1:{config.clawsona_tools_port}/files",
                headers={"Authorization": "Bearer test"},
                json={"action": "notes", "destination": str(path), "english": True},
            )
        )
        try:
            await asyncio.wait_for(started.wait(), 2)
            if disconnect:
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                async with await request as response:
                    assert response.status == 504
                    assert (await response.json())["status"] == "error"
            await asyncio.wait_for(cancelled.wait(), 2)
            assert not path.exists()
        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)


async def test_files_tool_executes_actions_and_updates_display(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level("INFO", logger="clawsona.timing")
    monkeypatch.setenv("HOME", str(tmp_path))
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    config = Settings(
        _env_file=None,
        clawsona_modules=("files", "display"),
        clawsona_tools_token="test",
    )
    display = DisplayState(config)
    async with (
        TestServer(create_tool_app(config, show_file=display.show_file)) as server,
        aiohttp.ClientSession() as session,
    ):

        async def call(**data):
            async with session.post(
                server.make_url("/files"),
                json=data,
                headers={
                    "Authorization": "Bearer test",
                    "X-ClawSona-Tool-Call": "demo-tool",
                    "X-ClawSona-Gateway-Run": "demo-run",
                },
            ) as response:
                return response.status, await response.json()

        status, created = await call(
            action="create",
            destination="~/Desktop",
            target="lesson.txt",
            content="Bonjour!",
        )
        path = desktop / "lesson.txt"
        assert status == 200 and created["path"] == str(path.resolve())
        assert created["status"] == "ok"
        assert path.read_text(encoding="utf-8") == "Bonjour!"
        assert display.snapshot()["file"]["title"] == path.name

        status, listing = await call(action="list", target="desktop")
        assert status == 200 and listing["text"] == path.name
        status, read = await call(action="read", target=str(path))
        assert status == 200 and read["text"] == "Bonjour!"
        status, conflict = await call(
            action="create", target=str(path), content="Changed"
        )
        assert status == 400 and "уже есть" in conflict["error"]
        assert conflict["status"] == "error"
        timings = [
            record.timing for record in caplog.records if hasattr(record, "timing")
        ]
        for stage in ("file_action", "tool"):
            failure = next(t for t in reversed(timings) if t["stage"] == stage)
            assert failure["status"] == "error"
            assert failure["tool_call"] == "demo-tool"
            assert failure["gateway_run"] == "demo-run"
        assert path.read_text(encoding="utf-8") == "Bonjour!"
        status, _ = await call(action="delete", target=str(path))
        assert status == 400 and path.is_file()


@pytest.mark.asyncio
async def test_voice_and_http_tools_share_the_same_music_player(
    mocker, unused_tcp_port
):
    config = Settings(
        _env_file=None,
        music_enabled=True,
        clawsona_tools_token="test",
        clawsona_tools_port=unused_tcp_port,
    )
    player = MagicMock(
        command=AsyncMock(return_value={"status": "paused"}), close=AsyncMock()
    )
    mocker.patch("clawsona.tool_server.YandexMusicPlayer", return_value=player)
    async with serve_tools(config) as shared:
        assert shared is player
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"http://127.0.0.1:{unused_tcp_port}/music",
                headers={"Authorization": "Bearer test"},
                json={"action": "pause"},
            ) as response:
                assert response.status == 200
                assert (await response.json())["status"] == "paused"
        player.command.assert_awaited_once_with("pause", "")
    player.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_tools_reject_unauthorized_calls_and_redact_credentials():
    config = Settings(
        _env_file=None,
        clawsona_tools_token="server-secret",
        music_enabled=True,
        yandex_music_token="yandex-secret",
    )
    player = MagicMock()
    player._token = "yandex-secret"
    player.close = AsyncMock()
    player.command = AsyncMock(side_effect=RuntimeError("yandex-secret failed"))
    async with TestServer(create_tool_app(config, player)) as server:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                server.make_url("/music"), json={"action": "play"}
            ) as response:
                assert response.status == 401
            player.command.assert_not_awaited()
            async with session.post(
                server.make_url("/music"),
                headers={"Authorization": "Bearer server-secret"},
                json={"action": "play"},
            ) as response:
                assert response.status == 400
                result = await response.json()
                assert "yandex-secret" not in str(result)
                assert "[redacted]" in result["error"]
    player.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_music_commands_reach_player_without_shell(mocker, caplog):
    caplog.set_level("INFO", logger="clawsona.timing")
    config = Settings(_env_file=None, clawsona_tools_token="test", music_enabled=True)
    player = MagicMock(
        command=AsyncMock(return_value={"status": "paused"}), close=AsyncMock()
    )
    async with TestServer(create_tool_app(config, player)) as server:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                server.make_url("/music"),
                headers={"Authorization": "Bearer test"},
                json={"action": "pause"},
            ) as response:
                assert await response.json() == {"status": "paused"}
    player.command.assert_awaited_once_with("pause", "")
    event = next(r.timing for r in caplog.records if hasattr(r, "timing"))
    assert event["stage"] == "tool"
    assert event["operation"] == "music"
    assert event["status"] == "ok"
    assert event["tool_call"]


@pytest.mark.asyncio
async def test_volume_options_are_forwarded_to_the_music_player():
    config = Settings(_env_file=None, clawsona_tools_token="test", music_enabled=True)
    player = MagicMock(
        command=AsyncMock(return_value={"volume": 75}), close=AsyncMock()
    )
    async with TestServer(create_tool_app(config, player)) as server:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                server.make_url("/music"),
                headers={"Authorization": "Bearer test"},
                json={"action": "set_volume", "volume": 75},
            ) as response:
                assert response.status == 200
    player.command.assert_awaited_once_with("set_volume", "", volume=75)


@pytest.mark.asyncio
async def test_artist_playback_reaches_shared_player():
    config = Settings(_env_file=None, clawsona_tools_token="test", music_enabled=True)
    player = MagicMock(
        command=AsyncMock(return_value={"queue_kind": "artist"}), close=AsyncMock()
    )
    async with TestServer(create_tool_app(config, player)) as server:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                server.make_url("/music"),
                headers={"Authorization": "Bearer test"},
                json={"action": "play_artist", "query": "Artist"},
            ) as response:
                assert response.status == 200
    player.command.assert_awaited_once_with("play_artist", "Artist")
