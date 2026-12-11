import base64
import json
from email import policy
from email.parser import BytesParser

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from clawsona.config import Settings
from clawsona.gmail_auth import (
    COMPOSE,
    READONLY,
    load_credentials,
    login,
    save_credentials,
)
from clawsona.tool_server import create_tool_app


@pytest.fixture
async def gmail_server(tmp_path, monkeypatch):
    path = tmp_path / "gmail-auth.json"
    credentials = {
        "refresh_token": "local-refresh-token",
        "client_id": "desktop-client",
        "client_secret": "local-client-secret",
        "scopes": [READONLY, COMPOSE],
    }
    save_credentials(path, credentials)
    calls = []

    def encoded(text):
        return base64.urlsafe_b64encode(text.encode()).decode()

    payload = {
        "headers": [
            {"name": "From", "value": "Olya <olya@example.test>"},
            {"name": "Reply-To", "value": "estimates@example.test"},
            {"name": "Subject", "value": "Смета"},
            {"name": "Message-ID", "value": "<current@example.test>"},
            {"name": "References", "value": "<earlier@example.test>"},
        ],
        "mimeType": "multipart/mixed",
        "parts": [
            {
                "mimeType": "text/plain",
                "filename": "notes.txt",
                "body": {"data": encoded("attachment content")},
            },
            {
                "mimeType": "text/html",
                "body": {"data": encoded("<style>CSS</style><p>Проверь смету.</p>")},
            },
        ],
    }
    message = {
        "id": "m1",
        "threadId": "t1",
        "internalDate": "1760000000000",
        "labelIds": ["INBOX", "UNREAD"],
        "snippet": "Проверь смету.",
        "payload": payload,
    }

    async def google(request):
        calls.append((request.method, request.path))
        if request.path == "/token":
            data = await request.post()
            assert data["grant_type"] == "refresh_token"
            assert data["refresh_token"] == credentials["refresh_token"]
            return web.json_response({"access_token": "test-token", "expires_in": 3600})
        assert request.headers["Authorization"] == "Bearer test-token"
        if request.path == "/messages":
            assert request.query["q"] == "in:inbox is:unread"
            return web.json_response({"messages": [{"id": "m1", "threadId": "t1"}]})
        if request.path == "/messages/m1":
            assert request.query["format"] == "metadata"
            return web.json_response(message)
        if request.path == "/threads/t1":
            assert request.query["format"] == "full"
            return web.json_response({"messages": [message]})
        if request.path == "/drafts":
            draft = (await request.json())["message"]
            email = BytesParser(policy=policy.default).parsebytes(
                base64.urlsafe_b64decode(draft["raw"])
            )
            if "threadId" in draft:
                assert draft["threadId"] == "t1"
                assert email["To"].addresses[0].addr_spec == "estimates@example.test"
                assert email["In-Reply-To"] == "<current@example.test>"
                assert (
                    email["References"]
                    == "<earlier@example.test> <current@example.test>"
                )
            else:
                assert email["To"].addresses[0].addr_spec == "olya@example.test"
            assert email["Subject"] == "Смета"
            assert email.get_content().strip() == "Проверю к пятнице."
            return web.json_response({"id": "d1"})
        return web.json_response({"error": "private provider data"}, status=403)

    provider = web.Application()
    provider.router.add_route("*", "/{operation:.*}", google)
    config = Settings(
        _env_file=None,
        clawsona_modules=("gmail",),
        clawsona_tools_token="local-test",
        gmail_credentials_file=path,
    )
    async with TestServer(provider) as mock_google:
        monkeypatch.setattr(
            "clawsona.gmail.GMAIL_API", str(mock_google.make_url("/")).rstrip("/")
        )
        monkeypatch.setattr(
            "clawsona.gmail.TOKEN_URL", str(mock_google.make_url("/token"))
        )
        async with (
            TestServer(create_tool_app(config)) as server,
            aiohttp.ClientSession() as session,
        ):

            async def tool(data, *, authorized=True):
                headers = {"Authorization": "Bearer local-test"} if authorized else {}
                async with session.post(
                    server.make_url("/gmail"), json=data, headers=headers
                ) as response:
                    result = (
                        await response.json()
                        if response.content_type == "application/json"
                        else {}
                    )
                    return response.status, result

            yield tool, calls, path, credentials


async def test_gmail_search_read_and_drafts(gmail_server):
    tool, calls, _, _ = gmail_server
    status, result = await tool({"action": "search", "query": "in:inbox is:unread"})
    assert status == 200
    (hit,) = result["messages"]
    assert hit["subject"] == "Смета"
    assert hit["unread"] is True
    assert "body" not in hit

    status, result = await tool({"action": "read", "thread_id": hit["thread_id"]})
    assert status == 200
    (message,) = result["messages"]
    assert message["body"] == "Проверь смету."

    for fields in (
        {"reply_to_message_id": message["message_id"]},
        {"to": "olya@example.test", "subject": "Смета"},
    ):
        status, result = await tool(
            {"action": "draft", "body": "Проверю к пятнице.", **fields}
        )
        assert status == 200
        assert result == {"status": "draft_created", "draft_id": "d1"}

    assert [path for method, path in calls if method == "POST"] == [
        "/token",
        "/drafts",
        "/drafts",
    ]


async def test_gmail_access_and_errors(gmail_server):
    tool, calls, path, credentials = gmail_server
    assert (await tool({"action": "search"}, authorized=False))[0] == 401
    for data in (
        {"action": "send", "body": "private"},
        {"action": "read", "thread_id": "../drafts"},
    ):
        status, result = await tool(data)
        assert status == 400
        assert "private" not in result["error"]
    save_credentials(path, {**credentials, "scopes": [READONLY]})
    status, result = await tool(
        {"action": "draft", "reply_to_message_id": "m1", "body": "reply"}
    )
    assert status == 400
    assert "--drafts" in result["error"]
    assert not calls
    status, result = await tool({"action": "read", "thread_id": "private"})
    assert status == 400
    assert "private" not in result["error"]


def test_gmail_login_stores_only_authorized_scopes(tmp_path, mocker):
    flow_module = pytest.importorskip("google_auth_oauthlib.flow")
    client = tmp_path / "client.json"
    client.write_text(
        json.dumps(
            {
                "installed": {
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                }
            }
        )
    )
    flow = mocker.patch.object(flow_module.InstalledAppFlow, "from_client_config")
    auth = flow.return_value.run_local_server.return_value
    auth.granted_scopes = [READONLY]
    auth.refresh_token = "refresh-token"
    auth.to_json.return_value = json.dumps(
        {
            "refresh_token": auth.refresh_token,
            "client_id": "desktop-client",
            "client_secret": "local-client-secret",
        }
    )
    path = tmp_path / "auth" / "gmail-auth.json"

    login(path, client, drafts=False, no_browser=True, port=8765)

    assert load_credentials(path)["scopes"] == [READONLY]
    assert path.stat().st_mode & 0o777 == 0o600
    assert flow.call_args.kwargs["autogenerate_code_verifier"]
    assert flow.return_value.run_local_server.call_args.kwargs["open_browser"] is False
