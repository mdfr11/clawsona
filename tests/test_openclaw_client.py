import asyncio
from contextlib import aclosing

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from clawsona.openclaw_client import OpenClawClient


@pytest.mark.asyncio
async def test_gateway_session_history_reset_and_final_only_reply():
    received = []

    async def handler(request):
        received.append(await request.json())
        assert request.headers["Authorization"] == "Bearer gateway-test"
        return web.json_response(
            {"choices": [{"message": {"content": "Готовый ответ."}}]}
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    async with TestServer(app) as server:
        client = OpenClawClient(str(server.make_url("/v1")), "gateway-test")
        history = [
            {"role": "system", "content": "prompt"},
            {"role": "system", "content": "User messages are microphone transcripts."},
            {"role": "user", "content": "первый"},
        ]
        assert [part async for part in client.chat_stream(history)] == [
            "Готовый ответ."
        ]
        history += [
            {"role": "assistant", "content": "старый ответ"},
            {"role": "user", "content": "второй"},
        ]
        _ = [part async for part in client.chat_stream(history)]
        assert received[0]["user"] == received[1]["user"]
        assert received[1]["messages"] == [*history[:2], history[-1]]
        assert received[1]["stream"] is False
        client.reset_session()
        _ = [part async for part in client.chat_stream(history)]
        assert received[2]["user"] != received[1]["user"]


@pytest.mark.asyncio
async def test_gateway_errors_are_not_spoken_as_success():
    async def handler(request):
        return web.Response(status=503, text="secret from gateway")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    async with TestServer(app) as server:
        client = OpenClawClient(str(server.make_url("/v1")), "token")
        with pytest.raises(RuntimeError, match="503") as exc:
            _ = [
                p async for p in client.chat_stream([{"role": "user", "content": "hi"}])
            ]
        assert "secret" not in str(exc.value)


async def test_gateway_sse_yields_text_before_response_finishes():
    first_read = asyncio.Event()

    async def handler(request):
        assert (await request.json())["stream"] is True
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            b': keep-alive\r\n\r\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\r\n\r\n'
        )
        # A network read can break a UTF-8 character or an SSE event at any byte.
        event = (
            'data: {"choices": [\ndata: {"delta":{"content":"Привет. "}}]}\n\n'.encode()
        )
        split = event.index("П".encode()) + 1
        await response.write(event[:split])
        await response.write(event[split:])
        await asyncio.wait_for(first_read.wait(), 2)
        await response.write(
            'data: {"choices":[{"delta":{"content":"Продолжим."}}]}\n\n'.encode()
        )
        await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    async with TestServer(app) as server:
        client = OpenClawClient(str(server.make_url("/v1")), "token")
        messages = [{"role": "user", "content": "Привет"}]
        async with aclosing(client.chat_stream(messages, stream=True)) as chunks:
            assert await asyncio.wait_for(anext(chunks), 2) == "Привет. "
            first_read.set()
            assert [text async for text in chunks] == ["Продолжим."]


@pytest.mark.parametrize(
    "tail, message, has_text",
    [
        (b"", "оборвался", True),
        (b"data: [DONE]\n\n", "пустой поток", False),
        (
            b'data: {"error":{"message":"private detail"}}\n\n',
            "завершил поток с ошибкой",
            True,
        ),
        (
            b'data: {"choices":[{"delta":{"content":"Error: internal error"},"finish_reason":"stop"}]}\n\n',
            "завершил поток с ошибкой",
            True,
        ),
    ],
)
async def test_gateway_sse_does_not_yield_errors_or_treat_truncation_as_success(
    tail, message, has_text
):
    async def handler(request):
        first_event = (
            b'data: {"choices":[{"delta":{"content":"First sentence. "}}]}\n\n'
            if has_text
            else b""
        )
        return web.Response(body=first_event + tail, content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    async with TestServer(app) as server:
        client = OpenClawClient(str(server.make_url("/v1")), "token")
        messages = [{"role": "user", "content": "Hello"}]
        async with aclosing(client.chat_stream(messages, stream=True)) as chunks:
            if has_text:
                assert await anext(chunks) == "First sentence. "
            with pytest.raises(RuntimeError, match=message):
                await anext(chunks)


async def test_notes_use_a_separate_agent_and_fresh_session():
    received = []

    async def handler(request):
        received.append(await request.json())
        return web.json_response({"choices": [{"message": {"content": "Готово."}}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    async with TestServer(app) as server:
        client = OpenClawClient(
            str(server.make_url("/v1")), "token", notes_agent="clawsona-notes"
        )
        messages = [{"role": "user", "content": "Проверка"}]
        for notes in (False, True, True, False):
            assert [
                text
                async for text in client.chat_stream(
                    messages, notes=notes, stream=notes
                )
            ] == ["Готово."]
    assert [request["model"] for request in received] == [
        "openclaw/clawsona",
        "openclaw/clawsona-notes",
        "openclaw/clawsona-notes",
        "openclaw/clawsona",
    ]
    assert received[0]["user"] == received[3]["user"]
    assert len({request["user"] for request in received}) == 3
    assert all(request["stream"] is False for request in received)
