import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from clawsona.config import Settings
from clawsona.deepseek_chat import DeepSeekChat, needs_openclaw
from clawsona.openclaw_client import OpenClawClient
from clawsona.orchestrator import Orchestrator
from clawsona.prompts import VOICE_INPUT_INSTRUCTIONS


@pytest.mark.parametrize(
    "text",
    [
        "Какая завтра погода в Москве?",
        "Проверь в интернете адрес музея.",
        "Сохрани заметку.",
        "Оставь список на рабочем столе.",
        "Включи следующий трек.",
        "Прочитай новые письма.",
        "Сколько токенов осталось?",
        "Find the latest news.",
        "Open the file.",
        "Play the next song.",
    ],
)
def test_tool_requests_and_short_confirmations_use_the_gateway(text):
    assert needs_openclaw(text, [])
    assert needs_openclaw("Да.", [{"role": "assistant", "content": text}])
    assert not needs_openclaw("Покажи пример.", [])
    assert not needs_openclaw("Да.", [{"role": "assistant", "content": "Продолжим?"}])


async def test_direct_voice_sse_hands_only_new_turns_to_the_gateway(monkeypatch):
    direct, gateway = [], []

    async def stream(request):
        body = await request.json()
        if request.path == "/direct":
            assert request.headers["Authorization"] == "Bearer provider-test"
            direct.append(body)
            answer = "Давай продолжим." if len(direct) == 1 else "Ещё один пример."
        else:
            assert request.headers["Authorization"] == "Bearer gateway-test"
            gateway.append(body)
            answer = "Уточни, что записать." if len(gateway) == 1 else "Урок, понял."
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for text in (answer[:3], answer[3:]):
            data = {"choices": [{"delta": {"content": text}}]}
            await response.write(f"data: {json.dumps(data)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/direct", stream)
    app.router.add_post("/v1/chat/completions", stream)
    async with TestServer(app) as server:
        monkeypatch.setattr(DeepSeekChat, "endpoint", str(server.make_url("/direct")))
        config = Settings(
            _env_file=None,
            deepseek_direct_chat=True,
            deepseek_api_key="provider-test",
            barge_in_enabled=False,
            clawsona_modules=("search", "files"),
        )
        client = OpenClawClient(str(server.make_url("/v1")), "gateway-test")
        tts = MagicMock(speak=AsyncMock())
        orch = Orchestrator(config, MagicMock(), None, None, None, client, tts)
        try:
            for text in (
                "Покажи пример.",
                "Да.",
                "Сохрани заметку.",
                "Это про урок.",
                "Привет.",
            ):
                await orch._think_and_speak(text)
        finally:
            await orch._direct.close()

    assert len(direct) == 3 and len(gateway) == 2
    assert direct[0]["model"] == "deepseek-flash"
    assert direct[0]["stream"] and direct[0]["thinking"] == {"type": "disabled"}
    assert direct[0]["max_tokens"] == config.llm_max_tokens
    assert "tools" not in direct[0] and "user" not in direct[0]
    assert "clawsona_files" not in direct[0]["messages"][0]["content"]
    assert direct[0]["messages"][1]["content"] == VOICE_INPUT_INSTRUCTIONS
    assert direct[1]["messages"][-2]["content"] == "Давай продолжим."
    assert gateway[0]["user"] == gateway[1]["user"]
    assert gateway[0]["messages"][2:] == orch._conversation_history[:5]
    assert gateway[1]["messages"][2:] == [orch._conversation_history[6]]
    assert direct[2]["messages"][-2]["content"] == "Урок, понял."
    assert tts.speak.await_count == 5
