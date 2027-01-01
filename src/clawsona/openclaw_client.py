import json
import uuid
from collections.abc import AsyncIterator

import aiohttp

from clawsona.timing import correlation_id, stage_timer


class OpenClawClient:
    """Keep one private Gateway session per conversation."""

    def __init__(
        self, base_url, api_key, agent="clawsona", timeout_s=180, *, notes_agent=None
    ):
        self.base_url = base_url.rstrip("/")
        self.model = f"openclaw/{agent}"
        self._notes_model = f"openclaw/{notes_agent}" if notes_agent else None
        self._key = api_key
        self._timeout = aiohttp.ClientTimeout(total=timeout_s, connect=10)
        self.reset_session()

    def reset_session(self):
        self._session_id = f"clawsona:{uuid.uuid4()}"

    async def chat_stream(
        self, messages: list[dict], *, notes=False, stream=False
    ) -> AsyncIterator[str]:
        # Gateway owns tool history. Replaying the complete local history into
        # an existing Gateway session duplicates turns and tool side effects.
        latest = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        if latest is None:
            raise ValueError("Нет реплики пользователя")
        if notes and self._notes_model is None:
            raise RuntimeError("Агент для конспектов OpenClaw не настроен")
        request_messages = [m for m in messages if m.get("role") == "system"] + [latest]
        payload = {
            "model": self._notes_model if notes else self.model,
            "user": f"clawsona-notes:{uuid.uuid4()}" if notes else self._session_id,
            "stream": stream and not notes,
            "messages": request_messages,
        }
        try:
            with stage_timer("openclaw_request", model=payload["model"]) as metrics:
                async with aiohttp.ClientSession(timeout=self._timeout) as session:
                    async with session.post(
                        f"{self.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self._key}"},
                        json=payload,
                    ) as response:
                        metrics["http_status"] = response.status
                        if response.status != 200:
                            raise RuntimeError(
                                f"OpenClaw HTTP {response.status}. Проверьте шлюз и clawsona openclaw-setup."
                            )
                        if payload["stream"]:
                            async for chunk in self._stream_reply(response, metrics):
                                yield chunk
                            return
                        data = await response.json()
                text = data["choices"][0]["message"].get("content")
                if run_id := correlation_id(data.get("id")):
                    metrics["gateway_run"] = run_id
                if not isinstance(text, str) or not text.strip():
                    raise RuntimeError("OpenClaw не вернул окончательный текст ответа")
            yield text
        except (TimeoutError, aiohttp.ClientError) as exc:
            raise RuntimeError(
                "OpenClaw недоступен или не закончил запрос вовремя"
            ) from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Некорректный ответ OpenClaw") from exc

    @staticmethod
    async def _stream_reply(response, metrics):
        if response.content_type != "text/event-stream":
            raise RuntimeError("OpenClaw не открыл поток SSE")

        data_lines = []
        has_text = False
        async for raw_line in response.content:
            line = raw_line.rstrip(b"\r\n")
            if line.startswith(b"data:"):
                data_lines.append(line[5:].removeprefix(b" "))
            if line or not data_lines:
                continue

            data = b"\n".join(data_lines)
            data_lines.clear()
            if data == b"[DONE]":
                if not has_text:
                    raise RuntimeError("OpenClaw вернул пустой поток")
                return

            event = json.loads(data)
            if not isinstance(event, dict):
                raise ValueError("Ожидался объект SSE")
            if event.get("error") is not None:
                raise RuntimeError("OpenClaw завершил поток с ошибкой")
            if "gateway_run" not in metrics and (
                run_id := correlation_id(event.get("id"))
            ):
                metrics["gateway_run"] = run_id
            for choice in event.get("choices", []):
                delta = choice["delta"]
                if not isinstance(delta, dict):
                    raise ValueError("Ожидался объект delta")
                text = delta.get("content")
                if text is None:
                    continue
                if not isinstance(text, str):
                    raise ValueError("Ожидался текст SSE")
                # Older Gateways can report an internal failure as a text chunk.
                if (
                    text == "Error: internal error"
                    and choice.get("finish_reason") == "stop"
                ):
                    raise RuntimeError("OpenClaw завершил поток с ошибкой")
                has_text = has_text or bool(text.strip())
                if text:
                    yield text

        raise RuntimeError("Поток OpenClaw оборвался до завершения ответа")


def create_chat_client(config) -> OpenClawClient:
    if not config.openclaw_gateway_token:
        raise ValueError("Настройте OpenClaw: clawsona openclaw-setup")
    return OpenClawClient(
        config.openclaw_url,
        config.openclaw_gateway_token,
        config.openclaw_agent,
        max(config.llm_timeout_s, 180),
        notes_agent=config.openclaw_notes_agent,
    )
