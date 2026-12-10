import uuid
from collections.abc import AsyncIterator

import aiohttp

from clawsona.timing import correlation_id, stage_timer


class OpenClawClient:
    """One private Gateway session per conversation; only finalized agent replies."""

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
        self, messages: list[dict], *, notes=False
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
            "stream": False,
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
