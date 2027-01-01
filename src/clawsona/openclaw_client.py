import asyncio
import uuid
from collections.abc import AsyncIterator
from weakref import WeakValueDictionary

import aiohttp

from clawsona.llm_stream import stream_reply
from clawsona.timing import correlation_id, stage_timer

_drafts = WeakValueDictionary()


class DraftSession:
    """Keep a tentative turn out of the conversation until speech has ended."""

    def __init__(self, client):
        self.client = client
        self.id = f"clawsona-draft:{uuid.uuid4().hex}"
        self.ready = asyncio.Event()
        self.approved = False
        _drafts[self.id] = self

    def confirm(self):
        if self.ready.is_set():
            raise RuntimeError("Предварительный запрос уже завершён")
        self.client._session_id = self.id
        self.client._confirmed_draft = self
        self.client._pending_direct_turns = 0
        self.approved = True
        self.ready.set()

    def discard(self):
        if not self.approved:
            _drafts.pop(self.id, None)
            self.ready.set()


async def draft_approved(session_id: str) -> bool:
    draft = _drafts.get(session_id)
    if draft is None:
        return False
    await draft.ready.wait()
    return draft.approved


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
        self._confirmed_draft = None
        self._pending_direct_turns = 0

    def record_direct_turn(self):
        self._pending_direct_turns += 1

    def new_draft(self):
        return DraftSession(self)

    async def chat_stream(
        self, messages: list[dict], *, notes=False, stream=False, draft=None
    ) -> AsyncIterator[str]:
        # Gateway owns tool history. Replaying the complete local history into
        # an existing Gateway session duplicates turns and tool side effects.
        latest = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        if latest is None:
            raise ValueError("Нет реплики пользователя")
        if notes and self._notes_model is None:
            raise RuntimeError("Агент для конспектов OpenClaw не настроен")
        request_messages = [m for m in messages if m.get("role") == "system"]
        if self._pending_direct_turns and not notes:
            # Only turns that bypassed the Gateway are missing from this session.
            history = [m for m in messages if m.get("role") in ("user", "assistant")]
            request_messages.extend(history[-(2 * self._pending_direct_turns + 1) :])
        else:
            request_messages.append(latest)
        if draft is not None:
            # A fresh session has no previous messages. Supply only confirmed
            # turns, as context, without replaying prior tool calls.
            request_messages = [
                {"role": "system", "content": f"<!--{draft.id}-->"},
                *messages,
            ]
        payload = {
            "model": self._notes_model if notes else self.model,
            "user": f"clawsona-notes:{uuid.uuid4()}"
            if notes
            else (draft.id if draft is not None else self._session_id),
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
                        if not notes and draft is None:
                            self._pending_direct_turns = 0
                        if payload["stream"]:
                            async for chunk in stream_reply(
                                response, metrics, provider="OpenClaw"
                            ):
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
