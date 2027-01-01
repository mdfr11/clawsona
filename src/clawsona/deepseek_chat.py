import re
from collections.abc import AsyncIterator
from contextlib import aclosing

import aiohttp

from clawsona.llm_stream import stream_reply
from clawsona.timing import stage_timer

# These are signals for handing control to the agent, not a list of replies.
# Also inspect the preceding turn so a short confirmation can complete a request.
_EXTERNAL = re.compile(
    r"\b(?:интернет|онлайн|поиск|поищ|найди|найти|гугл|сайт|погод|прогноз|"
    r"новост|актуальн|свежи|последни[ей]|сегодня|завтра|сейчас|расписани|"
    r"курс\s+валют|цен[ауы]|стоимост|сколько\s+стоит|адрес|билет|ссылк|"
    r"файл|папк|документ|рабоч(?:ем|ий)\s+стол|заметк|конспект|черновик|"
    r"письм|почт|входящ|плеер|музык|песн|трек|плейлист|громкост|"
    r"сесси|статус|токен|модел[ьи]|лимит|который\s+час|сколько\s+времени|день\s+недели|"
    r"search|browse|internet|online|website|weather|forecast|news|latest|current|"
    r"today|tomorrow|schedule|price|address|file|folder|desktop|document|note|"
    r"email|mail|gmail|inbox|draft|music|song|track|playlist|volume|session|"
    r"status|tokens?|model|usage|time|date)\w*|\b(?:в\s+сети|look\s+up)\b",
    re.IGNORECASE,
)
_ACTION = re.compile(
    r"\b(?:сохран|откро|откры|покаж\w*\s+на\s+экран|запиш|запис|созда|"
    r"удал|перемест|переимен|отправ|перешл|включ|выключ|переключ|"
    r"добавь|запуст|скачай|поставь|напомн|сообщи|перенес|"
    r"save|open|send|forward|delete|rename|download|export|play|pause|resume|"
    r"skip|mute|unmute|turn\s+(?:on|off)|remind|schedule|find|check)\w*",
    re.IGNORECASE,
)


def needs_openclaw(text: str, history: list[dict]) -> bool:
    """Keep possible actions and their follow-ups on the agent's tool path."""
    for message in (text, *(m["content"] for m in history[-2:])):
        if _EXTERNAL.search(message) or _ACTION.search(message):
            return True
    return False


class DeepSeekChat:
    """Stream plain dialogue through a connection shared by consecutive turns."""

    model = "deepseek-flash"
    endpoint = "https://api.deepseek.com/chat/completions"

    def __init__(self, config):
        if not config.deepseek_api_key:
            raise ValueError("Для прямого диалога нужен DEEPSEEK_API_KEY")
        self._key = config.deepseek_api_key
        self._max_tokens = config.llm_max_tokens
        self._fast = config.deepseek_fast_chat
        self._timeout = aiohttp.ClientTimeout(total=config.llm_timeout_s, connect=10)
        self._session = None

    async def close(self):
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def chat_stream(self, messages: list[dict]) -> AsyncIterator[str]:
        if self._session is None:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self._max_tokens,
            "stream": True,
        }
        if self._fast:
            payload["thinking"] = {"type": "disabled"}
        try:
            with stage_timer("deepseek_request", model=self.model) as metrics:
                async with self._session.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self._key}"},
                    json=payload,
                    allow_redirects=False,
                ) as response:
                    metrics["http_status"] = response.status
                    if response.status != 200:
                        raise RuntimeError(f"DeepSeek HTTP {response.status}")
                    async with aclosing(
                        stream_reply(response, metrics, provider="DeepSeek")
                    ) as chunks:
                        async for text in chunks:
                            yield text
        except (TimeoutError, aiohttp.ClientError) as exc:
            raise RuntimeError("DeepSeek недоступен или не ответил вовремя") from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Некорректный ответ DeepSeek") from exc
