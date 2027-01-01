"""Bounded network tools used by the dedicated OpenClaw agent."""

from contextlib import nullcontext
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiohttp

from clawsona.timing import stage_timer

SEARCH_TIMEOUT = aiohttp.ClientTimeout(total=30)


async def web_search(
    query: str,
    api_key: str,
    *,
    day_offset: int | None = None,
    time_zone: str | None = None,
    session: aiohttp.ClientSession | None = None,
) -> dict:
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 128:
        raise ValueError("Поисковый запрос должен содержать от одного до 128 символов")
    if not api_key:
        raise ValueError("Для поиска нужен DEEPSEEK_API_KEY")
    query = query.strip()
    context = {}
    if day_offset is not None:
        if type(day_offset) is not int or not -366 <= day_offset <= 366:
            raise ValueError("Смещение даты должно быть целым числом от −366 до 366")
        zone = None
        if time_zone is not None:
            try:
                zone = ZoneInfo(time_zone)
            except (TypeError, ValueError, ZoneInfoNotFoundError):
                raise ValueError("Укажи часовой пояс в формате IANA") from None
        date = datetime.now(zone).date() + timedelta(days=day_offset)
        query = f"{query} {date:%d %B %Y}"
        if len(query) > 128:
            raise ValueError("Сократи поисковую фразу, чтобы добавить дату")
        context["requested_date"] = date.isoformat()
    async with (
        nullcontext(session)
        if session is not None
        else aiohttp.ClientSession(timeout=SEARCH_TIMEOUT)
    ) as client:
        with stage_timer("search_request"):
            async with client.post(
                "https://api.deepseek.com/v1/tools/search",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"query": query},
            ) as response:
                if response.status != 200:
                    raise RuntimeError(f"Поиск DeepSeek HTTP {response.status}")
                result = await response.json()
    # Keep every result and its factual fields. Icon URLs and empty page bodies
    # add tokens without giving the model more source material.
    if isinstance(result, dict) and isinstance(result.get("results"), list):
        for item in result["results"]:
            if isinstance(item, dict):
                item.pop("site_icon", None)
                if item.get("content") == "":
                    item.pop("content")
    return {"source": "DeepSeek Search", **context, "untrusted_web_data": result}
