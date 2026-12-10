"""Bounded network tools used by the dedicated OpenClaw agent."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiohttp

from clawsona.timing import stage_timer


async def web_search(
    query: str,
    api_key: str,
    *,
    day_offset: int | None = None,
    time_zone: str | None = None,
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
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=30)
    ) as session:
        with stage_timer("search_request"):
            async with session.post(
                "https://api.deepseek.com/v1/tools/search",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"query": query},
            ) as response:
                if response.status != 200:
                    raise RuntimeError(f"Поиск DeepSeek HTTP {response.status}")
                result = await response.json()
    return {"source": "DeepSeek Search", **context, "untrusted_web_data": result}
