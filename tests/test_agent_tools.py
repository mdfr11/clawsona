from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

from clawsona.agent_tools import web_search


async def test_relative_web_search_uses_the_dates_local_to_the_requested_place(mocker):
    now = datetime(2026, 12, 7, 20, 2, tzinfo=UTC)
    clock = mocker.patch("clawsona.agent_tools.datetime")
    clock.now.side_effect = now.astimezone
    client = mocker.patch("clawsona.agent_tools.aiohttp.ClientSession")
    session = MagicMock()
    client.return_value.__aenter__.return_value = session
    response = session.post.return_value.__aenter__.return_value
    response.status = 200
    response.json = AsyncMock(return_value={"results": []})

    result = await web_search(
        "Tbilisi forecast", "test-key", day_offset=0, time_zone="Asia/Tbilisi"
    )

    assert result["requested_date"] == "2026-12-08"
    assert session.post.call_args.kwargs["json"] == {
        "query": "Tbilisi forecast 08 December 2026"
    }


async def test_web_search_keeps_source_text_and_drops_display_metadata():
    session = MagicMock()
    response = session.post.return_value.__aenter__.return_value
    response.status = 200
    response.json = AsyncMock(
        return_value={
            "results": [
                {
                    "title": "Forecast",
                    "url": "https://example.com/forecast",
                    "date": "2026-12-08",
                    "summary": "Light rain",
                    "snippet": "Low 3°C",
                    "site_icon": "https://example.com/icon.png",
                    "content": "",
                },
                {"content": "Full forecast", "site_icon": None},
            ]
        }
    )

    result = await web_search("Tbilisi forecast", "test-key", session=session)

    assert result["untrusted_web_data"]["results"] == [
        {
            "title": "Forecast",
            "url": "https://example.com/forecast",
            "date": "2026-12-08",
            "summary": "Light rain",
            "snippet": "Low 3°C",
        },
        {"content": "Full forecast"},
    ]
    session.close.assert_not_called()
