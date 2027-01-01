import json
from collections.abc import AsyncIterator

from clawsona.timing import correlation_id


async def stream_reply(response, metrics, *, provider: str) -> AsyncIterator[str]:
    """Read Chat Completions SSE events, including multiline events and usage."""
    if response.content_type != "text/event-stream":
        raise RuntimeError(f"{provider} не открыл поток SSE")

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
                raise RuntimeError(f"{provider} вернул пустой поток")
            return

        event = json.loads(data)
        if not isinstance(event, dict):
            raise ValueError("Ожидался объект SSE")
        if event.get("error") is not None:
            raise RuntimeError(f"{provider} завершил поток с ошибкой")
        if run_id := correlation_id(event.get("id")):
            field = "gateway_run" if provider == "OpenClaw" else "request_id"
            metrics.setdefault(field, run_id)
        usage = event.get("usage")
        if isinstance(usage, dict):
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "prompt_cache_hit_tokens",
            ):
                if isinstance(usage.get(key), int):
                    metrics[key] = usage[key]
        for choice in event.get("choices", []):
            delta = choice["delta"]
            if not isinstance(delta, dict):
                raise ValueError("Ожидался объект delta")
            if reason := choice.get("finish_reason"):
                metrics["finish_reason"] = reason
            if provider == "DeepSeek" and reason in {
                "content_filter",
                "insufficient_system_resource",
                "tool_calls",
            }:
                raise RuntimeError(f"{provider} завершил поток с ошибкой")
            text = delta.get("content")
            if text is None:
                continue
            if not isinstance(text, str):
                raise ValueError("Ожидался текст SSE")
            # Older Gateways can report an internal failure as a text chunk.
            if text == "Error: internal error" and reason == "stop":
                raise RuntimeError(f"{provider} завершил поток с ошибкой")
            has_text = has_text or bool(text.strip())
            if text:
                yield text

    raise RuntimeError(f"Поток {provider} оборвался до завершения ответа")
