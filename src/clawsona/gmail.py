import asyncio
import base64
import binascii
import time
from datetime import UTC, datetime, timedelta
from email.headerregistry import Address
from email.message import EmailMessage
from email.policy import SMTP
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal

from aiohttp import ClientError, ClientSession, ClientTimeout
from pydantic import BaseModel, ConfigDict, Field

from clawsona.gmail_auth import (
    COMPOSE,
    LOGIN_COMMAND,
    TOKEN_URL,
    GmailError,
    load_credentials,
    save_credentials,
)

GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me"
GMAIL_TIMEOUT = ClientTimeout(total=10)
GMAIL_ID = r"^[a-zA-Z0-9_-]{1,128}$"
REPLY_METADATA = {
    "format": "metadata",
    "metadataHeaders": ["From", "Reply-To", "Subject", "Message-ID", "References"],
}
BODY_LIMIT = 2500


class GmailCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Literal["search", "read", "draft"]
    query: str = Field(default="in:inbox", min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=8)
    thread_id: str | None = Field(default=None, pattern=GMAIL_ID)
    reply_to_message_id: str | None = Field(default=None, pattern=GMAIL_ID)
    to: str | None = Field(default=None, min_length=3, max_length=254)
    subject: str | None = Field(default=None, min_length=1, max_length=300)
    body: str | None = Field(default=None, min_length=1, max_length=10000)


def _headers(payload):
    return {item["name"].lower(): item["value"] for item in payload.get("headers", [])}


def _summary(message):
    headers = _headers(message.get("payload", {}))
    date = int(message.get("internalDate", 0))
    labels = message.get("labelIds", [])
    return {
        "message_id": message["id"],
        "thread_id": message["threadId"],
        "from": headers.get("from", "")[:320],
        "subject": headers.get("subject", "")[:320],
        "date": (
            datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=date)
        ).isoformat(),
        "unread": "UNREAD" in labels,
        "sent": "SENT" in labels,
        "snippet": message.get("snippet", "")[:480],
    }


class _TextFromHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.chunks = []
        self.hidden = set()

    def handle_starttag(self, tag, attrs):
        if tag in {"head", "script", "style"}:
            self.hidden.add(tag)
        if not self.hidden and tag in {"br", "p", "div", "li", "tr"}:
            self.chunks.append("\n")

    def handle_endtag(self, tag):
        self.hidden.discard(tag)

    def handle_data(self, data):
        if not self.hidden:
            self.chunks.append(data)


def _text_parts(part):
    if part.get("filename") or _headers(part).get(
        "content-disposition", ""
    ).lower().startswith("attachment"):
        return
    mime = part.get("mimeType")
    data = part.get("body", {}).get("data")
    if data and mime in {"text/plain", "text/html"}:
        encoded = data[:20000]
        try:
            raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        except (ValueError, binascii.Error):
            return
        charset = EmailMessage()
        charset["Content-Type"] = _headers(part).get("content-type", mime)
        try:
            content = raw.decode(
                charset.get_content_charset() or "utf-8", errors="replace"
            )
        except LookupError:
            content = raw.decode("utf-8", errors="replace")
        yield mime, content
    for child in part.get("parts", []):
        yield from _text_parts(child)


def _message_body(message):
    html = None
    for mime, content in _text_parts(message.get("payload", {})):
        if mime == "text/plain" and content.strip():
            return content.strip()[:BODY_LIMIT]
        if mime == "text/html" and html is None:
            html = content
    if html:
        parser = _TextFromHTML()
        parser.feed(html)
        content = "".join(parser.chunks).strip()
        if content:
            return content[:BODY_LIMIT]
    return message.get("snippet", "")[:BODY_LIMIT]


def _recipient(value: str, *, from_header: bool = False) -> Address:
    try:
        if from_header:
            header = EmailMessage()
            header["To"] = value
            (address,) = header["To"].addresses
            value = address.addr_spec
        address = Address(addr_spec=value)
        if not address.domain:
            raise ValueError
    except (ValueError, IndexError):
        raise GmailError("Для черновика нужен один адрес получателя.") from None
    return address


class GmailClient:
    def __init__(self, session: ClientSession, credentials_file: Path):
        self.session = session
        self.credentials_file = credentials_file
        self._lock = asyncio.Lock()
        self._token = ""
        self._valid_until = 0.0
        self._refresh_fields = None

    async def _authorize(self, *, draft: bool) -> str:
        async with self._lock:
            credentials = load_credentials(self.credentials_file)
            if draft and COMPOSE not in credentials["scopes"]:
                raise GmailError(
                    f"Разрешите создание черновиков. Выполните {LOGIN_COMMAND} --drafts."
                )
            form = {
                key: credentials[key]
                for key in ("refresh_token", "client_id", "client_secret")
            }
            if form == self._refresh_fields and time.monotonic() < self._valid_until:
                return self._token
            async with self.session.post(
                TOKEN_URL,
                data={**form, "grant_type": "refresh_token"},
                allow_redirects=False,
            ) as response:
                if response.status in (400, 401):
                    raise GmailError(
                        f"Доступ к Gmail истёк. Выполните {LOGIN_COMMAND}."
                    )
                if response.status != 200:
                    raise GmailError(
                        "Google временно не может обновить доступ к Gmail."
                    )
                data = await response.json()
            if data.get("refresh_token"):
                form["refresh_token"] = data["refresh_token"]
                if load_credentials(self.credentials_file) == credentials:
                    save_credentials(self.credentials_file, {**credentials, **form})
            self._token = data["access_token"]
            self._valid_until = time.monotonic() + max(0, int(data["expires_in"]) - 60)
            self._refresh_fields = form
            return self._token

    async def _request(self, token: str, path: str, *, params=None, draft=None) -> dict:
        options = {"params": params} if draft is None else {"json": draft}
        async with self.session.request(
            "GET" if draft is None else "POST",
            f"{GMAIL_API}/{path}",
            headers={"Authorization": f"Bearer {token}"},
            allow_redirects=False,
            **options,
        ) as response:
            if response.status == 401:
                if self._token == token:
                    self._valid_until = 0
                raise GmailError("Google отклонил запрос. Повторите команду.")
            if response.status == 403:
                raise GmailError(
                    "Gmail отклонил запрос. Проверьте доступ и включите Gmail API."
                )
            if response.status == 404:
                raise GmailError("Письмо или цепочка больше недоступны.")
            if response.status == 429:
                raise GmailError(
                    "Gmail получил слишком много запросов. Попробуйте позже."
                )
            if response.status != 200:
                raise GmailError("Gmail не выполнил запрос.")
            return await response.json()

    async def _search(self, token: str, command: GmailCommand) -> dict:
        found = await self._request(
            token,
            "messages",
            params={"q": command.query, "maxResults": str(command.limit)},
        )
        # Gmail returns IDs here. Fetch metadata for the matching messages in parallel.
        params = {"format": "metadata", "metadataHeaders": ["From", "Subject"]}
        messages = await asyncio.gather(
            *(
                self._request(token, f"messages/{message['id']}", params=params)
                for message in found.get("messages", [])
            ),
            return_exceptions=True,
        )
        for message in messages:
            if isinstance(message, BaseException):
                raise message
        return {
            "messages": [_summary(message) for message in messages],
            "more_results": bool(found.get("nextPageToken")),
        }

    async def _read(self, token: str, command: GmailCommand) -> dict:
        if not command.thread_id:
            raise GmailError("Укажите идентификатор цепочки из результатов поиска.")
        thread = await self._request(
            token, f"threads/{command.thread_id}", params={"format": "full"}
        )
        messages = thread.get("messages", [])
        return {
            "thread_id": command.thread_id,
            "message_count": len(messages),
            "messages": [
                {**_summary(message), "body": _message_body(message)}
                for message in messages[-command.limit :]
            ],
        }

    async def _draft(self, token: str, command: GmailCommand) -> dict:
        if not command.body:
            raise GmailError("Укажите текст черновика.")
        email = EmailMessage(policy=SMTP)
        message = {}
        if command.reply_to_message_id:
            if command.to or command.subject:
                raise GmailError(
                    "Для ответа возьму получателя и тему из исходного письма."
                )
            parent = await self._request(
                token, f"messages/{command.reply_to_message_id}", params=REPLY_METADATA
            )
            headers = _headers(parent["payload"])
            message_id = headers.get("message-id")
            if not message_id:
                raise GmailError(
                    "Для этого письма нельзя создать черновик в исходной цепочке."
                )
            email["To"] = _recipient(
                headers.get("reply-to") or headers.get("from", ""), from_header=True
            )
            email["Subject"] = headers.get("subject", "")
            email["In-Reply-To"] = message_id
            email["References"] = " ".join(
                value for value in (headers.get("references"), message_id) if value
            )
            message["threadId"] = parent["threadId"]
        else:
            if not command.to or not command.subject:
                raise GmailError("Укажите получателя и тему нового черновика.")
            email["To"] = _recipient(command.to)
            email["Subject"] = command.subject
        email.set_content(command.body)
        message["raw"] = base64.urlsafe_b64encode(email.as_bytes()).decode("ascii")
        try:
            saved = await self._request(token, "drafts", draft={"message": message})
            return {"status": "draft_created", "draft_id": saved["id"]}
        except (ClientError, TimeoutError):
            raise GmailError("Gmail не подтвердил сохранение черновика.") from None

    async def run(self, command: GmailCommand) -> dict:
        try:
            token = await self._authorize(draft=command.action == "draft")
            if command.action == "search":
                return await self._search(token, command)
            if command.action == "read":
                return await self._read(token, command)
            return await self._draft(token, command)
        except GmailError:
            raise
        except (ClientError, TimeoutError):
            raise GmailError(
                "Не удалось связаться с Gmail. Повторите команду."
            ) from None
        except (OSError, KeyError, TypeError, ValueError, IndexError, OverflowError):
            raise GmailError("Не удалось обработать данные Gmail.") from None
