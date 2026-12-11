import json
import logging
import tempfile
from pathlib import Path

READONLY = "https://www.googleapis.com/auth/gmail.readonly"
COMPOSE = "https://www.googleapis.com/auth/gmail.compose"
TOKEN_URL = "https://oauth2.googleapis.com/token"
LOGIN_COMMAND = "uv run --extra gmail clawsona gmail-login --client-secrets ПУТЬ"


class GmailError(ValueError):
    pass


def load_credentials(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise GmailError(f"Подключите Gmail. Выполните {LOGIN_COMMAND}.") from None
    if not isinstance(data, dict) or not all(
        isinstance(data.get(key), str) and data[key]
        for key in ("refresh_token", "client_id", "client_secret")
    ):
        raise GmailError(f"Обновите доступ к Gmail. Выполните {LOGIN_COMMAND}.")
    scopes = data.get("scopes")
    if not isinstance(scopes, list) or READONLY not in scopes:
        raise GmailError(f"Разрешите чтение Gmail. Выполните {LOGIN_COMMAND}.")
    return data


def save_credentials(path: Path, data: dict) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as file:
        temp_path = Path(file.name)
        try:
            json.dump(data, file)
            file.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def login(
    path: Path, client_secrets: Path, *, drafts: bool, no_browser: bool, port: int
) -> None:
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        raise GmailError(
            "Установите зависимости. Выполните uv sync --extra gmail."
        ) from None
    try:
        config = json.loads(client_secrets.expanduser().read_text(encoding="utf-8"))
        desktop = config["installed"]
        if desktop["token_uri"] != TOKEN_URL or desktop["auth_uri"] not in {
            "https://accounts.google.com/o/oauth2/auth",
            "https://accounts.google.com/o/oauth2/v2/auth",
        }:
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise GmailError(
            "Укажите JSON клиента Google OAuth типа Desktop app."
        ) from None

    scopes = [READONLY, COMPOSE] if drafts else [READONLY]
    log_threshold = logging.root.manager.disable
    # OAuth library logs can contain the consent URL and callback code.
    logging.disable(logging.CRITICAL)
    try:
        flow = InstalledAppFlow.from_client_config(
            config, scopes=scopes, autogenerate_code_verifier=True
        )
        credentials = flow.run_local_server(
            host="127.0.0.1",
            port=port,
            open_browser=not no_browser,
            prompt="consent",
            timeout_seconds=180,
            authorization_prompt_message="Откройте ссылку для входа в Google:\n{url}",
            success_message="Вход завершён. Можно закрыть эту страницу.",
        )
    except Exception:
        raise GmailError(
            "Вход в Google не завершился. Проверьте настройки OAuth и повторите вход."
        ) from None
    finally:
        logging.disable(log_threshold)
    granted = credentials.granted_scopes
    if not credentials.refresh_token or (
        granted is not None and not set(scopes).issubset(granted)
    ):
        raise GmailError("Google не выдал запрошенные разрешения. Повторите вход.")
    data = json.loads(credentials.to_json())
    data["scopes"] = scopes
    save_credentials(path, data)
