"""Names of optional ClawSona features and their OpenClaw tools."""

from typing import Literal

ModuleName = Literal["files", "music", "search", "display", "gmail"]

OPENCLAW_TOOLS: dict[ModuleName, str] = {
    "files": "clawsona_files",
    "search": "clawsona_search",
    "music": "clawsona_music",
    "gmail": "clawsona_gmail",
}
