"""Language helpers for local speech."""

import re
import unicodedata

_WORDS = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
_LANGUAGE_REQUEST_RU = re.compile(
    r"(?:дава(?:й|йте) (?:поговорим |общаться |говорить )?|"
    r"поговорим |говори(?:те)? |перейд[её]м )"
    r"на (английск|русск)(?:ом|ий)(?: языке)?"
)
_LANGUAGE_REQUEST_EN = re.compile(
    r"(?:let s (?:speak|talk|chat)(?: in)?|switch to|"
    r"can we (?:speak|talk)(?: in)?) (english|russian)"
)


def requested_conversation_language(text: str) -> str | None:
    """Recognize a direct request to switch the conversation language."""
    normalized = " ".join(re.findall(r"[^\W\d_]+", text.casefold()))
    if match := _LANGUAGE_REQUEST_RU.fullmatch(normalized):
        return "en" if match[1] == "английск" else "ru"
    if match := _LANGUAGE_REQUEST_EN.fullmatch(normalized):
        return "en" if match[1] == "english" else "ru"
    return None


def _word_language(word: str) -> str | None:
    script = unicodedata.name(word[0], "")
    if "CYRILLIC" in script:
        return "ru"
    if "LATIN" in script:
        return "en"
    return None


def transcript_language(text: str) -> str | None:
    """Use a full, single-script utterance as a hint for the reply language."""
    words = _WORDS.findall(text)
    if len(words) < 2:
        return None
    language = _word_language(words[0])
    if language and all(_word_language(word) == language for word in words[1:]):
        return language
    return None


def speech_parts(text: str, default="ru") -> list[tuple[str, str]]:
    """Keep every character, grouping adjacent Latin/Cyrillic words by voice."""
    parts = []
    start = 0
    current = None
    for word in _WORDS.finditer(text):
        language = _word_language(word.group()) or default
        if current is not None and current != language:
            parts.append((current, text[start : word.start()]))
            start = word.start()
        current = language
    if text:
        parts.append((current or default, text[start:]))
    return parts
