"""Obsidian tag validation and sanitization helpers."""

from __future__ import annotations

import re
from typing import Iterable

_INVALID_TAG_CHARS = re.compile(r"[^A-Za-z0-9_/-]+")
_WHITESPACE = re.compile(r"\s+")
_MULTI_DASH = re.compile(r"-{2,}")
_MULTI_SLASH = re.compile(r"/{2,}")
_VALID_TAG = re.compile(r"^[A-Za-z0-9_/-]*[A-Za-z_/-][A-Za-z0-9_/-]*$")


def sanitize_tag(tag: object) -> str:
    """Return a conservative Obsidian-safe tag without a leading #."""
    value = str(tag).strip()
    while value.startswith("#"):
        value = value[1:].strip()
    if not value:
        return ""
    value = value.lower()
    value = value.replace("\\", "/")
    value = _WHITESPACE.sub("-", value)
    value = _INVALID_TAG_CHARS.sub("-", value)
    value = _MULTI_DASH.sub("-", value)
    value = _MULTI_SLASH.sub("/", value)
    value = "/".join(part.strip("-_ ") for part in value.split("/"))
    value = value.strip("-_/ ")
    if not value:
        return ""
    if value.isdigit():
        value = f"tag-{value}"
    return value


def is_valid_tag(tag: object) -> bool:
    value = str(tag).strip()
    if value.startswith("#"):
        return False
    return bool(_VALID_TAG.fullmatch(value)) and not value.isdigit()


def sanitize_tags(tags: object) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        values: Iterable[object] = tags.split(",") if "," in tags else [tags]
    elif isinstance(tags, Iterable):
        values = tags
    else:
        values = [tags]

    result: list[str] = []
    seen: set[str] = set()
    for tag in values:
        sanitized = sanitize_tag(tag)
        if not sanitized or sanitized in seen:
            continue
        result.append(sanitized)
        seen.add(sanitized)
    return result


def invalid_tags(tags: object) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        values: Iterable[object] = tags.split(",") if "," in tags else [tags]
    elif isinstance(tags, Iterable):
        values = tags
    else:
        values = [tags]
    return [str(tag).strip() for tag in values if str(tag).strip() and not is_valid_tag(tag)]


def has_non_english_text(tag: object) -> bool:
    text = str(tag).strip()
    return any(ord(char) > 127 for char in text)
