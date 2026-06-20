"""Read unprocessed AI chat raw notes from an Obsidian vault."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from secondbrain_agent.models import Conversation, Message


_MESSAGE_RE = re.compile(r"^\*\*([^:*]+):\*\*\s*(.*)$")


@dataclass(frozen=True)
class RawChatNote:
    path: Path
    frontmatter: dict[str, Any]
    body: str
    conversation: Conversation


def split_markdown_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """Return YAML frontmatter and Markdown body from an Obsidian note."""
    if not content.startswith("---\n"):
        return {}, content

    end = content.find("\n---", 4)
    if end == -1:
        return {}, content

    raw_frontmatter = content[4:end]
    body_start = end + len("\n---")
    if content.startswith("\n", body_start):
        body_start += 1

    data = yaml.safe_load(raw_frontmatter) or {}
    if not isinstance(data, dict):
        data = {}
    return data, content[body_start:]


def is_unprocessed_raw_chat(frontmatter: dict[str, Any]) -> bool:
    """Return true for raw AI chat notes waiting for processing."""
    status = str(frontmatter.get("status", "")).strip().lower()
    note_type = str(frontmatter.get("type", "ai-chat-raw")).strip().lower()
    return status == "unprocessed" and note_type == "ai-chat-raw"


def read_raw_chat_note(path: Path) -> RawChatNote:
    """Parse a Markdown raw chat note into a normalized Conversation."""
    content = path.read_text(encoding="utf-8")
    frontmatter, body = split_markdown_frontmatter(content)
    return RawChatNote(
        path=path,
        frontmatter=frontmatter,
        body=body,
        conversation=raw_note_to_conversation(path, frontmatter, body),
    )


def find_unprocessed_raw_chat_notes(raw_notes_dir: Path, limit: int | None = None) -> list[RawChatNote]:
    """Find unprocessed raw AI chat notes recursively under raw_notes_dir."""
    if not raw_notes_dir.exists():
        return []

    notes: list[RawChatNote] = []
    for path in sorted(raw_notes_dir.rglob("*.md")):
        frontmatter, body = split_markdown_frontmatter(path.read_text(encoding="utf-8"))
        if not is_unprocessed_raw_chat(frontmatter):
            continue
        notes.append(
            RawChatNote(
                path=path,
                frontmatter=frontmatter,
                body=body,
                conversation=raw_note_to_conversation(path, frontmatter, body),
            )
        )
        if limit is not None and len(notes) >= limit:
            break
    return notes


def raw_note_to_conversation(path: Path, frontmatter: dict[str, Any], body: str) -> Conversation:
    """Convert a raw Markdown chat note into the normalized Conversation schema."""
    title = str(frontmatter.get("title") or _heading_title(body) or path.stem)
    created_at = _parse_datetime(
        frontmatter.get("created")
        or frontmatter.get("created_at")
        or frontmatter.get("imported_at")
    )
    if created_at is None:
        created_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)

    return Conversation(
        source=str(frontmatter.get("source") or frontmatter.get("source_platform") or "unknown"),
        source_id=str(frontmatter.get("source_id") or path.stem),
        title=title,
        created_at=created_at,
        messages=_parse_messages(body, created_at),
    )


def _heading_title(body: str) -> str | None:
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)

    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(f"{text}T00:00:00+00:00")
        except ValueError:
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _parse_messages(body: str, created_at: datetime) -> list[Message]:
    body = _strip_title_heading(body)
    messages: list[Message] = []
    current_role: str | None = None
    current_lines: list[str] = []

    for line in body.splitlines():
        match = _MESSAGE_RE.match(line)
        if match:
            if current_role is not None:
                messages.append(
                    Message(
                        role=current_role,
                        content="\n".join(current_lines).strip(),
                        created_at=created_at,
                    )
                )
            current_role = match.group(1).strip().lower()
            current_lines = [match.group(2).strip()]
            continue
        current_lines.append(line)

    if current_role is not None:
        messages.append(
            Message(
                role=current_role,
                content="\n".join(current_lines).strip(),
                created_at=created_at,
            )
        )

    if messages:
        return messages

    text = body.strip()
    return [Message(role="user", content=text, created_at=created_at)] if text else []


def _strip_title_heading(body: str) -> str:
    lines = body.splitlines()
    if lines and lines[0].startswith("# "):
        return "\n".join(lines[1:]).lstrip()
    return body
