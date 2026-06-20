"""Claude export importer.

Parses Claude's export JSON into normalized Conversation objects.
Messages are stored as an ordered list (chat_messages); no tree traversal needed.
Sender "human" is mapped to role "user".
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from secondbrain_agent.models import Conversation, Message

SOURCE = "claude"

_ROLE_MAP = {"human": "user", "assistant": "assistant"}


def _iso_to_dt(ts: str | None) -> datetime:
    if not ts:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    return datetime.fromisoformat(ts)


def parse_conversation(raw: dict) -> Conversation:
    messages: list[Message] = []
    for msg in raw.get("chat_messages", []):
        role = _ROLE_MAP.get(msg.get("sender", ""))
        if role is None:
            continue
        text = msg.get("text") or ""
        if not text:
            continue
        messages.append(Message(
            role=role,
            content=text,
            created_at=_iso_to_dt(msg.get("created_at")),
        ))

    return Conversation(
        source=SOURCE,
        source_id=raw["uuid"],
        title=raw.get("name") or "Untitled",
        created_at=_iso_to_dt(raw.get("created_at")),
        messages=messages,
    )


def parse_export(path: Path) -> list[Conversation]:
    """Parse a Claude export JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [parse_conversation(raw) for raw in data]
