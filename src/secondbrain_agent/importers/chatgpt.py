"""ChatGPT export importer.

Parses ChatGPT's conversations.json export into normalized Conversation objects.
Messages are ordered by following parent pointers from current_node back to root.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from secondbrain_agent.models import Conversation, Message

SOURCE = "chatgpt"


def _unix_to_dt(ts: float | None) -> datetime:
    if ts is None:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _extract_text(content: dict) -> str:
    parts = content.get("parts", [])
    return "\n".join(p for p in parts if isinstance(p, str))


def _ordered_nodes(mapping: dict, current_node: str) -> list[dict]:
    """Walk parent pointers from current_node to root; return in root-first order."""
    path: list[dict] = []
    node_id: str | None = current_node
    seen: set[str] = set()
    while node_id and node_id not in seen:
        seen.add(node_id)
        node = mapping.get(node_id)
        if node is None:
            break
        path.append(node)
        node_id = node.get("parent")
    path.reverse()
    return path


def parse_conversation(raw: dict) -> Conversation:
    mapping = raw.get("mapping", {})
    current_node = raw.get("current_node", "")
    nodes = _ordered_nodes(mapping, current_node)

    messages: list[Message] = []
    for node in nodes:
        msg = node.get("message")
        if not msg:
            continue
        role = msg.get("author", {}).get("role", "")
        if role not in ("user", "assistant"):
            continue
        text = _extract_text(msg.get("content") or {})
        if not text:
            continue
        messages.append(Message(
            role=role,
            content=text,
            created_at=_unix_to_dt(msg.get("create_time")),
        ))

    return Conversation(
        source=SOURCE,
        source_id=raw["id"],
        title=raw.get("title") or "Untitled",
        created_at=_unix_to_dt(raw.get("create_time")),
        messages=messages,
    )


def parse_export(path: Path) -> list[Conversation]:
    """Parse a ChatGPT conversations.json export file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [parse_conversation(raw) for raw in data]
