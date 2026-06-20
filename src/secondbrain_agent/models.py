"""Normalized conversation schema shared by all importers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional


@dataclass
class Message:
    role: str
    content: str
    created_at: datetime

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        created_at = data["created_at"]
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        return cls(
            role=data["role"],
            content=data["content"],
            created_at=created_at,
        )


@dataclass
class Conversation:
    source: str
    source_id: str
    title: str
    created_at: datetime
    messages: list[Message] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "source_id": self.source_id,
            "title": self.title,
            "created_at": self.created_at.isoformat(),
            "messages": [m.to_dict() for m in self.messages],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Conversation":
        created_at = data["created_at"]
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        messages = [Message.from_dict(m) for m in data.get("messages", [])]
        return cls(
            source=data["source"],
            source_id=data["source_id"],
            title=data["title"],
            created_at=created_at,
            messages=messages,
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Conversation":
        return cls.from_dict(json.loads(text))
