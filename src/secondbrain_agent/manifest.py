"""Import manifest for tracking imported conversations to prevent duplicates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from secondbrain_agent.models import Conversation


@dataclass
class ManifestEntry:
    source: str
    source_id: str
    content_hash: str
    output_path: str
    imported_at: datetime

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "source_id": self.source_id,
            "content_hash": self.content_hash,
            "output_path": self.output_path,
            "imported_at": self.imported_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ManifestEntry":
        imported_at = data["imported_at"]
        if isinstance(imported_at, str):
            imported_at = datetime.fromisoformat(imported_at)
        return cls(
            source=data["source"],
            source_id=data["source_id"],
            content_hash=data["content_hash"],
            output_path=data["output_path"],
            imported_at=imported_at,
        )


def conversation_hash(conv: Conversation) -> str:
    """Compute a stable SHA-256 hash of conversation content."""
    payload = conv.to_json()
    return hashlib.sha256(payload.encode()).hexdigest()


class ImportManifest:
    """Tracks imported conversations to prevent duplicate imports."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._entries: dict[str, ManifestEntry] = {}
        if path.exists():
            self._load()

    def _key(self, source: str, source_id: str) -> str:
        return f"{source}:{source_id}"

    def _load(self) -> None:
        data = json.loads(self._path.read_text(encoding="utf-8"))
        for item in data.get("entries", []):
            entry = ManifestEntry.from_dict(item)
            self._entries[self._key(entry.source, entry.source_id)] = entry

    def save(self) -> None:
        """Persist the manifest to disk."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {"entries": [e.to_dict() for e in self._entries.values()]}
        self._path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def is_imported(self, conv: Conversation) -> bool:
        """Return True if this conversation was already imported with identical content."""
        key = self._key(conv.source, conv.source_id)
        if key not in self._entries:
            return False
        return self._entries[key].content_hash == conversation_hash(conv)

    def record(self, conv: Conversation, output_path: Path) -> ManifestEntry:
        """Record a successful import; return the new entry."""
        entry = ManifestEntry(
            source=conv.source,
            source_id=conv.source_id,
            content_hash=conversation_hash(conv),
            output_path=str(output_path),
            imported_at=datetime.now(tz=timezone.utc),
        )
        self._entries[self._key(conv.source, conv.source_id)] = entry
        return entry

    def get(self, source: str, source_id: str) -> Optional[ManifestEntry]:
        """Return the entry for a given (source, source_id), or None."""
        return self._entries.get(self._key(source, source_id))

    def all_entries(self) -> list[ManifestEntry]:
        """Return all recorded manifest entries."""
        return list(self._entries.values())
