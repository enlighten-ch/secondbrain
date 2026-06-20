"""Hermes-style persistent memory file manager.

Manages MEMORY.md, USER.md, and SKILLS.md files under a configured _Agent
directory.  Entries are only written when they are durable, generalizable, and
free of sensitive information.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from secondbrain_agent.privacy import PrivacyFilter

# ---------------------------------------------------------------------------
# Default file templates
# ---------------------------------------------------------------------------

_MEMORY_TEMPLATE = """\
# Agent Memory

This file stores durable, generalizable insights discovered during Second Brain
processing.  Entries are only added when they are broadly applicable and free of
sensitive personal information.

## Key Insights

<!-- entries -->
"""

_USER_TEMPLATE = """\
# User Profile

This file stores generalizable information about the user's context, goals, and
preferences that can inform future processing runs.

## Role and Context

<!-- entries -->
"""

_SKILLS_TEMPLATE = """\
# Agent Skills

This file documents repeatable workflows and procedures discovered during
processing.  Each entry should be broadly applicable, not specific to a single
conversation.

## Documented Skills

<!-- entries -->
"""

_TEMPLATES: dict[str, str] = {
    "MEMORY.md": _MEMORY_TEMPLATE,
    "USER.md": _USER_TEMPLATE,
    "SKILLS.md": _SKILLS_TEMPLATE,
}

_ENTRY_MARKER = "<!-- entries -->"
_MIN_WORDS = 4
_MIN_CHARS = 20

# Matches bullet entries written by this manager: "- [ISO] text"
_ENTRY_RE = re.compile(r"^\s*-\s*\[[\d\-T:.+Z]+\]\s+(.+)$", re.MULTILINE)


# ---------------------------------------------------------------------------
# Public data type
# ---------------------------------------------------------------------------


@dataclass
class MemoryEntry:
    """A single memory entry with its creation timestamp."""

    text: str
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(tz=timezone.utc).isoformat()

    def format(self) -> str:
        return f"- [{self.created_at}] {self.text}"


# ---------------------------------------------------------------------------
# MemoryManager
# ---------------------------------------------------------------------------


class MemoryManager:
    """Creates and updates Hermes-style memory files conservatively.

    Conservative rules:
    - Entry must be at least ``_MIN_CHARS`` characters and ``_MIN_WORDS`` words.
    - Entry must not contain secrets or sensitive patterns detected by
      :class:`PrivacyFilter`.
    """

    def __init__(
        self,
        agent_dir: Path,
        privacy_filter: PrivacyFilter | None = None,
    ) -> None:
        self._dir = agent_dir
        self._privacy = privacy_filter or PrivacyFilter()

    # ------------------------------------------------------------------
    # File bootstrap
    # ------------------------------------------------------------------

    def ensure_files(self) -> list[Path]:
        """Create MEMORY.md, USER.md, and SKILLS.md if they do not exist.

        Returns the list of paths that were actually created (empty if all
        already existed).
        """
        self._dir.mkdir(parents=True, exist_ok=True)
        created: list[Path] = []
        for filename, template in _TEMPLATES.items():
            path = self._dir / filename
            if not path.exists():
                path.write_text(template, encoding="utf-8")
                created.append(path)
        return created

    # ------------------------------------------------------------------
    # Public entry writers
    # ------------------------------------------------------------------

    def add_memory(self, text: str) -> bool:
        """Append *text* to MEMORY.md if it passes conservative filters.

        Returns ``True`` when the entry was written, ``False`` when rejected.
        """
        return self._write_entry("MEMORY.md", text)

    def update_user_info(self, text: str) -> bool:
        """Append *text* to USER.md if it passes conservative filters."""
        return self._write_entry("USER.md", text)

    def add_skill(self, text: str) -> bool:
        """Append *text* to SKILLS.md if it passes conservative filters."""
        return self._write_entry("SKILLS.md", text)

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------

    def read_entries(self, filename: str) -> list[str]:
        """Return list of raw entry texts from *filename* (MEMORY.md etc.)."""
        path = self._dir / filename
        if not path.exists():
            return []
        content = path.read_text(encoding="utf-8")
        return [m.group(1).strip() for m in _ENTRY_RE.finditer(content)]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _write_entry(self, filename: str, text: str) -> bool:
        ok, _ = self._check_entry(text)
        if not ok:
            return False
        path = self._dir / filename
        if not path.exists():
            self.ensure_files()
        entry = MemoryEntry(text=text.strip())
        content = path.read_text(encoding="utf-8")
        line = f"\n{entry.format()}"
        if _ENTRY_MARKER in content:
            content = content.replace(_ENTRY_MARKER, f"{_ENTRY_MARKER}{line}", 1)
        else:
            content = content + line
        path.write_text(content, encoding="utf-8")
        return True

    def _check_entry(self, text: str) -> tuple[bool, str]:
        """Return (accepted, rejection_reason)."""
        stripped = text.strip()
        if len(stripped) < _MIN_CHARS:
            return False, f"too short (< {_MIN_CHARS} chars)"
        if len(stripped.split()) < _MIN_WORDS:
            return False, f"too few words (< {_MIN_WORDS})"
        if self._privacy.check_text(stripped).is_sensitive:
            return False, "contains sensitive information"
        return True, ""
