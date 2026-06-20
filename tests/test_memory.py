"""Tests for the Hermes-style memory file manager."""

from __future__ import annotations

from pathlib import Path

import pytest

from secondbrain_agent.memory import MemoryManager, MemoryEntry, _ENTRY_MARKER
from secondbrain_agent.privacy import PrivacyFilter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DURABLE = "This pattern is broadly applicable and should be remembered for future runs."
SHORT = "short"
FEW_WORDS = "only three words"
SENSITIVE = "My password=super_secret123 is here for testing."


# ---------------------------------------------------------------------------
# MemoryEntry
# ---------------------------------------------------------------------------


class TestMemoryEntry:
    def test_format_includes_text(self) -> None:
        e = MemoryEntry(text="hello world entry")
        assert "hello world entry" in e.format()

    def test_format_includes_timestamp(self) -> None:
        e = MemoryEntry(text="some text", created_at="2026-01-01T00:00:00+00:00")
        assert "2026-01-01T00:00:00+00:00" in e.format()

    def test_auto_timestamp_filled(self) -> None:
        e = MemoryEntry(text="auto timestamp")
        assert e.created_at != ""

    def test_format_bullet_prefix(self) -> None:
        e = MemoryEntry(text="x", created_at="T")
        line = e.format()
        assert line.startswith("- [T]")


# ---------------------------------------------------------------------------
# MemoryManager.ensure_files
# ---------------------------------------------------------------------------


class TestEnsureFiles:
    def test_creates_all_three_files(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        created = mgr.ensure_files()
        names = {p.name for p in created}
        assert names == {"MEMORY.md", "USER.md", "SKILLS.md"}

    def test_files_actually_exist_after_ensure(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        for filename in ("MEMORY.md", "USER.md", "SKILLS.md"):
            assert (tmp_path / "agent" / filename).exists()

    def test_created_dir_does_not_need_to_exist(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "nested" / "_Agent"
        mgr = MemoryManager(nested)
        mgr.ensure_files()
        assert nested.is_dir()

    def test_does_not_overwrite_existing_files(self, tmp_path: Path) -> None:
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        existing = agent_dir / "MEMORY.md"
        existing.write_text("custom content", encoding="utf-8")
        mgr = MemoryManager(agent_dir)
        created = mgr.ensure_files()
        created_names = {p.name for p in created}
        assert "MEMORY.md" not in created_names
        assert existing.read_text(encoding="utf-8") == "custom content"

    def test_returns_only_newly_created_paths(self, tmp_path: Path) -> None:
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        (agent_dir / "USER.md").write_text("existing", encoding="utf-8")
        mgr = MemoryManager(agent_dir)
        created = mgr.ensure_files()
        created_names = {p.name for p in created}
        assert "USER.md" not in created_names
        assert "MEMORY.md" in created_names
        assert "SKILLS.md" in created_names

    def test_idempotent_second_call(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        created_second = mgr.ensure_files()
        assert created_second == []

    def test_templates_contain_entry_marker(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        for filename in ("MEMORY.md", "USER.md", "SKILLS.md"):
            content = (tmp_path / "agent" / filename).read_text(encoding="utf-8")
            assert _ENTRY_MARKER in content


# ---------------------------------------------------------------------------
# Conservative filtering (_check_entry)
# ---------------------------------------------------------------------------


class TestConservativeFiltering:
    def _mgr(self, tmp_path: Path) -> MemoryManager:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        return mgr

    def test_accepts_durable_entry(self, tmp_path: Path) -> None:
        mgr = self._mgr(tmp_path)
        assert mgr.add_memory(DURABLE) is True

    def test_rejects_too_short(self, tmp_path: Path) -> None:
        mgr = self._mgr(tmp_path)
        assert mgr.add_memory(SHORT) is False

    def test_rejects_few_words(self, tmp_path: Path) -> None:
        mgr = self._mgr(tmp_path)
        assert mgr.add_memory(FEW_WORDS) is False

    def test_rejects_sensitive_content(self, tmp_path: Path) -> None:
        mgr = self._mgr(tmp_path)
        assert mgr.add_memory(SENSITIVE) is False

    def test_accepts_long_entry_without_secrets(self, tmp_path: Path) -> None:
        text = "Always use safe_filename() for deterministic Obsidian note paths."
        mgr = self._mgr(tmp_path)
        assert mgr.add_memory(text) is True

    def test_rejects_api_key_in_text(self, tmp_path: Path) -> None:
        mgr = self._mgr(tmp_path)
        text = "The API key sk-abc123def456ghi789jkl012mno345 is used for requests."
        assert mgr.add_memory(text) is False

    def test_custom_privacy_filter_sensitive_keyword(self, tmp_path: Path) -> None:
        pf = PrivacyFilter(sensitive_keywords=["top_secret"])
        mgr = MemoryManager(tmp_path / "agent", privacy_filter=pf)
        mgr.ensure_files()
        text = "This workflow involves top_secret classification of documents."
        assert mgr.add_memory(text) is False

    def test_strips_whitespace_before_length_check(self, tmp_path: Path) -> None:
        mgr = self._mgr(tmp_path)
        # Padded with spaces but actual content is too short
        assert mgr.add_memory("   hi   ") is False


# ---------------------------------------------------------------------------
# add_memory
# ---------------------------------------------------------------------------


class TestAddMemory:
    def test_entry_appears_in_file(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        mgr.add_memory(DURABLE)
        content = (tmp_path / "agent" / "MEMORY.md").read_text(encoding="utf-8")
        assert DURABLE in content

    def test_entry_after_marker(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        mgr.add_memory(DURABLE)
        content = (tmp_path / "agent" / "MEMORY.md").read_text(encoding="utf-8")
        marker_pos = content.index(_ENTRY_MARKER)
        entry_pos = content.index(DURABLE)
        assert entry_pos > marker_pos

    def test_multiple_entries_all_present(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        a = "Always use safe_filename() for deterministic Obsidian note paths."
        b = "Re-running import does not duplicate notes due to manifest tracking."
        mgr.add_memory(a)
        mgr.add_memory(b)
        content = (tmp_path / "agent" / "MEMORY.md").read_text(encoding="utf-8")
        assert a in content
        assert b in content

    def test_creates_file_if_missing(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.add_memory(DURABLE)
        assert (tmp_path / "agent" / "MEMORY.md").exists()

    def test_rejected_entry_not_written(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        mgr.add_memory(SHORT)
        content = (tmp_path / "agent" / "MEMORY.md").read_text(encoding="utf-8")
        assert SHORT not in content

    def test_does_not_write_to_other_files(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        mgr.add_memory(DURABLE)
        user_content = (tmp_path / "agent" / "USER.md").read_text(encoding="utf-8")
        skills_content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        assert DURABLE not in user_content
        assert DURABLE not in skills_content


# ---------------------------------------------------------------------------
# update_user_info
# ---------------------------------------------------------------------------


class TestUpdateUserInfo:
    def test_entry_appears_in_user_file(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        text = "User is a software engineer focused on knowledge management workflows."
        mgr.update_user_info(text)
        content = (tmp_path / "agent" / "USER.md").read_text(encoding="utf-8")
        assert text in content

    def test_rejected_short_entry(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        result = mgr.update_user_info("hi")
        assert result is False

    def test_does_not_write_to_memory_or_skills(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        text = "User prefers concise notes with action-oriented summaries."
        mgr.update_user_info(text)
        memory_content = (tmp_path / "agent" / "MEMORY.md").read_text(encoding="utf-8")
        skills_content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        assert text not in memory_content
        assert text not in skills_content


# ---------------------------------------------------------------------------
# add_skill
# ---------------------------------------------------------------------------


class TestAddSkill:
    def test_entry_appears_in_skills_file(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        text = "Summarize AI chat: import export file, run process, check summary notes."
        mgr.add_skill(text)
        content = (tmp_path / "agent" / "SKILLS.md").read_text(encoding="utf-8")
        assert text in content

    def test_rejected_short_skill(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        result = mgr.add_skill("nope")
        assert result is False

    def test_rejected_sensitive_skill(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        # The privacy filter catches postgres://user:pass@host connection strings
        text = "Connect to database postgres://user:mysecretpassword@localhost/db and run query."
        result = mgr.add_skill(text)
        assert result is False

    def test_does_not_write_to_memory_or_user(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        text = "Summarize AI chat: import export file, run process, check summary notes."
        mgr.add_skill(text)
        memory_content = (tmp_path / "agent" / "MEMORY.md").read_text(encoding="utf-8")
        user_content = (tmp_path / "agent" / "USER.md").read_text(encoding="utf-8")
        assert text not in memory_content
        assert text not in user_content


# ---------------------------------------------------------------------------
# read_entries
# ---------------------------------------------------------------------------


class TestReadEntries:
    def test_returns_empty_when_file_missing(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        entries = mgr.read_entries("MEMORY.md")
        assert entries == []

    def test_returns_written_entries(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        a = "Always use safe_filename() for deterministic note paths across platforms."
        b = "Re-running import is idempotent due to manifest hash tracking."
        mgr.add_memory(a)
        mgr.add_memory(b)
        entries = mgr.read_entries("MEMORY.md")
        assert a in entries
        assert b in entries

    def test_no_entries_before_any_writes(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        assert mgr.read_entries("MEMORY.md") == []

    def test_skills_entries_readable(self, tmp_path: Path) -> None:
        mgr = MemoryManager(tmp_path / "agent")
        mgr.ensure_files()
        text = "Process workflow: run import then process to generate summaries."
        mgr.add_skill(text)
        entries = mgr.read_entries("SKILLS.md")
        assert text in entries
