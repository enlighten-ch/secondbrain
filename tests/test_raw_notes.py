"""Tests for reading unprocessed Obsidian AI chat raw notes."""

from __future__ import annotations

from pathlib import Path

from secondbrain_agent.raw_notes import (
    find_unprocessed_raw_chat_notes,
    is_unprocessed_raw_chat,
    raw_note_to_conversation,
    split_markdown_frontmatter,
)


def _write_raw_note(path: Path, *, status: str = "unprocessed") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""---
type: ai-chat-raw
source: ChatGPT
source_id: chatgpt_xxx
title: Example Conversation
created: 2026-06-20
imported_at: 2026-06-20 23:00
status: {status}
summary_note:
sensitivity: unknown
tags:
  - ai-chat
  - raw
---

# Example Conversation

**User:** Please summarize this project.

**Assistant:** We need to process raw chat notes.
""",
        encoding="utf-8",
    )


def test_split_markdown_frontmatter_reads_yaml() -> None:
    content = "---\ntype: ai-chat-raw\nstatus: unprocessed\n---\n\n# Body\n"

    frontmatter, body = split_markdown_frontmatter(content)

    assert frontmatter["type"] == "ai-chat-raw"
    assert frontmatter["status"] == "unprocessed"
    assert "# Body" in body


def test_is_unprocessed_raw_chat_requires_unprocessed_status() -> None:
    assert is_unprocessed_raw_chat({"type": "ai-chat-raw", "status": "unprocessed"})
    assert not is_unprocessed_raw_chat({"type": "ai-chat-raw", "status": "processed"})


def test_raw_note_to_conversation_uses_frontmatter_and_message_blocks(tmp_path: Path) -> None:
    path = tmp_path / "Raw" / "ChatGPT" / "example.md"
    _write_raw_note(path)
    frontmatter, body = split_markdown_frontmatter(path.read_text(encoding="utf-8"))

    conv = raw_note_to_conversation(path, frontmatter, body)

    assert conv.source == "ChatGPT"
    assert conv.source_id == "chatgpt_xxx"
    assert conv.title == "Example Conversation"
    assert conv.created_at.date().isoformat() == "2026-06-20"
    assert [message.role for message in conv.messages] == ["user", "assistant"]
    assert "process raw chat notes" in conv.messages[1].content


def test_find_unprocessed_raw_chat_notes_recurses_and_skips_processed(tmp_path: Path) -> None:
    raw_dir = tmp_path / "00_Inbox" / "AI_Chats" / "Raw"
    _write_raw_note(raw_dir / "ChatGPT" / "a.md", status="unprocessed")
    _write_raw_note(raw_dir / "Claude" / "b.md", status="processed")

    notes = find_unprocessed_raw_chat_notes(raw_dir)

    assert [note.path.name for note in notes] == ["a.md"]


def test_find_unprocessed_raw_chat_notes_honors_limit(tmp_path: Path) -> None:
    raw_dir = tmp_path / "Raw"
    _write_raw_note(raw_dir / "ChatGPT" / "a.md", status="unprocessed")
    _write_raw_note(raw_dir / "Claude" / "b.md", status="unprocessed")

    notes = find_unprocessed_raw_chat_notes(raw_dir, limit=1)

    assert len(notes) == 1
