"""Tests for Obsidian raw note writer."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from secondbrain_agent.models import Conversation, Message
from secondbrain_agent.obsidian_writer import (
    conversation_filename,
    note_wikilink,
    render_note,
    safe_filename,
    update_raw_note_needs_review,
    update_raw_note_processed,
    write_note,
)

TS = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def make_conversation(
    source="chatgpt",
    source_id="abc123",
    title="My Test Chat",
    messages=None,
):
    if messages is None:
        messages = [
            Message(role="user", content="Hello there", created_at=TS),
            Message(role="assistant", content="Hi! How can I help?", created_at=TS),
        ]
    return Conversation(
        source=source,
        source_id=source_id,
        title=title,
        created_at=TS,
        messages=messages,
    )


class TestSafeFilename:
    def test_basic_string(self):
        assert safe_filename("hello world") == "hello-world"

    def test_unsafe_chars_replaced(self):
        result = safe_filename('my:file<name>')
        assert '<' not in result
        assert '>' not in result
        assert ':' not in result

    def test_multiple_spaces_collapsed(self):
        assert safe_filename("a   b") == "a-b"

    def test_multiple_dashes_collapsed(self):
        assert safe_filename("a--b---c") == "a-b-c"

    def test_leading_trailing_dashes_stripped(self):
        result = safe_filename("--hello--")
        assert not result.startswith('-')
        assert not result.endswith('-')

    def test_truncated_to_max_len(self):
        long_name = "a" * 200
        assert len(safe_filename(long_name)) <= 100

    def test_empty_string_fallback(self):
        assert safe_filename("") == "untitled"


class TestConversationFilename:
    def test_deterministic(self):
        conv = make_conversation()
        assert conversation_filename(conv) == conversation_filename(conv)

    def test_ends_with_md(self):
        conv = make_conversation()
        assert conversation_filename(conv).endswith(".md")

    def test_includes_source_and_id(self):
        conv = make_conversation(source="chatgpt", source_id="abc123")
        filename = conversation_filename(conv)
        assert "chatgpt" in filename
        assert "abc123" in filename

    def test_safe_chars_only(self):
        conv = make_conversation(source="my:source", source_id="id<1>")
        filename = conversation_filename(conv)
        assert '<' not in filename
        assert '>' not in filename
        assert ':' not in filename


class TestRenderNote:
    def test_has_frontmatter_delimiters(self):
        conv = make_conversation()
        note = render_note(conv)
        assert note.startswith("---\n")
        assert "---\n\n#" in note

    def test_frontmatter_contains_required_fields(self):
        conv = make_conversation()
        note = render_note(conv)
        assert "type: ai-chat-raw" in note
        assert "source: chatgpt" in note
        assert "source_id: abc123" in note
        assert 'title: "My Test Chat"' in note
        assert "created: 2024-06-01" in note
        assert f"created_at: {TS.isoformat()}" in note
        assert "status: unprocessed" in note
        assert "sensitivity: unknown" in note
        assert "  - ai-chat" in note
        assert "  - raw" in note
        assert "message_count: 2" in note

    def test_title_heading_present(self):
        conv = make_conversation(title="My Test Chat")
        note = render_note(conv)
        assert "# My Test Chat" in note

    def test_all_messages_included(self):
        conv = make_conversation()
        note = render_note(conv)
        assert "Hello there" in note
        assert "Hi! How can I help?" in note

    def test_message_roles_labeled(self):
        conv = make_conversation()
        note = render_note(conv)
        assert "**User:**" in note
        assert "**Assistant:**" in note

    def test_empty_messages(self):
        conv = make_conversation(messages=[])
        note = render_note(conv)
        assert "message_count: 0" in note
        assert "# My Test Chat" in note


class TestWriteNote:
    def test_writes_file(self, tmp_path):
        conv = make_conversation()
        dest = write_note(conv, tmp_path)
        assert dest.exists()

    def test_creates_output_dir(self, tmp_path):
        conv = make_conversation()
        output_dir = tmp_path / "notes" / "raw"
        write_note(conv, output_dir)
        assert output_dir.is_dir()

    def test_file_content_matches_render(self, tmp_path):
        conv = make_conversation()
        dest = write_note(conv, tmp_path)
        content = dest.read_text(encoding="utf-8")
        assert content == render_note(conv)

    def test_deterministic_path(self, tmp_path):
        conv = make_conversation()
        dest1 = write_note(conv, tmp_path)
        dest2 = write_note(conv, tmp_path)
        assert dest1 == dest2


class TestNoteWikilink:
    def test_uses_note_stem(self):
        assert note_wikilink(Path("/vault/20_Summaries/chatgpt_abc_summary.md")) == "[[chatgpt_abc_summary]]"


class TestUpdateRawNoteProcessed:
    def test_updates_frontmatter(self, tmp_path):
        conv = make_conversation()
        raw_path = write_note(conv, tmp_path)
        summary_path = tmp_path / "chatgpt_abc123_summary.md"

        update_raw_note_processed(raw_path, summary_path, sensitivity="medium", processed_at=TS)

        content = raw_path.read_text(encoding="utf-8")
        assert "status: processed" in content
        assert "summary_note: '[[chatgpt_abc123_summary]]'" in content
        assert f"processed_at: '{TS.isoformat()}'" in content
        assert "sensitivity: medium" in content
        assert "# My Test Chat" in content

    def test_preserves_existing_processed_at_for_idempotency(self, tmp_path):
        conv = make_conversation()
        raw_path = write_note(conv, tmp_path)
        summary_path = tmp_path / "chatgpt_abc123_summary.md"

        update_raw_note_processed(raw_path, summary_path, processed_at=TS)
        first = raw_path.read_text(encoding="utf-8")
        update_raw_note_processed(raw_path, summary_path)
        second = raw_path.read_text(encoding="utf-8")

        assert second == first

    def test_updates_note_without_frontmatter(self, tmp_path):
        raw_path = tmp_path / "manual.md"
        raw_path.write_text("# Manual\n\nBody", encoding="utf-8")
        summary_path = tmp_path / "manual_summary.md"

        update_raw_note_processed(raw_path, summary_path, processed_at=TS)

        content = raw_path.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        assert "summary_note: '[[manual_summary]]'" in content
        assert "# Manual" in content


class TestUpdateRawNoteNeedsReview:
    def test_updates_frontmatter(self, tmp_path):
        conv = make_conversation()
        raw_path = write_note(conv, tmp_path)
        review_path = tmp_path / "chatgpt_abc123_needs_review.md"

        update_raw_note_needs_review(raw_path, review_path, review_required_at=TS)

        content = raw_path.read_text(encoding="utf-8")
        assert "status: needs_review" in content
        assert "needs_review_note: '[[chatgpt_abc123_needs_review]]'" in content
        assert f"review_required_at: '{TS.isoformat()}'" in content
        assert "sensitivity: high" in content
        assert "# My Test Chat" in content

    def test_preserves_existing_review_required_at_for_idempotency(self, tmp_path):
        conv = make_conversation()
        raw_path = write_note(conv, tmp_path)
        review_path = tmp_path / "chatgpt_abc123_needs_review.md"

        update_raw_note_needs_review(raw_path, review_path, review_required_at=TS)
        first = raw_path.read_text(encoding="utf-8")
        update_raw_note_needs_review(raw_path, review_path)
        second = raw_path.read_text(encoding="utf-8")

        assert second == first
