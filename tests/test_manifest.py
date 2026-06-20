"""Tests for the import manifest module."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from secondbrain_agent.manifest import (
    ImportManifest,
    ManifestEntry,
    conversation_hash,
)
from secondbrain_agent.models import Conversation, Message


def _make_conv(source_id: str = "abc123", title: str = "Test") -> Conversation:
    return Conversation(
        source="chatgpt",
        source_id=source_id,
        title=title,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        messages=[
            Message(role="user", content="Hello", created_at=datetime(2024, 1, 1, tzinfo=timezone.utc)),
            Message(role="assistant", content="Hi there", created_at=datetime(2024, 1, 1, tzinfo=timezone.utc)),
        ],
    )


class TestConversationHash:
    def test_hash_is_hex_string(self):
        conv = _make_conv()
        h = conversation_hash(conv)
        assert isinstance(h, str)
        assert len(h) == 64  # SHA-256 hex

    def test_same_conversation_same_hash(self):
        conv1 = _make_conv()
        conv2 = _make_conv()
        assert conversation_hash(conv1) == conversation_hash(conv2)

    def test_different_title_different_hash(self):
        conv1 = _make_conv(title="Alpha")
        conv2 = _make_conv(title="Beta")
        assert conversation_hash(conv1) != conversation_hash(conv2)

    def test_different_source_id_different_hash(self):
        conv1 = _make_conv(source_id="id1")
        conv2 = _make_conv(source_id="id2")
        assert conversation_hash(conv1) != conversation_hash(conv2)


class TestManifestEntry:
    def test_round_trip(self):
        entry = ManifestEntry(
            source="claude",
            source_id="xyz",
            content_hash="abc" * 21 + "ab",
            output_path="/notes/foo.md",
            imported_at=datetime(2024, 6, 1, tzinfo=timezone.utc),
        )
        restored = ManifestEntry.from_dict(entry.to_dict())
        assert restored.source == entry.source
        assert restored.source_id == entry.source_id
        assert restored.content_hash == entry.content_hash
        assert restored.output_path == entry.output_path
        assert restored.imported_at == entry.imported_at


class TestImportManifest:
    def test_empty_manifest_not_imported(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        m = ImportManifest(manifest_file)
        conv = _make_conv()
        assert not m.is_imported(conv)

    def test_record_and_is_imported(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        m = ImportManifest(manifest_file)
        conv = _make_conv()
        output = tmp_path / "notes" / "chatgpt_abc123.md"
        m.record(conv, output)
        assert m.is_imported(conv)

    def test_changed_content_not_imported(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        m = ImportManifest(manifest_file)
        conv_original = _make_conv(title="Original")
        output = tmp_path / "chatgpt_abc123.md"
        m.record(conv_original, output)

        conv_modified = _make_conv(title="Modified")
        assert not m.is_imported(conv_modified)

    def test_save_and_reload(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        conv = _make_conv()
        output = tmp_path / "chatgpt_abc123.md"

        m1 = ImportManifest(manifest_file)
        m1.record(conv, output)
        m1.save()

        assert manifest_file.exists()
        m2 = ImportManifest(manifest_file)
        assert m2.is_imported(conv)

    def test_save_persists_all_fields(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        conv = _make_conv()
        output = tmp_path / "out.md"

        m = ImportManifest(manifest_file)
        entry = m.record(conv, output)
        m.save()

        raw = json.loads(manifest_file.read_text())
        assert len(raw["entries"]) == 1
        saved = raw["entries"][0]
        assert saved["source"] == "chatgpt"
        assert saved["source_id"] == "abc123"
        assert saved["content_hash"] == entry.content_hash
        assert saved["output_path"] == str(output)

    def test_get_returns_entry(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        m = ImportManifest(manifest_file)
        conv = _make_conv()
        output = tmp_path / "out.md"
        m.record(conv, output)

        fetched = m.get("chatgpt", "abc123")
        assert fetched is not None
        assert fetched.source_id == "abc123"

    def test_get_returns_none_for_missing(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        m = ImportManifest(manifest_file)
        assert m.get("chatgpt", "nonexistent") is None

    def test_all_entries_empty(self, tmp_path: Path):
        m = ImportManifest(tmp_path / "manifest.json")
        assert m.all_entries() == []

    def test_all_entries_returns_recorded(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        m = ImportManifest(manifest_file)
        conv1 = _make_conv(source_id="id1")
        conv2 = _make_conv(source_id="id2")
        m.record(conv1, tmp_path / "a.md")
        m.record(conv2, tmp_path / "b.md")
        assert len(m.all_entries()) == 2

    def test_record_overwrites_existing_entry(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        m = ImportManifest(manifest_file)
        conv = _make_conv()
        m.record(conv, tmp_path / "v1.md")
        m.record(conv, tmp_path / "v2.md")
        assert len(m.all_entries()) == 1
        assert m.get("chatgpt", "abc123").output_path == str(tmp_path / "v2.md")

    def test_manifest_creates_parent_dirs(self, tmp_path: Path):
        manifest_file = tmp_path / "deep" / "nested" / "manifest.json"
        m = ImportManifest(manifest_file)
        m.record(_make_conv(), tmp_path / "out.md")
        m.save()
        assert manifest_file.exists()

    def test_multiple_sources_independent(self, tmp_path: Path):
        manifest_file = tmp_path / "manifest.json"
        m = ImportManifest(manifest_file)

        conv_chatgpt = Conversation(
            source="chatgpt", source_id="same-id", title="GPT conv",
            created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        conv_claude = Conversation(
            source="claude", source_id="same-id", title="Claude conv",
            created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )

        m.record(conv_chatgpt, tmp_path / "gpt.md")
        assert not m.is_imported(conv_claude)
        m.record(conv_claude, tmp_path / "claude.md")
        assert m.is_imported(conv_chatgpt)
        assert m.is_imported(conv_claude)
        assert len(m.all_entries()) == 2
