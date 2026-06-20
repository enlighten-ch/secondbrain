"""Tests for the Claude export importer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from secondbrain_agent.importers.claude import (
    parse_export,
    parse_conversation,
    _iso_to_dt,
)
from secondbrain_agent.models import Conversation, Message

FIXTURE = Path(__file__).parent / "fixtures" / "claude_export.json"


# --- unit helpers ---

def test_iso_to_dt_converts_timestamp():
    dt = _iso_to_dt("1970-01-01T00:00:00+00:00")
    assert dt == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_iso_to_dt_none_returns_epoch():
    dt = _iso_to_dt(None)
    assert dt == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_iso_to_dt_empty_string_returns_epoch():
    dt = _iso_to_dt("")
    assert dt == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_iso_to_dt_timezone_aware():
    dt = _iso_to_dt("2024-01-15T10:00:00.000000+00:00")
    assert dt.tzinfo is not None


# --- parse_conversation ---

def _make_raw(uuid: str, name: str | None, created_at: str, messages: list[dict]) -> dict:
    return {
        "uuid": uuid,
        "name": name,
        "created_at": created_at,
        "chat_messages": messages,
    }


def _make_msg(sender: str, text: str, created_at: str | None = "2024-01-15T10:00:00+00:00") -> dict:
    return {"uuid": "some-uuid", "text": text, "sender": sender, "created_at": created_at}


def test_parse_conversation_source_is_claude():
    conv = parse_conversation(_make_raw("id1", "T", "2024-01-15T10:00:00+00:00", []))
    assert conv.source == "claude"


def test_parse_conversation_source_id():
    conv = parse_conversation(_make_raw("my-uuid", "T", "2024-01-15T10:00:00+00:00", []))
    assert conv.source_id == "my-uuid"


def test_parse_conversation_title():
    conv = parse_conversation(_make_raw("id1", "My Title", "2024-01-15T10:00:00+00:00", []))
    assert conv.title == "My Title"


def test_parse_conversation_title_fallback():
    conv = parse_conversation(_make_raw("id1", None, "2024-01-15T10:00:00+00:00", []))
    assert conv.title == "Untitled"


def test_parse_conversation_created_at():
    conv = parse_conversation(_make_raw("id1", "T", "2024-01-15T10:00:00+00:00", []))
    assert conv.created_at == _iso_to_dt("2024-01-15T10:00:00+00:00")


def test_parse_conversation_maps_human_to_user():
    raw = _make_raw("id1", "T", "2024-01-15T10:00:00+00:00", [_make_msg("human", "hello")])
    conv = parse_conversation(raw)
    assert conv.messages[0].role == "user"


def test_parse_conversation_keeps_assistant_role():
    raw = _make_raw("id1", "T", "2024-01-15T10:00:00+00:00", [_make_msg("assistant", "hi")])
    conv = parse_conversation(raw)
    assert conv.messages[0].role == "assistant"


def test_parse_conversation_filters_unknown_senders():
    raw = _make_raw("id1", "T", "2024-01-15T10:00:00+00:00", [
        _make_msg("system", "system msg"),
        _make_msg("human", "hello"),
    ])
    conv = parse_conversation(raw)
    assert len(conv.messages) == 1
    assert conv.messages[0].role == "user"


def test_parse_conversation_message_order():
    raw = _make_raw("id1", "T", "2024-01-15T10:00:00+00:00", [
        _make_msg("human", "first"),
        _make_msg("assistant", "second"),
        _make_msg("human", "third"),
    ])
    conv = parse_conversation(raw)
    assert [m.content for m in conv.messages] == ["first", "second", "third"]


def test_parse_conversation_skips_empty_content():
    raw = _make_raw("id1", "T", "2024-01-15T10:00:00+00:00", [_make_msg("human", "")])
    conv = parse_conversation(raw)
    assert len(conv.messages) == 0


# --- parse_export (fixture) ---

def test_parse_export_returns_list():
    convs = parse_export(FIXTURE)
    assert isinstance(convs, list)
    assert len(convs) == 2


def test_parse_export_first_conversation():
    convs = parse_export(FIXTURE)
    conv = convs[0]
    assert conv.source == "claude"
    assert conv.source_id == "conv-claude-001"
    assert conv.title == "Python Best Practices"


def test_parse_export_user_and_assistant_messages_preserved():
    convs = parse_export(FIXTURE)
    roles = [m.role for m in convs[0].messages]
    assert "user" in roles
    assert "assistant" in roles


def test_parse_export_message_count():
    convs = parse_export(FIXTURE)
    assert len(convs[0].messages) == 4
    assert len(convs[1].messages) == 2


def test_parse_export_null_title_becomes_untitled():
    convs = parse_export(FIXTURE)
    assert convs[1].title == "Untitled"


def test_parse_export_null_created_at_uses_epoch():
    convs = parse_export(FIXTURE)
    assistant_msg = [m for m in convs[1].messages if m.role == "assistant"][0]
    assert assistant_msg.created_at == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_parse_export_returns_conversation_objects():
    convs = parse_export(FIXTURE)
    for conv in convs:
        assert isinstance(conv, Conversation)
        for msg in conv.messages:
            assert isinstance(msg, Message)
