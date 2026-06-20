"""Tests for the ChatGPT export importer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from secondbrain_agent.importers.chatgpt import (
    parse_export,
    parse_conversation,
    _unix_to_dt,
    _extract_text,
    _ordered_nodes,
)
from secondbrain_agent.models import Conversation, Message

FIXTURE = Path(__file__).parent / "fixtures" / "chatgpt_export.json"


# --- unit helpers ---

def test_unix_to_dt_converts_timestamp():
    dt = _unix_to_dt(0.0)
    assert dt == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_unix_to_dt_none_returns_epoch():
    dt = _unix_to_dt(None)
    assert dt == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_unix_to_dt_timezone_aware():
    dt = _unix_to_dt(1700000000.0)
    assert dt.tzinfo is not None


def test_extract_text_joins_parts():
    content = {"parts": ["Hello", " world"]}
    assert _extract_text(content) == "Hello\n world"


def test_extract_text_skips_non_strings():
    content = {"parts": ["text", {"image": "data"}, "more"]}
    assert _extract_text(content) == "text\nmore"


def test_extract_text_empty_parts():
    assert _extract_text({"parts": []}) == ""
    assert _extract_text({}) == ""


def test_ordered_nodes_reverses_path():
    mapping = {
        "root": {"id": "root", "parent": None, "message": None, "children": ["mid"]},
        "mid":  {"id": "mid",  "parent": "root", "message": {"role": "user"}, "children": ["leaf"]},
        "leaf": {"id": "leaf", "parent": "mid",  "message": {"role": "assistant"}, "children": []},
    }
    nodes = _ordered_nodes(mapping, "leaf")
    assert [n["id"] for n in nodes] == ["root", "mid", "leaf"]


def test_ordered_nodes_handles_missing_node():
    mapping = {"only": {"id": "only", "parent": "ghost", "message": None, "children": []}}
    nodes = _ordered_nodes(mapping, "only")
    assert len(nodes) == 1


# --- parse_conversation ---

def _make_raw(conversation_id: str, title: str, create_time: float, mapping: dict, current_node: str) -> dict:
    return {
        "id": conversation_id,
        "title": title,
        "create_time": create_time,
        "mapping": mapping,
        "current_node": current_node,
    }


def test_parse_conversation_source_is_chatgpt():
    raw = _make_raw("id1", "T", 0.0, {
        "root": {"id": "root", "message": None, "parent": None, "children": []},
    }, "root")
    conv = parse_conversation(raw)
    assert conv.source == "chatgpt"


def test_parse_conversation_source_id():
    raw = _make_raw("my-id", "T", 0.0, {
        "root": {"id": "root", "message": None, "parent": None, "children": []},
    }, "root")
    conv = parse_conversation(raw)
    assert conv.source_id == "my-id"


def test_parse_conversation_title():
    raw = _make_raw("id1", "My Title", 0.0, {
        "root": {"id": "root", "message": None, "parent": None, "children": []},
    }, "root")
    conv = parse_conversation(raw)
    assert conv.title == "My Title"


def test_parse_conversation_title_fallback():
    raw = _make_raw("id1", None, 0.0, {
        "root": {"id": "root", "message": None, "parent": None, "children": []},
    }, "root")
    conv = parse_conversation(raw)
    assert conv.title == "Untitled"


def test_parse_conversation_created_at():
    raw = _make_raw("id1", "T", 1700000000.0, {
        "root": {"id": "root", "message": None, "parent": None, "children": []},
    }, "root")
    conv = parse_conversation(raw)
    assert conv.created_at == _unix_to_dt(1700000000.0)


def test_parse_conversation_filters_system_messages():
    mapping = {
        "root": {"id": "root", "message": None, "parent": None, "children": ["sys"]},
        "sys": {"id": "sys", "message": {
            "author": {"role": "system"}, "create_time": 1.0,
            "content": {"parts": ["system prompt"]},
        }, "parent": "root", "children": ["usr"]},
        "usr": {"id": "usr", "message": {
            "author": {"role": "user"}, "create_time": 2.0,
            "content": {"parts": ["hello"]},
        }, "parent": "sys", "children": []},
    }
    conv = parse_conversation(_make_raw("id1", "T", 0.0, mapping, "usr"))
    assert len(conv.messages) == 1
    assert conv.messages[0].role == "user"


def test_parse_conversation_message_order():
    mapping = {
        "root": {"id": "root", "message": None, "parent": None, "children": ["u1"]},
        "u1": {"id": "u1", "message": {
            "author": {"role": "user"}, "create_time": 1.0,
            "content": {"parts": ["first"]},
        }, "parent": "root", "children": ["a1"]},
        "a1": {"id": "a1", "message": {
            "author": {"role": "assistant"}, "create_time": 2.0,
            "content": {"parts": ["second"]},
        }, "parent": "u1", "children": []},
    }
    conv = parse_conversation(_make_raw("id1", "T", 0.0, mapping, "a1"))
    assert [m.content for m in conv.messages] == ["first", "second"]


def test_parse_conversation_skips_empty_content():
    mapping = {
        "root": {"id": "root", "message": None, "parent": None, "children": ["u1"]},
        "u1": {"id": "u1", "message": {
            "author": {"role": "user"}, "create_time": 1.0,
            "content": {"parts": []},
        }, "parent": "root", "children": []},
    }
    conv = parse_conversation(_make_raw("id1", "T", 0.0, mapping, "u1"))
    assert len(conv.messages) == 0


# --- parse_export (fixture) ---

def test_parse_export_returns_list():
    convs = parse_export(FIXTURE)
    assert isinstance(convs, list)
    assert len(convs) == 2


def test_parse_export_first_conversation():
    convs = parse_export(FIXTURE)
    conv = convs[0]
    assert conv.source == "chatgpt"
    assert conv.source_id == "conv-001"
    assert conv.title == "Python Tips"


def test_parse_export_user_and_assistant_messages_preserved():
    convs = parse_export(FIXTURE)
    conv = convs[0]
    roles = [m.role for m in conv.messages]
    assert "user" in roles
    assert "assistant" in roles
    assert "system" not in roles


def test_parse_export_message_count():
    convs = parse_export(FIXTURE)
    # conv-001 has 2 user + 2 assistant (system filtered); conv-002 has 1 user + 1 assistant
    assert len(convs[0].messages) == 4
    assert len(convs[1].messages) == 2


def test_parse_export_multipart_content_joined():
    convs = parse_export(FIXTURE)
    assistant_msgs = [m for m in convs[0].messages if m.role == "assistant"]
    first_assistant = assistant_msgs[0]
    assert first_assistant.content == "Use list comprehensions.\nWrite docstrings for all functions."


def test_parse_export_null_create_time_uses_epoch():
    convs = parse_export(FIXTURE)
    # conv-002 assistant has null create_time
    assistant_msg = [m for m in convs[1].messages if m.role == "assistant"][0]
    assert assistant_msg.created_at == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_parse_export_returns_conversation_objects():
    convs = parse_export(FIXTURE)
    for conv in convs:
        assert isinstance(conv, Conversation)
        for msg in conv.messages:
            assert isinstance(msg, Message)
